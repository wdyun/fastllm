//
// Created by huangyuyang on 2/6/26.
//

#include "fastllm-cuda.cuh"
#include "fastllm.h"
#include "devices/cuda/fastllm-awq-sm70.cuh"
#include "devices/cuda/fastllm-cuda-device-scope.h"

#include <cmath>
#include <cuda_bf16.h>
#include <type_traits>
#include <unordered_map>

#if !defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
#include <cpuid.h>
#endif

__device__ __forceinline__ float FastllmCudaDequantInt4GroupValue(
        float q, float scale, float minOrZero, bool useZeroPoint) {
    return useZeroPoint ? scale * (q - minOrZero) : scale * q + minOrZero;
}

__device__ __forceinline__ float FastllmCudaDequantInt4GroupHalfValue(
        float q, float scale, float minOrZero, bool useZeroPoint) {
    // W4A16 kernels must consume the same FP16-rounded weights as the
    // dequantize+cuBLAS and Marlin paths. Keeping scale * (q - zero) in FP32
    // introduces a small systematic delta that compounds across deep MoE
    // models and can eventually change routing and logits.
    return __half2float(__float2half_rn(
        FastllmCudaDequantInt4GroupValue(q, scale, minOrZero, useZeroPoint)));
}

template <int THREAD_PER_BLOCK>
__global__ void FastllmCudaInt4GroupEmbeddingKernel(
        const float *input, const uint8_t *weight, const half *scales,
        const half *mins, half *output, int embSize, int group,
        int groupCnt, bool useZeroPoint) {
    int row = blockIdx.x;
    int token = (int) (input[row] + 1e-5f);
    const uint8_t *rowWeight = weight + (size_t) token * (embSize / 2);
    const half *rowScales = scales + (size_t) token * group;
    const half *rowMins = mins + (size_t) token * group;
    half *outRow = output + (size_t) row * embSize;
    for (int col = threadIdx.x * 2; col < embSize; col += THREAD_PER_BLOCK * 2) {
        uint8_t byte = rowWeight[col >> 1];
        int g = col / groupCnt;
        float scale = __half2float(rowScales[g]);
        float minValue = __half2float(rowMins[g]);
        int q0 = byte >> 4;
        int q1 = byte & 15;
        outRow[col] = __float2half(FastllmCudaDequantInt4GroupValue(
            (float) q0, scale, minValue, useZeroPoint));
        outRow[col + 1] = __float2half(FastllmCudaDequantInt4GroupValue(
            (float) q1, scale, minValue, useZeroPoint));
    }
}

__global__ void FastllmCudaInt4Group2HalfKernel(uint8_t* a, float *scales, float *mins, half *b, int len, int per,
                                                int group, int groupCnt) {
    int idx = threadIdx.x + blockIdx.x * blockDim.x;
    int gid = idx / per * group + (idx % per / groupCnt);
    if (idx < len) {
        if (idx % 2 == 1) {
            b[idx] = __float2half(scales[gid] * (a[idx / 2] & 0xF) + mins[gid]);
        } else {
            b[idx] = __float2half(scales[gid] * (a[idx / 2] >> 4) + mins[gid]);
        }
    }
}

__global__ void FastllmCudaInt4Group2HalfKernel(uint8_t* a, half *scales, half *mins, half *b,
                                                int k, int m, int group, int groupCnt,
                                                bool useZeroPoint) {
    unsigned int tid = threadIdx.x;
    unsigned int st = blockIdx.x;
    half2 scalesBuffer;
    half2 minBuffer;
    int threshold = ST128_FP16_COUNT;
    for (int i = tid * ST128_FP16_COUNT; i < m; i += blockDim.x * ST128_FP16_COUNT) {
        int index = st * m + i;
        int startIdx = st * group + i / groupCnt;
        int endIdx = st * group + (i + ST128_FP16_COUNT - 1) / groupCnt;
        scalesBuffer.x = scalesBuffer.y = __ldg(scales + startIdx);
        minBuffer.x = minBuffer.y = __ldg(mins + startIdx);
        if (endIdx > startIdx) {
            threshold = (i + ST128_FP16_COUNT - 1) % groupCnt;
            scalesBuffer.y = __ldg(scales + endIdx);
            minBuffer.y = __ldg(mins + endIdx);
        }
        // 读取
        union_char4 aBuffer;
        union_half8 bBuffer;
        aBuffer.in = *reinterpret_cast<const uint32_t *>(a + index / 2);
        // 处理
        for (int j = 0; j < ST128_FP16_COUNT / 2; j++) {
            if (i + j * 2 + 1 < m) {
                float scale = __half2float(j * 2 < threshold ? scalesBuffer.x : scalesBuffer.y);
                float min = __half2float(j * 2 < threshold ? minBuffer.x : minBuffer.y);
                bBuffer.out[j * 2] = __float2half(FastllmCudaDequantInt4GroupValue(
                    (float)(aBuffer.out[j] >> 4), scale, min, useZeroPoint));
                bBuffer.out[j * 2 + 1] = __float2half(FastllmCudaDequantInt4GroupValue(
                    (float)(aBuffer.out[j] & 0xF), scale, min, useZeroPoint));
            }
        }
        reinterpret_cast<uint4 *>(b)[index / ST128_FP16_COUNT] = bBuffer.in;
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvInt4GroupKernel3(float *A, uint8_t *B, float *C,
                                             float *bias, half *scales, half *mins,
                                             int m, int k, int group, int groupCnt,
                                             bool useZeroPoint) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    // 1. 计算
    int st = blockIdx.x * PART;
    int end = st + PART;
    #pragma unroll
    for (int p = 0; p < PART; p++) {
        sdata[p][tid] = 0;
    }

    for (int i = tid * 2; i < m / 2; i += THREAD_PER_BLOCK * 2) {
        float4 aBuffer = FETCH_FLOAT4(A[i * 2]);

        for (int p = st; p < end; p++) {
            uint16_t bBuffer = *reinterpret_cast<const uint16_t *>(B + p * m / 2 + i);
            int g = p * group + (i * 2 / groupCnt);
            float curmin = __half2float(__ldg(mins + g)), curscale = __half2float(__ldg(scales + g));
            sdata[p - st][tid] += aBuffer.x * FastllmCudaDequantInt4GroupValue(
                                            (float)((bBuffer >> 4) & 15), curscale, curmin, useZeroPoint)
                         + aBuffer.y * FastllmCudaDequantInt4GroupValue(
                                            (float)(bBuffer & 15), curscale, curmin, useZeroPoint);
            sdata[p - st][tid] += aBuffer.z * FastllmCudaDequantInt4GroupValue(
                                            (float)(bBuffer >> 12), curscale, curmin, useZeroPoint)
                         + aBuffer.w * FastllmCudaDequantInt4GroupValue(
                                            (float)((bBuffer >> 8) & 15), curscale, curmin, useZeroPoint);
        }
    }
    __syncthreads();
    for (int p = 0; p < PART; p++) {
        for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[p][tid] += sdata[p][tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            C[st + p] = sdata[p][0] + bias[st + p];
        }
        __syncthreads();
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvInt4GroupKernel2(float *A, uint8_t *B, float *C,
                                             float *bias, half *scales, half *mins,
                                             int m, int k, int group, int groupCnt,
                                             bool useZeroPoint) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;
    // 1. 计算
    int st = blockIdx.x * PART;
    int end = st + PART;
    #pragma unroll
    for (int p = 0; p < PART; p++) {
        sdata[p][tid] = 0;
    }

    for (int i = tid; i < m / 8; i += THREAD_PER_BLOCK) {
        float4 aBuffer = FETCH_FLOAT4(A[i * 8]);
        float4 bBuffer = FETCH_FLOAT4(A[i * 8 + 4]);

        for (int p = st; p < end; p++) {
            uint8_t now0 = B[p * m / 2 + i * 4];
            uint8_t now1 = B[p * m / 2 + i * 4 + 1];
            uint8_t now2 = B[p * m / 2 + i * 4 + 2];
            uint8_t now3 = B[p * m / 2 + i * 4 + 3];
            int g = p * group + (i * 8 / groupCnt);
            float curmin = (float)mins[g], curscale = (float)scales[g];
            sdata[p - st][tid] += aBuffer.x * FastllmCudaDequantInt4GroupValue(
                                            (float)(now0 >> 4), curscale, curmin, useZeroPoint)
                         + aBuffer.y * FastllmCudaDequantInt4GroupValue(
                                            (float)(now0 & 15), curscale, curmin, useZeroPoint);
            sdata[p - st][tid] += aBuffer.z * FastllmCudaDequantInt4GroupValue(
                                            (float)(now1 >> 4), curscale, curmin, useZeroPoint)
                         + aBuffer.w * FastllmCudaDequantInt4GroupValue(
                                            (float)(now1 & 15), curscale, curmin, useZeroPoint);
            sdata[p - st][tid] += bBuffer.x * FastllmCudaDequantInt4GroupValue(
                                            (float)(now2 >> 4), curscale, curmin, useZeroPoint)
                         + bBuffer.y * FastllmCudaDequantInt4GroupValue(
                                            (float)(now2 & 15), curscale, curmin, useZeroPoint);
            sdata[p - st][tid] += bBuffer.z * FastllmCudaDequantInt4GroupValue(
                                            (float)(now3 >> 4), curscale, curmin, useZeroPoint)
                         + bBuffer.w * FastllmCudaDequantInt4GroupValue(
                                            (float)(now3 & 15), curscale, curmin, useZeroPoint);
        }
    }
    __syncthreads();
    for (int p = 0; p < PART; p++) {
        for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[p][tid] += sdata[p][tid + s];
            }
            __syncthreads();
        }

        if (tid == 0) {
            C[st + p] = sdata[p][0] + bias[st + p];
        }
        __syncthreads();
    }
}

template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4GroupKernelMultiRow(half *A, uint8_t *B, half *C,
                                             half *bias, half *scales, half *mins,
                                             int m, int k, int group, int groupCnt,
                                             bool useZeroPoint) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    // 1. 计算
    int st = blockIdx.x;
    int end = st;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    union_char4 bBuffer;
    for (int i = tid; i < m / 8; i += THREAD_PER_BLOCK) {
        bBuffer.in = *reinterpret_cast<const uint32_t *>(B + st * m / 2 + i * 4);
        // uint8_t now0 = B[st * m / 2 + i * 4];
        // uint8_t now1 = B[st * m / 2 + i * 4 + 1];
        // uint8_t now2 = B[st * m / 2 + i * 4 + 2];
        // uint8_t now3 = B[st * m / 2 + i * 4 + 3];
        int g = st * group + (i * 8 / groupCnt);
        float curmin = (float)mins[g], curscale = (float)scales[g];
        for (int x = 0; x < PART; x++) {
            union_half8 aBuffer;
            aBuffer.in = *reinterpret_cast<const uint4 *>(A + x * m + i * 8);
            sdata[x][tid] += (float)aBuffer.out[0] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[0] >> 4), curscale, curmin, useZeroPoint)
                         + (float)aBuffer.out[1] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[0] & 15), curscale, curmin, useZeroPoint);
            sdata[x][tid] += (float)aBuffer.out[2] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[1] >> 4), curscale, curmin, useZeroPoint)
                         + (float)aBuffer.out[3] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[1] & 15), curscale, curmin, useZeroPoint);
            sdata[x][tid] += (float)aBuffer.out[4] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[2] >> 4), curscale, curmin, useZeroPoint)
                         + (float)aBuffer.out[5] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[2] & 15), curscale, curmin, useZeroPoint);
            sdata[x][tid] += (float)aBuffer.out[6] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[3] >> 4), curscale, curmin, useZeroPoint)
                         + (float)aBuffer.out[7] * FastllmCudaDequantInt4GroupHalfValue(
                                            (float)(bBuffer.out[3] & 15), curscale, curmin, useZeroPoint);
        }
    }

    __syncthreads();
    for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] + (float)(__ldg(bias + st)));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0]);
        }
    }
    __syncthreads();
}

// 优化版本: 每个 warp 负责一行输出, 每个 lane 一次加载 8 个 INT4 权重字节 (uint2 = 16 个 nibble),
// 使用 warp shuffle 归约, 去除 shared memory 与 __syncthreads。float 输入版本。
// 参照 FP8 的 warp kernel。要求 m % 16 == 0 且 groupCnt % 16 == 0。
template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvFloatInt4GroupKernelWarpMultiRow(
        const float * __restrict__ A, const uint8_t * __restrict__ B,
        float * __restrict__ C, const float * __restrict__ bias,
        const half * __restrict__ scales, const half * __restrict__ mins,
        int m, int k, int group, int groupCnt, bool useZeroPoint) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const uint8_t *baseB = B + (size_t)st * (m / 2);
    const half *rowScales = scales + (size_t)st * group;
    const half *rowMins = mins + (size_t)st * group;

    float acc[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) acc[x] = 0.0f;

    const int numUnits = m >> 4;  // 每单元 16 个元素 (8 字节权重)
    for (int u = laneId; u < numUnits; u += 32) {
        const int i = u << 4;
        const int g = i / groupCnt;
        const float curScale = __half2float(__ldg(rowScales + g));
        const float curMin = __half2float(__ldg(rowMins + g));

        union_char8 bw;
        bw.in = *reinterpret_cast<const uint2 *>(baseB + (size_t)u * 8);
        float wval[16];
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const uint8_t byteVal = bw.out[b];
            wval[b * 2] = FastllmCudaDequantInt4GroupValue(
                (float)(byteVal >> 4), curScale, curMin, useZeroPoint);
            wval[b * 2 + 1] = FastllmCudaDequantInt4GroupValue(
                (float)(byteVal & 15), curScale, curMin, useZeroPoint);
        }

#pragma unroll
        for (int x = 0; x < PART; x++) {
            const float *Ax = A + (size_t)x * m + i;
            float4 a0 = *reinterpret_cast<const float4 *>(Ax);
            float4 a1 = *reinterpret_cast<const float4 *>(Ax + 4);
            float4 a2 = *reinterpret_cast<const float4 *>(Ax + 8);
            float4 a3 = *reinterpret_cast<const float4 *>(Ax + 12);
            acc[x] += a0.x * wval[0]  + a0.y * wval[1]  + a0.z * wval[2]  + a0.w * wval[3]
                    + a1.x * wval[4]  + a1.y * wval[5]  + a1.z * wval[6]  + a1.w * wval[7]
                    + a2.x * wval[8]  + a2.y * wval[9]  + a2.z * wval[10] + a2.w * wval[11]
                    + a3.x * wval[12] + a3.y * wval[13] + a3.z * wval[14] + a3.w * wval[15];
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            C[st + (size_t)k * x] = acc[x] + bias[st];
        }
    }
}

void LaunchFastllmGemmFp32Int4Group(float *input, uint8_t *weight, float *output, float *bias,
                                    half *scales, half *mins, int n, int m, int k,
                                    int group, int groupCnt, bool useZeroPoint) {
    // 满足 16 对齐时走 warp 优化版 GEMV (参照 FP8 warp kernel)。
    if ((m & 15) == 0 && groupCnt > 0 && (groupCnt & 15) == 0) {
        constexpr int W = 8;  // 每个 block 8 个 warp (256 线程)
        const int grid = (k + W - 1) / W;
#define FASTLLM_INT4G_WARP_LAUNCH_F32(PARTVAL, OFF) \
        FastllmGemvFloatInt4GroupKernelWarpMultiRow<W, PARTVAL> <<< grid, W * 32 >>>( \
            input + (OFF) * m, weight, output + (OFF) * k, bias, scales, mins, m, k, group, groupCnt, useZeroPoint)
        switch (n) {
            case 1:  FASTLLM_INT4G_WARP_LAUNCH_F32(1, 0);  return;
            case 2:  FASTLLM_INT4G_WARP_LAUNCH_F32(2, 0);  return;
            case 3:  FASTLLM_INT4G_WARP_LAUNCH_F32(3, 0);  return;
            case 4:  FASTLLM_INT4G_WARP_LAUNCH_F32(4, 0);  return;
            case 5:  FASTLLM_INT4G_WARP_LAUNCH_F32(5, 0);  return;
            case 6:  FASTLLM_INT4G_WARP_LAUNCH_F32(6, 0);  return;
            case 7:  FASTLLM_INT4G_WARP_LAUNCH_F32(7, 0);  return;
            case 8:  FASTLLM_INT4G_WARP_LAUNCH_F32(8, 0);  return;
            default: break;
        }
        int i = 0;
        for (; i + 7 < n; i += 8) FASTLLM_INT4G_WARP_LAUNCH_F32(8, i);
        for (; i + 3 < n; i += 4) FASTLLM_INT4G_WARP_LAUNCH_F32(4, i);
        for (; i + 1 < n; i += 2) FASTLLM_INT4G_WARP_LAUNCH_F32(2, i);
        for (; i < n; i++)        FASTLLM_INT4G_WARP_LAUNCH_F32(1, i);
#undef FASTLLM_INT4G_WARP_LAUNCH_F32
        return;
    }

    for (int i = 0; i < n; i++) {
#ifdef CUDA_NO_TENSOR_CORE
        FastllmGemvInt4GroupKernel3<64, 4> <<< k / 4, 64 >>>(input + i * m, weight, output + i * k, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
#else
        FastllmGemvInt4GroupKernel2<64, 4> <<< k / 4, 64 >>>(input + i * m, weight, output + i * k, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
#endif
    }
}

static constexpr int INT4GROUP_CUDA_SCALES_IDX = 0;
static constexpr int INT4GROUP_CUDA_MINS_IDX = 1;
static constexpr int INT4GROUP_CUDA_BIAS_IDX = 2;
static constexpr int INT4GROUP_MARLIN_WEIGHT_IDX = 3;
static constexpr int INT4GROUP_MARLIN_ZEROS_IDX = 4;
static constexpr int INT4GROUP_MARLIN_WORKSPACE_IDX = 5;
static constexpr int INT4GROUP_MOE_POINTER_TABLE_IDX = 6;
static constexpr int INT4GROUP_MOE_QUANT_META_IDX = 7;
static constexpr int INT4GROUP_MOE_PACKED_ZEROS_IDX = 8;

static constexpr int INT4GROUP_HALF_SCALES_IDX = 0;
static constexpr int INT4GROUP_HALF_MINS_IDX = 1;
static constexpr int INT4GROUP_HALF_BIAS_IDX = 2;
static constexpr int INT4GROUP_MARLIN_SCALES_HALF_IDX = 3;

// ==================== SM70 (V100) AWQ via TurboMind s884 ====================
// Marlin 需要 sm_75+，在 V100 上不可用，INT4_GROUP 会退化为 dequant + cublas，
// 速度与 FP8 无异。这里为 SM70 提供一条真正的 W4A16 GEMM 路径：把 INT4_GROUP
// 权重重排为 TurboMind 所需的解包权重 / scale / zero，交由移植的 s884 内核计算。
// Handle 为主机侧指针，不能放入 extraCudaData（会被 FastllmCudaFree），单独缓存。
static std::unordered_map<const fastllm::Data*, void*> g_sm70AwqHandles;

// 重排成功后释放原始 INT4_GROUP 权重，定义在后面，这里前置声明。
static void FastllmCudaInt4GroupReleaseOriginalWeight(fastllm::Data &weight);

static void FastllmCudaInt4GroupReleaseHostMetadata(fastllm::Data &weight) {
    std::vector<float>().swap(weight.scales);
    std::vector<float>().swap(weight.mins);
    std::vector<int>().swap(weight.zeros);
    std::vector<fastllm::LowBitConfig>().swap(weight.perChannelsConfigs);
    std::vector<int>().swap(weight.weightSum);
}

static bool FastllmCudaInt4GroupHasSm70AwqOnDevice(const fastllm::Data &weight) {
    auto it = g_sm70AwqHandles.find(&weight);
    return it != g_sm70AwqHandles.end() && it->second != nullptr;
}

// weight: [k, m] 每字节两个 nibble（输出在外、输入在内），偶数输入在高位。
// 输出 out: [K=m, N=k] 行主序，out[in * k + outIdx] = 该 (输入 in, 输出 outIdx) 的 4bit 值。
__global__ void FastllmInt4GroupToAwqU16Kernel(const uint8_t *weight, uint16_t *out, int m, int k) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)m * k;
    if (idx >= total) {
        return;
    }
    int in = (int)(idx / k);
    int outIdx = (int)(idx - (size_t)in * k);
    uint8_t byte = weight[(size_t)outIdx * (m / 2) + in / 2];
    uint16_t q = (in & 1) ? (byte & 0xF) : (byte >> 4);
    out[idx] = q;
}

static bool FastllmCudaInt4GroupSm70AwqEnabled(int n, int m, int k, int groupCnt) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    static const bool disabled = (getenv("FASTLLM_DISABLE_SM70_AWQ") != nullptr);
    if (disabled) {
        return false;
    }
    if (!fastllm::awq_sm70::Supported()) {
        return false;
    }
    // K = m (输入维), N = k (输出维)，TurboMind 要求 K/N 为 8 的倍数，按 K 分组。
    return groupCnt > 0 && (groupCnt == 32 || groupCnt == 64 || groupCnt == 128) &&
           m % groupCnt == 0 && m % 8 == 0 && k % 8 == 0;
#endif
}

static bool FastllmCudaInt4GroupEnsureSm70AwqOnDevice(fastllm::Data &weight, int m, int k) {
    auto it = g_sm70AwqHandles.find(&weight);
    if (it != g_sm70AwqHandles.end()) {
        return it->second != nullptr;
    }
    int group = weight.group, groupCnt = weight.groupCnt;
    if (weight.cudaData == nullptr || group <= 0 || groupCnt <= 0 ||
        weight.scales.size() != (size_t)k * group ||
        weight.mins.size() != (size_t)k * group) {
        g_sm70AwqHandles[&weight] = nullptr;
        return false;
    }

    const int K = m, N = k, numGroups = group;

    uint16_t *dU16 = (uint16_t*)FastllmCudaMalloc((size_t)K * N * sizeof(uint16_t));
    if (dU16 == nullptr) {
        printf("FastllmAwqSm70 prepare error: FastllmCudaMalloc(dU16, %zu bytes) failed (likely OOM). m=%d k=%d\n",
               (size_t)K * N * sizeof(uint16_t), m, k);
        g_sm70AwqHandles[&weight] = nullptr;
        return false;
    }
    size_t total = (size_t)K * N;
    int threads = 256;
    FastllmInt4GroupToAwqU16Kernel <<< (total + threads - 1) / threads, threads >>>(
        (const uint8_t*)weight.cudaData, dU16, m, k);

    std::vector<half> hScales((size_t)numGroups * N);
    std::vector<half> hZeros((size_t)numGroups * N);
    for (int g = 0; g < numGroups; g++) {
        for (int nn = 0; nn < N; nn++) {
            float s = weight.scales[(size_t)nn * group + g];
            float mn = weight.mins[(size_t)nn * group + g];
            size_t meta = (size_t)nn * group + g;
            int z = weight.zeros.size() == (size_t)N * group
                ? weight.zeros[meta]
                : ((s == 0.0f) ? 0 : (int)std::lroundf(-mn / s));
            z = std::max(0, std::min(15, z));
            hScales[(size_t)g * N + nn] = __float2half(s);
            hZeros[(size_t)g * N + nn] = __float2half((float)z);
        }
    }
    half *dScales = (half*)FastllmCudaMalloc(hScales.size() * sizeof(half));
    half *dZeros = (half*)FastllmCudaMalloc(hZeros.size() * sizeof(half));
    if (dScales == nullptr || dZeros == nullptr) {
        printf("FastllmAwqSm70 prepare error: FastllmCudaMalloc(scales=%p zeros=%p) failed (likely OOM). "
               "numGroups=%d N=%d\n", (void*)dScales, (void*)dZeros, numGroups, N);
        FastllmCudaFree(dU16);
        if (dScales) FastllmCudaFree(dScales);
        if (dZeros) FastllmCudaFree(dZeros);
        g_sm70AwqHandles[&weight] = nullptr;
        return false;
    }
    FastllmCudaCopyFromHostToDevice(dScales, hScales.data(), hScales.size() * sizeof(half));
    FastllmCudaCopyFromHostToDevice(dZeros, hZeros.data(), hZeros.size() * sizeof(half));

    // dU16 已经从原始权重重排出量化值，scale/zero 也已拷到 device，原始 INT4_GROUP
    // 权重（weight.cudaData）此后不再需要：GEMM 走 handle->tmWeight/tmScales。
    // 这里在 Prepare 之前就释放，并把当前设备池中的空闲显存真正归还给 OS；Prepare
    // 内部用的是原生 cudaMalloc，否则原始权重虽已空闲仍会滞留在 fastllm 显存池中。
    // 不能从 TP worker 清理其它设备：其它 rank 可能已经进入 NCCL，跨设备 cudaFree
    // 会等待那个 rank，而它同时在等待本 rank 提交同一个 collective，形成死锁。
    FastllmCudaInt4GroupReleaseOriginalWeight(weight);
    FastllmCudaClearBigBufferCurrentDevice();

    void *handle = fastllm::awq_sm70::Prepare(dU16, dScales, dZeros, K, N, numGroups, groupCnt, 0);

    FastllmCudaFree(dU16);
    FastllmCudaFree(dScales);
    FastllmCudaFree(dZeros);

    g_sm70AwqHandles[&weight] = handle;
    return handle != nullptr;
}

static bool FastllmCudaInt4GroupHasMarlinOnDevice(const fastllm::Data &weight) {
    return (int)weight.extraCudaData.size() > INT4GROUP_MARLIN_WORKSPACE_IDX &&
           (int)weight.extraCudaHalfData.size() > INT4GROUP_MARLIN_SCALES_HALF_IDX &&
           weight.extraCudaData[INT4GROUP_MARLIN_WEIGHT_IDX] != nullptr &&
           weight.extraCudaData[INT4GROUP_MARLIN_ZEROS_IDX] != nullptr &&
           weight.extraCudaData[INT4GROUP_MARLIN_WORKSPACE_IDX] != nullptr &&
           weight.extraCudaHalfData[INT4GROUP_MARLIN_SCALES_HALF_IDX] != nullptr;
}

static void FastllmCudaInt4GroupFallbackUnavailable() {
    printf("Error: INT4_GROUP original CUDA weight was released after Marlin repack; fallback path is unavailable.\n");
    throw("int4group marlin-only fallback error");
    exit(0);
}

static void FastllmCudaInt4GroupReleaseExtraCudaData(fastllm::Data &weight, int index) {
    if ((int)weight.extraCudaData.size() <= index || weight.extraCudaData[index] == nullptr) {
        return;
    }

    void *ptr = weight.extraCudaData[index];
    for (int i = 0; i < (int)weight.extraCudaHalfData.size(); i++) {
        if (weight.extraCudaHalfData[i] == ptr) {
            weight.extraCudaHalfData[i] = nullptr;
        }
    }
    FastllmCudaFree(ptr);
    weight.extraCudaData[index] = nullptr;
}

static void FastllmCudaInt4GroupReleaseFallbackCaches(fastllm::Data &weight) {
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_CUDA_SCALES_IDX);
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_CUDA_MINS_IDX);
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_CUDA_BIAS_IDX);
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_MOE_POINTER_TABLE_IDX);
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_MOE_QUANT_META_IDX);
    FastllmCudaInt4GroupReleaseExtraCudaData(weight, INT4GROUP_MOE_PACKED_ZEROS_IDX);
}

static void FastllmCudaInt4GroupReleaseOriginalWeight(fastllm::Data &weight) {
    if (weight.cudaData != nullptr) {
        FastllmCudaFree(weight.cudaData);
        weight.cudaData = nullptr;
    }
    FastllmCudaInt4GroupReleaseFallbackCaches(weight);
}

static void FastllmCudaInt4GroupEnsureScalesMinsAndBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.cudaData == nullptr) {
        FastllmCudaInt4GroupFallbackUnavailable();
    }

    if ((int)weight.extraCudaData.size() <= INT4GROUP_CUDA_BIAS_IDX) {
        weight.extraCudaData.resize(INT4GROUP_CUDA_BIAS_IDX + 1, nullptr);
    }

    cudaError_t state = cudaSuccess;
    int group = weight.group;
    const size_t quantMetaCount = (size_t)k * group;
    const bool useZeroPoint = weight.zeros.size() == quantMetaCount;

    if (weight.extraCudaData[INT4GROUP_CUDA_SCALES_IDX] == nullptr) {
        half *cudaScales;
        state = cudaMalloc(&cudaScales, k * group * sizeof(half));
        half *scales = new half[k * group];
        for (int i = 0; i < k * group; i++) {
            scales[i] = (half)weight.scales[i];
        }
        state = cudaMemcpy(cudaScales, scales, k * group * sizeof(half), cudaMemcpyHostToDevice);
        weight.extraCudaData[INT4GROUP_CUDA_SCALES_IDX] = (void*)cudaScales;
        delete[] scales;
    }

    if (weight.extraCudaData[INT4GROUP_CUDA_MINS_IDX] == nullptr) {
        half *cudaMins;
        state = cudaMalloc(&cudaMins, k * group * sizeof(half));
        half *mins = new half[k * group];
        for (int i = 0; i < k * group; i++) {
            mins[i] = useZeroPoint ? (half)weight.zeros[i] : (half)weight.mins[i];
        }
        state = cudaMemcpy(cudaMins, mins, k * group * sizeof(half), cudaMemcpyHostToDevice);
        delete[] mins;
        weight.extraCudaData[INT4GROUP_CUDA_MINS_IDX] = (void*)cudaMins;
    }

    if (weight.extraCudaData[INT4GROUP_CUDA_BIAS_IDX] == nullptr) {
        float *cudaBiasData;
        state = cudaMalloc(&cudaBiasData, k * sizeof(float));
        if (bias.dims.size() > 0) {
            state = cudaMemcpy(cudaBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(float));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaData[INT4GROUP_CUDA_BIAS_IDX] = (void*)cudaBiasData;
    }
}

bool FastllmCudaEmbeddingInt4Group(const fastllm::Data &input,
                                   fastllm::Data &weight,
                                   fastllm::Data &output) {
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT32 ||
        input.cudaData == nullptr ||
        weight.dataDevice != fastllm::DataDevice::CUDA ||
        weight.dataType != fastllm::DataType::INT4_GROUP ||
        weight.cudaData == nullptr || weight.dims.size() != 2 ||
        weight.group <= 0 || weight.groupCnt <= 0 ||
        weight.dims[1] % 2 != 0 || weight.dims[1] % weight.groupCnt != 0 ||
        (int) weight.scales.size() < weight.dims[0] * weight.group ||
        (int) weight.mins.size() < weight.dims[0] * weight.group ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataType != fastllm::DataType::FLOAT16 ||
        output.cudaData == nullptr) {
        return false;
    }
    int vocabSize = weight.dims[0];
    int embSize = weight.dims[1];
    int group = weight.group;
    int groupCnt = weight.groupCnt;
    bool useZeroPoint = weight.zeros.size() == (size_t) vocabSize * group;
    fastllm::Data emptyBias;
    FastllmCudaInt4GroupEnsureScalesMinsAndBiasOnDevice(weight, emptyBias, vocabSize);
    half *cudaScales = (half *) weight.extraCudaData[INT4GROUP_CUDA_SCALES_IDX];
    half *cudaMins = (half *) weight.extraCudaData[INT4GROUP_CUDA_MINS_IDX];
    if (cudaScales == nullptr || cudaMins == nullptr) {
        return false;
    }
    int inputLen = (int) input.Count(0);
    if (inputLen <= 0) {
        return true;
    }
    FastllmCudaInt4GroupEmbeddingKernel<256><<<inputLen, 256>>>(
        (const float *) input.cudaData, (const uint8_t *) weight.cudaData,
        cudaScales, cudaMins, (half *) output.cudaData,
        embSize, group, groupCnt, useZeroPoint);
    DeviceSync();
    return true;
}

bool FastllmCudaMatMulFloatInt4Group(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, 
                                    int n, int m, int k) {
    int group = weight.group, groupCnt = weight.groupCnt;
    const bool useZeroPoint = weight.zeros.size() == (size_t)k * group;
    FastllmCudaInt4GroupEnsureScalesMinsAndBiasOnDevice(weight, bias, k);

    half *cudaScales = (half*)weight.extraCudaData[INT4GROUP_CUDA_SCALES_IDX];
    half *cudaMins = (half*)weight.extraCudaData[INT4GROUP_CUDA_MINS_IDX];
    float *cudaBiasData = (float*)weight.extraCudaData[INT4GROUP_CUDA_BIAS_IDX];

    float *cudaInput = (float*)FastllmCudaPrepareInput(input);
    float *cudaOutput = (float*)FastllmCudaPrepareOutput(output);
    if (n >= 8) {
        auto fastllmCublasHandle = getFastllmCublasHandle();
        half *cudaFp16Input, *cudaFp16Output;
#ifdef CUDA_NO_TENSOR_CORE
        cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));

        float h_alpha = 1.0, h_beta = 0.0;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
#else
        cudaFp16Input = (half *) FastllmCudaMalloc((size_t)n * m * sizeof(half));
        cudaFp16Output = (half *) FastllmCudaMalloc((size_t)n * k * sizeof(half));

        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
#endif

        // 借 workspace 作为 INT4 -> FP16 weight 的反量化临时缓冲，按 K 维分块
        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        int len = n * m;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock>>>(cudaInput, cudaFp16Input,
                                                                                          len);

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);

            FastllmCudaInt4Group2HalfKernel <<< kc, 64 >>>(
                (uint8_t*)weight.cudaData + (size_t)kOff * m / 2,
                cudaScales + (size_t)kOff * group,
                cudaMins + (size_t)kOff * group,
                cudaFp16Weight, kc, m, group, groupCnt, useZeroPoint);

#ifdef CUDA_NO_TENSOR_CORE
            status = cublasGemmEx(fastllmCublasHandle,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  kc, n, m,
                                  &h_alpha, cudaFp16Weight, AType,
                                  m, cudaFp16Input, BType,
                                  m, &h_beta,
                                  cudaOutput + kOff, CType,
                                  k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
            status = cublasGemmEx(fastllmCublasHandle,
                                  CUBLAS_OP_T, CUBLAS_OP_N,
                                  kc, n, m,
                                  &h_alpha, cudaFp16Weight, AType,
                                  m, cudaFp16Input, BType,
                                  m, &h_beta,
                                  cudaFp16Output + kOff, CType,
                                  k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error. status = %d\n", status);
                throw("cublas error");
                exit(0);
            }
        }

        len = n * k;
#ifdef CUDA_NO_TENSOR_CORE
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
        }
        FastllmCudaFree(cudaFp16Input);
#else
        FastllmCudaHalf2FloatKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp16Output, cudaOutput,
                                                                                           len);
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>>(cudaOutput, cudaBiasData, k);
        }

        FastllmCudaFree(cudaFp16Input);
        FastllmCudaFree(cudaFp16Output);
#endif
        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        LaunchFastllmGemmFp32Int4Group(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData,
                                       cudaScales, cudaMins, n, m, k, group, groupCnt, useZeroPoint);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// 优化版本: 每个 warp 负责一行输出, 每个 lane 一次加载 8 个 INT4 权重字节 (uint2 = 16 个 nibble),
// 使用 warp shuffle 归约, 去除 shared memory 与 __syncthreads, 显著提升访存带宽利用率。
// 参照 FP8 的 FastllmGemvHalfFP8E4M3KernelWarpMultiRow。
// 要求 m % 16 == 0 且 groupCnt % 16 == 0 (AWQ groupCnt 32/64/128 均满足),
// 这样每 16 个元素的对齐单元必定落在同一量化组内, scale/min 取一次即可。
template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4GroupKernelWarpMultiRow(
        const half * __restrict__ A, const uint8_t * __restrict__ B,
        half * __restrict__ C, const half * __restrict__ bias,
        const half * __restrict__ scales, const half * __restrict__ mins,
        int m, int k, int group, int groupCnt, bool useZeroPoint) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const uint8_t *baseB = B + (size_t)st * (m / 2);
    const half *rowScales = scales + (size_t)st * group;
    const half *rowMins = mins + (size_t)st * group;

    float acc[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) acc[x] = 0.0f;

    const int numUnits = m >> 4;  // 每单元 16 个元素 (8 字节权重)
    for (int u = laneId; u < numUnits; u += 32) {
        const int i = u << 4;
        const int g = i / groupCnt;
        const float curScale = __half2float(__ldg(rowScales + g));
        const float curMin = __half2float(__ldg(rowMins + g));

        union_char8 bw;
        bw.in = *reinterpret_cast<const uint2 *>(baseB + (size_t)u * 8);
        // 解出 16 个权重值: 字节 b 的高 nibble = 元素 2b, 低 nibble = 元素 2b+1
        float wval[16];
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const uint8_t byteVal = bw.out[b];
            wval[b * 2] = FastllmCudaDequantInt4GroupHalfValue(
                (float)(byteVal >> 4), curScale, curMin, useZeroPoint);
            wval[b * 2 + 1] = FastllmCudaDequantInt4GroupHalfValue(
                (float)(byteVal & 15), curScale, curMin, useZeroPoint);
        }

#pragma unroll
        for (int x = 0; x < PART; x++) {
            const half *Ax = A + (size_t)x * m + i;
            union_half8 a0, a1;
            a0.in = *reinterpret_cast<const uint4 *>(Ax);
            a1.in = *reinterpret_cast<const uint4 *>(Ax + 8);
            float gsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++) gsum += (float)a0.out[j] * wval[j];
#pragma unroll
            for (int j = 0; j < 8; j++) gsum += (float)a1.out[j] * wval[8 + j];
            acc[x] += gsum;
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float r = acc[x];
            if (bias != nullptr) r += (float)bias[st];
            C[st + (size_t)k * x] = (half)r;
        }
    }
}

// group_size=256 specialization: every 16-element unit covers 16 elements,
// so the group index of unit u is simply u >> 4. This keeps the exact same
// lane traversal / accumulation order as the generic warp kernel (bitwise
// identical output) while removing the runtime integer division per unit.
template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4GroupG256KernelWarpMultiRow(
        const half * __restrict__ A, const uint8_t * __restrict__ B,
        half * __restrict__ C, const half * __restrict__ bias,
        const half * __restrict__ scales, const half * __restrict__ mins,
        int m, int k, int group, bool useZeroPoint) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const uint8_t *baseB = B + (size_t)st * (m / 2);
    const half *rowScales = scales + (size_t)st * group;
    const half *rowMins = mins + (size_t)st * group;

    float acc[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) acc[x] = 0.0f;

    const int numUnits = m >> 4;
#pragma unroll 4
    for (int u = laneId; u < numUnits; u += 32) {
        const int i = u << 4;
        const int g = u >> 4;
        const float curScale = __half2float(__ldg(rowScales + g));
        const float curMin = __half2float(__ldg(rowMins + g));

        union_char8 bw;
        bw.in = __ldcs(reinterpret_cast<const uint2 *>(baseB + (size_t)u * 8));
        float wval[16];
#pragma unroll
        for (int b = 0; b < 8; b++) {
            const uint8_t byteVal = bw.out[b];
            float w0 = FastllmCudaDequantInt4GroupValue(
                (float)(byteVal >> 4), curScale, curMin, useZeroPoint);
            float w1 = FastllmCudaDequantInt4GroupValue(
                (float)(byteVal & 15), curScale, curMin, useZeroPoint);
            half2 packed = __floats2half2_rn(w0, w1);
            float2 f2 = __half22float2(packed);
            wval[b * 2] = f2.x;
            wval[b * 2 + 1] = f2.y;
        }

#pragma unroll
        for (int x = 0; x < PART; x++) {
            const half *Ax = A + (size_t)x * m + i;
            union_half8 a0, a1;
            a0.in = *reinterpret_cast<const uint4 *>(Ax);
            a1.in = *reinterpret_cast<const uint4 *>(Ax + 8);
            float gsum = 0.0f;
#pragma unroll
            for (int j = 0; j < 8; j++) gsum += (float)a0.out[j] * wval[j];
#pragma unroll
            for (int j = 0; j < 8; j++) gsum += (float)a1.out[j] * wval[8 + j];
            acc[x] += gsum;
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffff, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float r = acc[x];
            if (bias != nullptr) r += (float)bias[st];
            C[st + (size_t)k * x] = (half)r;
        }
    }
}

void LaunchFastllmGemmFp16Int4Group(half *input, uint8_t *weight, half *output, half *bias,
                                    half *scales, half *mins, int n, int m, int k,
                                    int group, int groupCnt, bool useZeroPoint) {
    // 满足 16 对齐时走 warp 优化版 GEMV (参照 FP8 warp kernel)。
    if ((m & 15) == 0 && groupCnt > 0 && (groupCnt & 15) == 0) {
        constexpr int W = 8;  // 每个 block 8 个 warp (256 线程)
        const int grid = (k + W - 1) / W;
        static const bool disableG256 = []() {
            const char *value = std::getenv("FASTLLM_INT4G_DISABLE_G256_GEMV");
            return value != nullptr && value[0] != '\0' && std::string(value) != "0";
        }();
        if (!disableG256 && groupCnt == 256 && (m & 255) == 0) {
#define FASTLLM_INT4G_G256_LAUNCH(PARTVAL, OFF) \
        FastllmGemvHalfInt4GroupG256KernelWarpMultiRow<W, PARTVAL> <<< grid, W * 32 >>>( \
            input + (OFF) * m, weight, output + (OFF) * k, bias, scales, mins, m, k, group, useZeroPoint)
            switch (n) {
                case 1:  FASTLLM_INT4G_G256_LAUNCH(1, 0);  return;
                case 2:  FASTLLM_INT4G_G256_LAUNCH(2, 0);  return;
                case 3:  FASTLLM_INT4G_G256_LAUNCH(3, 0);  return;
                case 4:  FASTLLM_INT4G_G256_LAUNCH(4, 0);  return;
                case 5:  FASTLLM_INT4G_G256_LAUNCH(5, 0);  return;
                case 6:  FASTLLM_INT4G_G256_LAUNCH(6, 0);  return;
                case 7:  FASTLLM_INT4G_G256_LAUNCH(7, 0);  return;
                case 8:  FASTLLM_INT4G_G256_LAUNCH(8, 0);  return;
                default: break;
            }
            int i = 0;
            for (; i + 7 < n; i += 8) FASTLLM_INT4G_G256_LAUNCH(8, i);
            for (; i + 3 < n; i += 4) FASTLLM_INT4G_G256_LAUNCH(4, i);
            for (; i + 1 < n; i += 2) FASTLLM_INT4G_G256_LAUNCH(2, i);
            for (; i < n; i++)        FASTLLM_INT4G_G256_LAUNCH(1, i);
#undef FASTLLM_INT4G_G256_LAUNCH
            return;
        }
#define FASTLLM_INT4G_WARP_LAUNCH(PARTVAL, OFF) \
        FastllmGemvHalfInt4GroupKernelWarpMultiRow<W, PARTVAL> <<< grid, W * 32 >>>( \
            input + (OFF) * m, weight, output + (OFF) * k, bias, scales, mins, m, k, group, groupCnt, useZeroPoint)
        switch (n) {
            case 1:  FASTLLM_INT4G_WARP_LAUNCH(1, 0);  return;
            case 2:  FASTLLM_INT4G_WARP_LAUNCH(2, 0);  return;
            case 3:  FASTLLM_INT4G_WARP_LAUNCH(3, 0);  return;
            case 4:  FASTLLM_INT4G_WARP_LAUNCH(4, 0);  return;
            case 5:  FASTLLM_INT4G_WARP_LAUNCH(5, 0);  return;
            case 6:  FASTLLM_INT4G_WARP_LAUNCH(6, 0);  return;
            case 7:  FASTLLM_INT4G_WARP_LAUNCH(7, 0);  return;
            case 8:  FASTLLM_INT4G_WARP_LAUNCH(8, 0);  return;
            default: break;
        }
        int i = 0;
        for (; i + 7 < n; i += 8) FASTLLM_INT4G_WARP_LAUNCH(8, i);
        for (; i + 3 < n; i += 4) FASTLLM_INT4G_WARP_LAUNCH(4, i);
        for (; i + 1 < n; i += 2) FASTLLM_INT4G_WARP_LAUNCH(2, i);
        for (; i < n; i++)        FASTLLM_INT4G_WARP_LAUNCH(1, i);
#undef FASTLLM_INT4G_WARP_LAUNCH
        return;
    }

    if (n == 1) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 1> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 2) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 2> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 3) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 3> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 4) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 4> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 5) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 5> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 6) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 6> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 7) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 7> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 8) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 8> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 9) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 9> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 10) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 10> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 11) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 11> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 12) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 12> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 13) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 13> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 14) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 14> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 15) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 15> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else if (n == 16) {
        FastllmGemvHalfInt4GroupKernelMultiRow<64, 16> <<< k, 64 >>>(input, weight, output, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
    } else {
        for (int i = 0; i < n; i++) {
            FastllmGemvHalfInt4GroupKernelMultiRow<64, 1> <<< k, 64 >>>(input + i * m, weight, output + i * k, bias, scales, mins, m, k, group, groupCnt, useZeroPoint);
        }
        return;
    }
    
}

// ==================== group_size=256 W4A8 (INT4 weight / dynamic INT8 activation) ====================
// Muse-Glimmer official QAT uses INT4w + per-token INT8a. Each activation row
// is dynamically quantized to symmetric INT8, then the GEMV uses dp4a with
// per-(row, group) dequant metadata:
//   y = scale_x * sum_g ( scale_w[g] * dot(q_x, q_w) + min_w[g] * sum(q_x[g]) )
// Layout: q_w is 0..15 (high nibble = even column), scales/mins are per-row
// half arrays of length group (=m/256).

static void FastllmCudaInt4GroupEnsureHalfBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k);

static bool FastllmCudaInt4GroupG256W4A8Enabled() {
    static const bool enabled = []() {
        const char *value = std::getenv("FASTLLM_INT4G_DISABLE_G256_W4A8");
        return !(value != nullptr && value[0] != '\0' && std::string(value) != "0");
    }();
    return enabled;
}

__global__ void FastllmCudaInt4G256QuantizeActKernel(
        const half * __restrict__ A, int8_t * __restrict__ qA,
        float * __restrict__ scalesX, int32_t * __restrict__ sumsG,
        int rows, int m, int groups) {
    int row = blockIdx.x;
    if (row >= rows) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const half *rowA = A + (size_t)row * m;

    __shared__ float warpMax[8];
    float localMax = 0.0f;
    int chunks = m >> 3;
    for (int c = tid; c < chunks; c += blockDim.x) {
        union_half8 v;
        v.in = *reinterpret_cast<const uint4 *>(rowA + (size_t)c * 8);
#pragma unroll
        for (int j = 0; j < 8; j++) {
            float f = fabsf(__half2float(v.out[j]));
            localMax = fmaxf(localMax, f);
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, off));
    }
    if (lane == 0) warpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? warpMax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) warpMax[0] = v;
    }
    __syncthreads();

    float rowMax = warpMax[0];
    float invScale = rowMax > 0.0f ? 127.0f / rowMax : 0.0f;
    if (tid == 0) {
        scalesX[row] = rowMax > 0.0f ? rowMax * (1.0f / 127.0f) : 0.0f;
    }

    int8_t *rowQ = qA + (size_t)row * m;
    int32_t *rowSums = sumsG + (size_t)row * groups;
    for (int g = warp; g < groups; g += 8) {
        int idx = g * 256 + lane * 8;
        union_half8 v;
        v.in = *reinterpret_cast<const uint4 *>(rowA + idx);
        uint32_t lo = 0, hi = 0;
        int localSum = 0;
#pragma unroll
        for (int j = 0; j < 8; j++) {
            int q = __float2int_rn(__half2float(v.out[j]) * invScale);
            q = max(-127, min(127, q));
            localSum += q;
            uint32_t b = (uint32_t)(uint8_t)(int8_t)q;
            if (j < 4) lo |= b << (j * 8);
            else hi |= b << ((j - 4) * 8);
        }
        *reinterpret_cast<uint2 *>(rowQ + idx) = make_uint2(lo, hi);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            localSum += __shfl_down_sync(0xffffffffu, localSum, off);
        }
        if (lane == 0) rowSums[g] = localSum;
    }
}

template <int WARPS_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4GroupG256W4A8Kernel(
        const int8_t * __restrict__ qA, const float * __restrict__ scalesX,
        const int32_t * __restrict__ sumsG,
        const uint8_t * __restrict__ B, half * __restrict__ C,
        const half * __restrict__ bias,
        const half * __restrict__ scales, const half * __restrict__ mins,
        int m, int k, int group, int groups) {
    const int warpId = threadIdx.x >> 5;
    const int laneId = threadIdx.x & 31;
    const int st = blockIdx.x * WARPS_PER_BLOCK + warpId;
    if (st >= k) return;

    const uint8_t *baseB = B + (size_t)st * (m / 2);
    const half *rowScales = scales + (size_t)st * group;
    const half *rowMins = mins + (size_t)st * group;

    float acc[PART];
    float rowScaleX[PART];
#pragma unroll
    for (int x = 0; x < PART; x++) {
        acc[x] = 0.0f;
        rowScaleX[x] = scalesX[x];
    }

    const int laneGroup = laneId >> 4;
    const int laneInGroup = laneId & 15;
    for (int baseG = 0; baseG < groups; baseG += 2) {
        const int g = baseG + laneGroup;
        const bool active = g < groups;
        uint32_t whi0 = 0, wlo0 = 0, whi1 = 0, wlo1 = 0;
        float scaleW = 0.0f, minW = 0.0f;
        if (active) {
            union_char8 bw;
            bw.in = __ldcs(reinterpret_cast<const uint2 *>(
                baseB + (size_t)g * 128 + (size_t)laneInGroup * 8));
            whi0 = (bw.in.x >> 4) & 0x0F0F0F0Fu;
            wlo0 = bw.in.x & 0x0F0F0F0Fu;
            whi1 = (bw.in.y >> 4) & 0x0F0F0F0Fu;
            wlo1 = bw.in.y & 0x0F0F0F0Fu;
            scaleW = __half2float(__ldg(rowScales + g));
            minW = __half2float(__ldg(rowMins + g));
        }

#pragma unroll
        for (int x = 0; x < PART; x++) {
            int dot = 0;
            if (active) {
                const int8_t *ax = qA + (size_t)x * m +
                                    (size_t)g * 256 + laneInGroup * 16;
                uint4 act = *reinterpret_cast<const uint4 *>(ax);
                uint32_t even0 = __byte_perm(act.x, act.y, 0x6420u);
                uint32_t odd0 = __byte_perm(act.x, act.y, 0x7531u);
                dot = __dp4a((int)whi0, (int)even0, 0);
                dot = __dp4a((int)wlo0, (int)odd0, dot);
                uint32_t even1 = __byte_perm(act.z, act.w, 0x6420u);
                uint32_t odd1 = __byte_perm(act.z, act.w, 0x7531u);
                dot = __dp4a((int)whi1, (int)even1, dot);
                dot = __dp4a((int)wlo1, (int)odd1, dot);
            }
            dot += __shfl_xor_sync(0xffffffffu, dot, 8);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            if (active && laneInGroup == 0) {
                int32_t sumQ = __ldg(sumsG + (size_t)x * groups + g);
                acc[x] += rowScaleX[x] *
                          (scaleW * (float)dot + minW * (float)sumQ);
            }
        }
    }

#pragma unroll
    for (int x = 0; x < PART; x++) {
        float v = acc[x];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(0xffffffffu, v, off);
        }
        acc[x] = v;
    }

    if (laneId == 0) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            float r = acc[x];
            if (bias != nullptr) r += __half2float(bias[st]);
            C[st + (size_t)k * x] = (half)r;
        }
    }
}

static bool FastllmCudaLaunchInt4GroupG256W4A8Gemm(
        const int8_t *qA, const float *scalesX, const int32_t *sumsG,
        const uint8_t *packedWeight, half *cudaOutput, const half *cudaBias,
        const half *cudaScales, const half *cudaMins,
        int n, int m, int k, int groups) {
    constexpr int W = 8;
    const int grid = (k + W - 1) / W;
#define FASTLLM_INT4G_G256_W4A8_LAUNCH(PARTVAL, OFF) \
        FastllmGemvHalfInt4GroupG256W4A8Kernel<W, PARTVAL> <<< grid, W * 32 >>>( \
            qA + (size_t)(OFF) * m, scalesX + (OFF), sumsG + (size_t)(OFF) * groups, \
            packedWeight, cudaOutput + (size_t)(OFF) * k, cudaBias, \
            cudaScales, cudaMins, m, k, groups, groups)
    if (n <= 8) {
        switch (n) {
            case 1: FASTLLM_INT4G_G256_W4A8_LAUNCH(1, 0); break;
            case 2: FASTLLM_INT4G_G256_W4A8_LAUNCH(2, 0); break;
            case 3: FASTLLM_INT4G_G256_W4A8_LAUNCH(3, 0); break;
            case 4: FASTLLM_INT4G_G256_W4A8_LAUNCH(4, 0); break;
            case 5: FASTLLM_INT4G_G256_W4A8_LAUNCH(5, 0); break;
            case 6: FASTLLM_INT4G_G256_W4A8_LAUNCH(6, 0); break;
            case 7: FASTLLM_INT4G_G256_W4A8_LAUNCH(7, 0); break;
            case 8: FASTLLM_INT4G_G256_W4A8_LAUNCH(8, 0); break;
            default: break;
        }
    } else {
        int i = 0;
        for (; i + 7 < n; i += 8) FASTLLM_INT4G_G256_W4A8_LAUNCH(8, i);
        for (; i + 3 < n; i += 4) FASTLLM_INT4G_G256_W4A8_LAUNCH(4, i);
        for (; i + 1 < n; i += 2) FASTLLM_INT4G_G256_W4A8_LAUNCH(2, i);
        for (; i < n; i++)        FASTLLM_INT4G_G256_W4A8_LAUNCH(1, i);
    }
#undef FASTLLM_INT4G_G256_W4A8_LAUNCH
    return cudaGetLastError() == cudaSuccess;
}

static bool FastllmCudaInt4GroupG256W4A8Gemm(
        half *cudaInput, fastllm::Data &weight, const fastllm::Data &bias,
        half *cudaOutput, int n, int m, int k) {
    if (!FastllmCudaInt4GroupG256W4A8Enabled() ||
        weight.groupCnt != 256 || (m & 255) != 0 || n <= 0) {
        return false;
    }
    const int groups = weight.group;
    if (groups <= 0) return false;
    const uint8_t *packedWeight = (const uint8_t *)weight.cudaData;
    const half *cudaScales =
        (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
    const half *cudaMins =
        (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
    const half *cudaBias =
        (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX];
    if (packedWeight == nullptr || cudaScales == nullptr ||
        cudaMins == nullptr || cudaBias == nullptr) {
        return false;
    }

    const size_t qBytes = (size_t)n * m;
    const size_t scaleBytes = (size_t)n * sizeof(float);
    const size_t sumBytes = (size_t)n * groups * sizeof(int32_t);
    const size_t sumsOffset = (qBytes + scaleBytes + 15ULL) & ~15ULL;
    const size_t totalBytes = sumsOffset + sumBytes;
    size_t borrowedBytes = 0;
    bool ownScratch = false;
    void *scratch = FastllmBorrowCudaTempBuffer(
        totalBytes, &borrowedBytes, &ownScratch);
    if (scratch == nullptr || borrowedBytes < totalBytes) {
        FastllmReleaseCudaTempBuffer(scratch, ownScratch);
        return false;
    }

    int8_t *qA = (int8_t *)scratch;
    float *scalesX = (float *)((uint8_t *)scratch + qBytes);
    int32_t *sumsG = (int32_t *)((uint8_t *)scratch + sumsOffset);

    FastllmCudaInt4G256QuantizeActKernel<<<n, 256>>>(
        cudaInput, qA, scalesX, sumsG, n, m, groups);
    bool ok = FastllmCudaLaunchInt4GroupG256W4A8Gemm(
        qA, scalesX, sumsG, packedWeight, cudaOutput, cudaBias,
        cudaScales, cudaMins, n, m, k, groups);
    FastllmReleaseCudaTempBuffer(scratch, ownScratch);
    return ok;
}

static bool FastllmCudaInt4G256W4A8PrepareOutput(
        fastllm::Data &workspace, fastllm::DataType dataType,
        const std::vector<int> &dims, int device) {
    const bool reset = workspace.isFake ||
        workspace.dataDevice != fastllm::DataDevice::CUDA ||
        workspace.dataType != dataType ||
        workspace.cudaData == nullptr ||
        (!workspace.dataDeviceIds.empty() &&
         workspace.dataDeviceIds[0] != device);
    if (!reset && workspace.dims == dims &&
        workspace.expansionBytes >= workspace.GetBytes()) {
        return true;
    }
    if (reset) {
        if (workspace.isFake) {
            workspace.isFake = false;
            workspace.cpuData = nullptr;
            workspace.cudaData = nullptr;
            workspace.deviceData = nullptr;
            workspace.expansionSize = 0;
            workspace.expansionBytes = 0;
        } else {
            workspace.FreeSpace();
        }
        workspace.dataType = dataType;
        workspace.UpdateUnitSize();
        workspace.dataDevice = fastllm::DataDevice::CUDA;
        workspace.dataDeviceIds = {device};
        workspace.multiDeviceData = false;
    }
    workspace.Resize(dims);
    workspace.Allocate(false);
    return workspace.cudaData != nullptr;
}

bool FastllmCudaInt4GroupG256W4A8MultiLinear(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count) {
    if (!FastllmCudaInt4GroupG256W4A8Enabled() ||
        weights == nullptr || outputs == nullptr ||
        count <= 0 || count > 4 ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.cudaData == nullptr || input.multiDeviceData ||
        input.dims.empty() || input.dims.back() <= 0 ||
        input.dataDeviceIds.size() > 1) {
        return false;
    }
    const int m = input.dims.back();
    if ((m & 255) != 0) return false;
    const uint64_t inputCount = input.Count(0);
    if (inputCount / m > 16) return false;
    const int n = (int)(inputCount / m);
    if (n <= 0) return false;
    const int device = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];

    std::vector<const half *> weightScales(count, nullptr);
    std::vector<const half *> weightMins(count, nullptr);
    std::vector<const half *> weightBias(count, nullptr);
    std::vector<int> outputK(count, 0);
    std::vector<fastllm::Data> emptyBiasStorage(count);
    for (int i = 0; i < count; i++) {
        const fastllm::Data *w = weights[i];
        if (w == nullptr || outputs[i] == nullptr ||
            w->dataDevice != fastllm::DataDevice::CUDA ||
            w->dataType != fastllm::DataType::INT4_GROUP ||
            w->cudaData == nullptr || w->multiDeviceData ||
            w->dims.size() != 2 || w->dims[0] <= 0 || w->dims[1] != m ||
            w->groupCnt != 256 || w->group <= 0 ||
            (int)w->scales.size() < (size_t)w->dims[0] * w->group ||
            (int)w->mins.size() < (size_t)w->dims[0] * w->group ||
            w->zeros.size() == (size_t)w->dims[0] * w->group ||
            w->name.find(".mlp.experts.") != std::string::npos ||
            w->name.find(".block_sparse_moe.experts.") != std::string::npos ||
            (!w->dataDeviceIds.empty() && w->dataDeviceIds[0] != device)) {
            return false;
        }
        outputK[i] = w->dims[0];
    }

    const int groups = weights[0]->group;
    for (int i = 0; i < count; i++) {
        const fastllm::Data *w = weights[i];
        if (w->group != groups) return false;
        fastllm::Data &out = *outputs[i];
        // Validate output ownership/overlap before mutating anything.
        if (out.cudaData == input.cudaData ||
            out.cudaData == w->cudaData) {
            return false;
        }
        for (int j = 0; j < i; j++) {
            if (out.cudaData != nullptr && out.cudaData == outputs[j]->cudaData) {
                return false;
            }
        }
    }

    fastllm::CudaDeviceScope deviceGuard(input.dataDeviceIds);
    for (int i = 0; i < count; i++) {
        fastllm::Data &w = const_cast<fastllm::Data &>(*weights[i]);
        FastllmCudaInt4GroupEnsureHalfBiasOnDevice(w, emptyBiasStorage[i], outputK[i]);
        weightScales[i] =
            (const half *)w.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
        weightMins[i] =
            (const half *)w.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
        weightBias[i] =
            (const half *)w.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX];
        if (weightScales[i] == nullptr || weightMins[i] == nullptr ||
            weightBias[i] == nullptr) {
            return false;
        }
    }

    const size_t qBytes = (size_t)n * m;
    const size_t scaleBytes = (size_t)n * sizeof(float);
    const size_t sumBytes = (size_t)n * groups * sizeof(int32_t);
    const size_t sumsOffset = (qBytes + scaleBytes + 15ULL) & ~15ULL;
    const size_t totalBytes = sumsOffset + sumBytes;
    size_t borrowedBytes = 0;
    bool ownScratch = false;
    void *scratch = FastllmBorrowCudaTempBuffer(
        totalBytes, &borrowedBytes, &ownScratch);
    if (scratch == nullptr || borrowedBytes < totalBytes) {
        FastllmReleaseCudaTempBuffer(scratch, ownScratch);
        return false;
    }

    for (int i = 0; i < count; i++) {
        std::vector<int> dims = input.dims;
        dims.back() = outputK[i];
        if (!FastllmCudaInt4G256W4A8PrepareOutput(
                *outputs[i], input.dataType, dims, device)) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
    }

    int8_t *qA = (int8_t *)scratch;
    float *scalesX = (float *)((uint8_t *)scratch + qBytes);
    int32_t *sumsG = (int32_t *)((uint8_t *)scratch + sumsOffset);
    FastllmCudaInt4G256QuantizeActKernel<<<n, 256>>>(
        (const half *)input.cudaData, qA, scalesX, sumsG, n, m, groups);

    bool ok = true;
    for (int i = 0; i < count && ok; i++) {
        ok = FastllmCudaLaunchInt4GroupG256W4A8Gemm(
            qA, scalesX, sumsG, (const uint8_t *)weights[i]->cudaData,
            (half *)outputs[i]->cudaData, weightBias[i],
            weightScales[i], weightMins[i], n, m, outputK[i], groups);
    }
    FastllmReleaseCudaTempBuffer(scratch, ownScratch);
    return ok;
}

__global__ void FastllmCudaInt4GroupToMarlinQWeightKernel(const uint8_t *weight, uint32_t *qweight, int m, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int packsPerRow = m / 8;
    int total = packsPerRow * k;
    if (idx >= total) {
        return;
    }

    int pack = idx / k;
    int out = idx - pack * k;
    int xBase = pack * 8;
    const uint8_t *row = weight + (size_t)out * m / 2;

    uint32_t v = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        uint8_t packed = row[(xBase + i) >> 1];
        uint32_t q = ((xBase + i) & 1) ? (packed & 15) : (packed >> 4);
        v |= q << (i * 4);
    }
    qweight[idx] = v;
}

static bool FastllmCudaInt4GroupMarlinEnabled(int n, int m, int k, int groupCnt) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    int dev = 0;
    int major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
        major * 10 + minor < 75) {
        return false;
    }
    return n >= 1 && (groupCnt == 32 || groupCnt == 128) && m % groupCnt == 0 &&
           groupCnt % 16 == 0 && m % 64 == 0 && k % 64 == 0;
#endif
}

static void FastllmBuildMarlinPermutedScalesAndZeros(const fastllm::Data &weight,
                                                      std::vector<half> &scales,
                                                      std::vector<uint32_t> &zeros,
                                                      int m, int k) {
    int group = weight.group;
    scales.resize((size_t)group * k);
    std::vector<uint8_t> zeroValues((size_t)group * k);

    const int scalePerm[64] = {
        0, 8, 16, 24, 32, 40, 48, 56,
        1, 9, 17, 25, 33, 41, 49, 57,
        2, 10, 18, 26, 34, 42, 50, 58,
        3, 11, 19, 27, 35, 43, 51, 59,
        4, 12, 20, 28, 36, 44, 52, 60,
        5, 13, 21, 29, 37, 45, 53, 61,
        6, 14, 22, 30, 38, 46, 54, 62,
        7, 15, 23, 31, 39, 47, 55, 63
    };
    const int zpInterleave[8] = {0, 2, 4, 6, 1, 3, 5, 7};

    std::vector<float> scaleGN((size_t)group * k);
    std::vector<uint8_t> zeroGN((size_t)group * k);
    for (int g = 0; g < group; g++) {
        for (int out = 0; out < k; out++) {
            size_t dst = (size_t)g * k + out;
            size_t src = (size_t)out * group + g;
            float s = weight.scales[src];
            float minv = weight.mins[src];
            int z = weight.zeros.size() == (size_t)k * group
                ? weight.zeros[src]
                : (s == 0.0f ? 0 : (int)std::lroundf(-minv / s));
            z = std::max(0, std::min(15, z));
            scaleGN[dst] = s;
            zeroGN[dst] = (uint8_t)z;
        }
    }

    for (size_t base = 0; base < scaleGN.size(); base += 64) {
#pragma unroll
        for (int i = 0; i < 64; i++) {
            scales[base + i] = (half)scaleGN[base + scalePerm[i]];
            zeroValues[base + i] = zeroGN[base + scalePerm[i]];
        }
    }

    for (size_t base = 0; base < zeroValues.size(); base += 8) {
        uint8_t tmp[8];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            tmp[i] = zeroValues[base + zpInterleave[i]];
        }
        uint32_t packed = 0;
#pragma unroll
        for (int i = 0; i < 8; i++) {
            packed |= ((uint32_t)tmp[i]) << (i * 4);
        }
        zeros.push_back(packed);
    }
}

static bool FastllmCudaInt4GroupEnsureMarlinOnDevice(fastllm::Data &weight, int m, int k) {
    if (FastllmCudaInt4GroupHasMarlinOnDevice(weight)) {
        return true;
    }

    if (weight.group <= 0 || weight.groupCnt <= 0 ||
        weight.scales.size() != (size_t)k * weight.group ||
        weight.mins.size() != (size_t)k * weight.group ||
        weight.cudaData == nullptr) {
        return false;
    }

    size_t qweightCount = (size_t)(m / 8) * k;
    uint32_t *stdQWeight = (uint32_t*)FastllmCudaMalloc(qweightCount * sizeof(uint32_t));
    uint32_t *marlinQWeight = (uint32_t*)FastllmCudaMalloc(qweightCount * sizeof(uint32_t));

    int threads = 256;
    int blocks = (int)((qweightCount + threads - 1) / threads);
    FastllmCudaInt4GroupToMarlinQWeightKernel <<< blocks, threads >>>(
        (const uint8_t*)weight.cudaData, stdQWeight, m, k);

    bool repacked = FastllmCudaGptqMarlinRepack(stdQWeight, marlinQWeight, m, k);
    FastllmCudaFree(stdQWeight);
    if (!repacked) {
        FastllmCudaFree(marlinQWeight);
        return false;
    }
    FastllmCudaInt4GroupReleaseOriginalWeight(weight);
    // Repacking temporarily needs the source INT4 buffer and an unpacked GPTQ
    // buffer in addition to the final Marlin buffer. FastllmCudaFree normally
    // keeps both temporary allocations in the reusable pool; when many MoE
    // experts are prepared lazily that pool can retain several GB and starve
    // KV/prefill allocations. The final Marlin buffer is still marked busy, so
    // clearing idle pool entries here only releases the two obsolete buffers.
    FastllmCudaClearBigBufferCurrentDevice();

    std::vector<half> hostScales;
    std::vector<uint32_t> hostZeros;
    hostZeros.reserve((size_t)weight.group * k / 8);
    FastllmBuildMarlinPermutedScalesAndZeros(weight, hostScales, hostZeros, m, k);

    half *marlinScales = (half*)FastllmCudaMalloc(hostScales.size() * sizeof(half));
    uint32_t *marlinZeros = (uint32_t*)FastllmCudaMalloc(hostZeros.size() * sizeof(uint32_t));
    FastllmCudaCopyFromHostToDevice(marlinScales, hostScales.data(), hostScales.size() * sizeof(half));
    FastllmCudaCopyFromHostToDevice(marlinZeros, hostZeros.data(), hostZeros.size() * sizeof(uint32_t));

    int workspaceInts = std::max(1, (k / 64) * 16);
    int *workspace = (int*)FastllmCudaMalloc((size_t)workspaceInts * sizeof(int));
    FastllmCudaMemset0(workspace, (size_t)workspaceInts * sizeof(int));

    if ((int)weight.extraCudaData.size() <= INT4GROUP_MARLIN_WORKSPACE_IDX) {
        weight.extraCudaData.resize(INT4GROUP_MARLIN_WORKSPACE_IDX + 1, nullptr);
    }
    weight.extraCudaData[INT4GROUP_MARLIN_WEIGHT_IDX] = (void*)marlinQWeight;
    weight.extraCudaData[INT4GROUP_MARLIN_ZEROS_IDX] = (void*)marlinZeros;
    weight.extraCudaData[INT4GROUP_MARLIN_WORKSPACE_IDX] = (void*)workspace;

    if ((int)weight.extraCudaHalfData.size() <= INT4GROUP_MARLIN_SCALES_HALF_IDX) {
        weight.extraCudaHalfData.resize(INT4GROUP_MARLIN_SCALES_HALF_IDX + 1, nullptr);
    }
    weight.extraCudaHalfData[INT4GROUP_MARLIN_SCALES_HALF_IDX] = (void*)marlinScales;
    return true;
}

static half *FastllmCudaInt4GroupEnsureHalfBiasDataOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if ((int)weight.extraCudaHalfData.size() <= INT4GROUP_HALF_BIAS_IDX) {
        weight.extraCudaHalfData.resize(INT4GROUP_HALF_BIAS_IDX + 1, nullptr);
    }
    if (weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX] == nullptr) {
        half *cudaBiasData;
        cudaError_t state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX] = (void*)cudaBiasData;
    }
    return (half*)weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX];
}

bool FastllmCudaPrepareInt4GroupWeight(fastllm::Data &weight) {
    if (weight.dataType != fastllm::DataType::INT4_GROUP ||
        weight.dims.size() != 2 || weight.dataDeviceIds.empty()) {
        return false;
    }

    // Routed experts still need their source AWQ tensors for the fused decode
    // pointer table, so they must not be eagerly converted to either backend.
    const bool routedMoeWeight =
        weight.name.find(".mlp.experts.") != std::string::npos ||
        weight.name.find(".block_sparse_moe.experts.") != std::string::npos;
    if (routedMoeWeight) {
        return false;
    }

    const int previousDevice = FastllmCudaGetDevice();
    const int device = weight.dataDeviceIds.front();
    FastllmCudaSetDevice(device);
    const int k = weight.dims[0];
    const int m = weight.dims[1];
    const int group = weight.group;
    const bool hasZeroPoints =
        group > 0 && weight.zeros.size() == (size_t)k * group;

    bool prepared = FastllmCudaInt4GroupHasMarlinOnDevice(weight);
    if (!prepared && weight.cudaData != nullptr && hasZeroPoints &&
        FastllmCudaInt4GroupMarlinEnabled(1, m, k, weight.groupCnt)) {
        prepared = FastllmCudaInt4GroupEnsureMarlinOnDevice(weight, m, k);
    }
    if (!prepared) {
        prepared = FastllmCudaInt4GroupHasSm70AwqOnDevice(weight);
    }
    if (!prepared && weight.cudaData != nullptr && hasZeroPoints &&
        FastllmCudaInt4GroupSm70AwqEnabled(1, m, k, weight.groupCnt)) {
        prepared = FastllmCudaInt4GroupEnsureSm70AwqOnDevice(weight, m, k);
    }
    if (prepared) {
        FastllmCudaInt4GroupReleaseHostMetadata(weight);
    }

    FastllmCudaSetDevice(previousDevice);
    return prepared;
}

static void FastllmCudaInt4GroupEnsureHalfBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    FastllmCudaInt4GroupEnsureScalesMinsAndBiasOnDevice(weight, bias, k);
    if ((int)weight.extraCudaHalfData.size() <= INT4GROUP_HALF_BIAS_IDX) {
        weight.extraCudaHalfData.resize(INT4GROUP_HALF_BIAS_IDX + 1, nullptr);
    }
    if (weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX] == nullptr) {
        weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX] =
            weight.extraCudaData[INT4GROUP_CUDA_SCALES_IDX];
    }
    if (weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX] == nullptr) {
        weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX] =
            weight.extraCudaData[INT4GROUP_CUDA_MINS_IDX];
    }
    FastllmCudaInt4GroupEnsureHalfBiasDataOnDevice(weight, bias, k);
}

namespace {
    static constexpr int INT4GROUP_MOE_WARPS = 8;

    __device__ __forceinline__ float FastllmCudaLoadInt4GroupPackedZero(
            const uint8_t *zeros, size_t index) {
        const uint8_t packed = __ldg(zeros + (index >> 1));
        return (float)((index & 1) ? (packed & 15) : (packed >> 4));
    }

    struct Int4GroupMoeBatch1Table {
        const uint8_t **gateupWeights = nullptr;
        const uint8_t **downWeights = nullptr;
        const half *gateupScales = nullptr;
        const half *gateupOffsets = nullptr;
        const half *downScales = nullptr;
        const half *downOffsets = nullptr;
        const uint8_t *gateupPackedZeros = nullptr;
        const uint8_t *downPackedZeros = nullptr;
        bool useZeroPoint = false;
        int expertCount = 0;
        int hidden = 0;
        int inter = 0;
        int gateupRows = 0;
        int gateupGroup = 0;
        int gateupGroupCnt = 0;
        int downGroup = 0;
        int downGroupCnt = 0;
    };

    static bool PrepareInt4GroupMoeBatch1Table(fastllm::Data **weights,
                                                int weightsBatch,
                                                Int4GroupMoeBatch1Table &table) {
        if (weights == nullptr || weightsBatch < 4 || (weightsBatch & 1) != 0 ||
            weights[0] != nullptr || weights[1] != nullptr ||
            weights[2] == nullptr || weights[3] == nullptr) {
            return false;
        }

        const int expertCount = weightsBatch / 2 - 1;
        fastllm::Data &firstGateup = *weights[2];
        fastllm::Data &firstDown = *weights[3];
        if (firstGateup.dataType != fastllm::DataType::INT4_GROUP ||
            firstDown.dataType != fastllm::DataType::INT4_GROUP ||
            firstGateup.dims.size() != 2 || firstDown.dims.size() != 2 ||
            (firstGateup.dims[0] & 1) != 0) {
            return false;
        }

        const int gateupRows = firstGateup.dims[0];
        const int inter = gateupRows / 2;
        const int hidden = firstGateup.dims[1];
        if (expertCount <= 0 || inter <= 0 || hidden <= 0 ||
            firstDown.dims[0] != hidden || firstDown.dims[1] != inter ||
            hidden % 16 != 0 || inter % 16 != 0 ||
            firstGateup.group <= 0 || firstGateup.groupCnt <= 0 ||
            firstDown.group <= 0 || firstDown.groupCnt <= 0 ||
            firstGateup.groupCnt % 16 != 0 || firstDown.groupCnt % 16 != 0) {
            return false;
        }

        const int gateupGroup = firstGateup.group;
        const int gateupGroupCnt = firstGateup.groupCnt;
        const int downGroup = firstDown.group;
        const int downGroupCnt = firstDown.groupCnt;
        const size_t gateupPerExpert = (size_t)gateupRows * gateupGroup;
        const size_t downPerExpert = (size_t)hidden * downGroup;
        const bool useZeroPoint = firstGateup.zeros.size() == gateupPerExpert &&
                                  firstDown.zeros.size() == downPerExpert;

        for (int expert = 0; expert < expertCount; expert++) {
            fastllm::Data *gateup = weights[(expert + 1) * 2];
            fastllm::Data *down = weights[(expert + 1) * 2 + 1];
            if (gateup == nullptr || down == nullptr ||
                gateup->dataType != fastllm::DataType::INT4_GROUP ||
                down->dataType != fastllm::DataType::INT4_GROUP ||
                gateup->dims != firstGateup.dims || down->dims != firstDown.dims ||
                gateup->group != gateupGroup || gateup->groupCnt != gateupGroupCnt ||
                down->group != downGroup || down->groupCnt != downGroupCnt ||
                gateup->cudaData == nullptr || down->cudaData == nullptr ||
                gateup->scales.size() != gateupPerExpert || gateup->mins.size() != gateupPerExpert ||
                down->scales.size() != downPerExpert || down->mins.size() != downPerExpert ||
                (gateup->zeros.size() == gateupPerExpert) != useZeroPoint ||
                (down->zeros.size() == downPerExpert) != useZeroPoint) {
                return false;
            }
        }

        if ((int)firstGateup.extraCudaData.size() <=
                INT4GROUP_MOE_PACKED_ZEROS_IDX) {
            firstGateup.extraCudaData.resize(
                INT4GROUP_MOE_PACKED_ZEROS_IDX + 1, nullptr);
        }

        void *pointerBlock = firstGateup.extraCudaData[INT4GROUP_MOE_POINTER_TABLE_IDX];
        void *quantMetaBlock = firstGateup.extraCudaData[INT4GROUP_MOE_QUANT_META_IDX];
        void *packedZeroBlock =
            firstGateup.extraCudaData[INT4GROUP_MOE_PACKED_ZEROS_IDX];
        if (pointerBlock == nullptr || quantMetaBlock == nullptr) {
            std::vector<uint8_t*> hostPointers((size_t)expertCount * 2);
            for (int expert = 0; expert < expertCount; expert++) {
                hostPointers[expert] = (uint8_t*)weights[(expert + 1) * 2]->cudaData;
                hostPointers[expertCount + expert] = (uint8_t*)weights[(expert + 1) * 2 + 1]->cudaData;
            }

            const size_t gateupCount = gateupPerExpert * expertCount;
            const size_t downCount = downPerExpert * expertCount;
            const size_t gateupPackedBytes = (gateupCount + 1) / 2;
            const size_t downPackedBytes = (downCount + 1) / 2;
            // AWQ zero points are exact integers in [0, 15].  Store them as
            // nibbles so the fused kernels read less metadata, and omit the
            // otherwise redundant FP16 zero-point arrays.
            bool packedZerosValid = useZeroPoint;
            std::vector<uint8_t> hostPackedZeros(
                packedZerosValid ?
                    gateupPackedBytes + downPackedBytes : 0, 0);
            auto packZero = [&](size_t base, size_t index, float value) {
                int zero = (int)value;
                if (zero < 0 || zero > 15 || value != (float)zero) {
                    packedZerosValid = false;
                    return;
                }
                uint8_t &packed = hostPackedZeros[base + (index >> 1)];
                if (index & 1) {
                    packed |= (uint8_t)zero;
                } else {
                    packed |= (uint8_t)(zero << 4);
                }
            };
            if (packedZerosValid) {
                for (int expert = 0; expert < expertCount; expert++) {
                    const fastllm::Data &gateup =
                        *weights[(expert + 1) * 2];
                    const fastllm::Data &down =
                        *weights[(expert + 1) * 2 + 1];
                    for (size_t i = 0; i < gateupPerExpert; i++) {
                        size_t index =
                            (size_t)expert * gateupPerExpert + i;
                        packZero(0, index, gateup.zeros[i]);
                    }
                    for (size_t i = 0; i < downPerExpert; i++) {
                        size_t index =
                            (size_t)expert * downPerExpert + i;
                        packZero(gateupPackedBytes, index, down.zeros[i]);
                    }
                }
            }

            if (packedZerosValid) {
                packedZeroBlock =
                    FastllmCudaMalloc(hostPackedZeros.size() * sizeof(uint8_t));
            }
            const bool usePackedZeros = packedZeroBlock != nullptr;
            const size_t gateupScaleOffset = 0;
            const size_t gateupMinOffset = gateupCount;
            const size_t downScaleOffset = usePackedZeros ?
                gateupCount : gateupCount * 2;
            const size_t downMinOffset = gateupCount * 2 + downCount;
            std::vector<half> hostMeta(
                usePackedZeros ?
                    gateupCount + downCount :
                    gateupCount * 2 + downCount * 2);
            for (int expert = 0; expert < expertCount; expert++) {
                const fastllm::Data &gateup = *weights[(expert + 1) * 2];
                const fastllm::Data &down =
                    *weights[(expert + 1) * 2 + 1];
                for (size_t i = 0; i < gateupPerExpert; i++) {
                    size_t index =
                        (size_t)expert * gateupPerExpert + i;
                    hostMeta[gateupScaleOffset + index] =
                        (half)gateup.scales[i];
                    if (!usePackedZeros) {
                        hostMeta[gateupMinOffset + index] = useZeroPoint ?
                            (half)gateup.zeros[i] : (half)gateup.mins[i];
                    }
                }
                for (size_t i = 0; i < downPerExpert; i++) {
                    size_t index =
                        (size_t)expert * downPerExpert + i;
                    hostMeta[downScaleOffset + index] =
                        (half)down.scales[i];
                    if (!usePackedZeros) {
                        hostMeta[downMinOffset + index] = useZeroPoint ?
                            (half)down.zeros[i] : (half)down.mins[i];
                    }
                }
            }

            pointerBlock = FastllmCudaMalloc(hostPointers.size() * sizeof(uint8_t*));
            quantMetaBlock = FastllmCudaMalloc(hostMeta.size() * sizeof(half));
            if (pointerBlock == nullptr || quantMetaBlock == nullptr) {
                if (pointerBlock != nullptr) FastllmCudaFree(pointerBlock);
                if (quantMetaBlock != nullptr) FastllmCudaFree(quantMetaBlock);
                if (packedZeroBlock != nullptr) FastllmCudaFree(packedZeroBlock);
                return false;
            }
            FastllmCudaCopyFromHostToDevice(pointerBlock, hostPointers.data(),
                                            hostPointers.size() * sizeof(uint8_t*));
            FastllmCudaCopyFromHostToDevice(quantMetaBlock, hostMeta.data(),
                                            hostMeta.size() * sizeof(half));
            if (packedZeroBlock != nullptr) {
                FastllmCudaCopyFromHostToDevice(
                    packedZeroBlock, hostPackedZeros.data(),
                    hostPackedZeros.size() * sizeof(uint8_t));
            }
            firstGateup.extraCudaData[INT4GROUP_MOE_POINTER_TABLE_IDX] = pointerBlock;
            firstGateup.extraCudaData[INT4GROUP_MOE_QUANT_META_IDX] = quantMetaBlock;
            firstGateup.extraCudaData[INT4GROUP_MOE_PACKED_ZEROS_IDX] =
                packedZeroBlock;
        }

        const size_t gateupCount = gateupPerExpert * expertCount;
        const size_t downCount = downPerExpert * expertCount;
        const size_t gateupPackedBytes = (gateupCount + 1) / 2;
        const bool usePackedZeros = packedZeroBlock != nullptr;
        table.gateupWeights = (const uint8_t**)pointerBlock;
        table.downWeights = table.gateupWeights + expertCount;
        table.gateupScales = (const half*)quantMetaBlock;
        table.gateupOffsets = usePackedZeros ?
            nullptr : table.gateupScales + gateupCount;
        table.downScales = usePackedZeros ?
            table.gateupScales + gateupCount :
            table.gateupOffsets + gateupCount;
        table.downOffsets = usePackedZeros ?
            nullptr : table.downScales + downCount;
        table.gateupPackedZeros = (const uint8_t*)packedZeroBlock;
        table.downPackedZeros = table.gateupPackedZeros == nullptr ? nullptr :
            table.gateupPackedZeros + gateupPackedBytes;
        table.useZeroPoint = useZeroPoint;
        table.expertCount = expertCount;
        table.hidden = hidden;
        table.inter = inter;
        table.gateupRows = gateupRows;
        table.gateupGroup = gateupGroup;
        table.gateupGroupCnt = gateupGroupCnt;
        table.downGroup = downGroup;
        table.downGroupCnt = downGroupCnt;
        return true;
    }

    template <int WARPS_PER_BLOCK, bool PACKED_ZEROS>
    __global__ void FastllmCudaInt4GroupMoeGateupSwigluSmallBatchKernel(
            const half *input,
            const uint8_t *const *gateupWeights,
            const half *scales,
            const half *mins,
            const uint8_t *packedZeros,
            const int32_t *indices,
            half *middle,
            int batch, int topk, int expertCount, int hidden, int inter,
            int gateupRows, int group, int groupCnt, bool useZeroPoint) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int task = blockIdx.x * WARPS_PER_BLOCK + warp;
        const int totalTasks = batch * topk * inter;
        if (task >= totalTasks) {
            return;
        }

        const int routedRow = task / inter;
        const int out = task - routedRow * inter;
        const int inputRow = routedRow / topk;
        const int expert = __ldg(indices + routedRow);
        const half *rowInput = input + (size_t)inputRow * hidden;
        float gateAcc = 0.0f;
        float upAcc = 0.0f;
        if (expert >= 0 && expert < expertCount) {
            const uint8_t *weight = gateupWeights[expert];
            if (weight != nullptr) {
                const int gateRow = out;
                const int upRow = inter + out;
                const uint8_t *gateWeight = weight + (size_t)gateRow * hidden / 2;
                const uint8_t *upWeight = weight + (size_t)upRow * hidden / 2;
                const size_t gateMeta =
                    ((size_t)expert * gateupRows + gateRow) * group;
                const size_t upMeta =
                    ((size_t)expert * gateupRows + upRow) * group;
                const half *gateScales = scales + gateMeta;
                const half *gateMins =
                    PACKED_ZEROS ? nullptr : mins + gateMeta;
                const half *upScales = scales + upMeta;
                const half *upMins =
                    PACKED_ZEROS ? nullptr : mins + upMeta;
                const int units = hidden >> 4;
                for (int unit = lane; unit < units; unit += 32) {
                    const int x = unit << 4;
                    const int gid = x / groupCnt;
                    const float gateScale = __half2float(__ldg(gateScales + gid));
                    const float upScale = __half2float(__ldg(upScales + gid));
                    const float gateMin = PACKED_ZEROS ?
                        FastllmCudaLoadInt4GroupPackedZero(
                            packedZeros, gateMeta + gid) :
                        __half2float(__ldg(gateMins + gid));
                    const float upMin = PACKED_ZEROS ?
                        FastllmCudaLoadInt4GroupPackedZero(
                            packedZeros, upMeta + gid) :
                        __half2float(__ldg(upMins + gid));
                    union_char8 gatePacked, upPacked;
                    union_half8 input0, input1;
                    gatePacked.in = *reinterpret_cast<const uint2*>(gateWeight + (size_t)unit * 8);
                    upPacked.in = *reinterpret_cast<const uint2*>(upWeight + (size_t)unit * 8);
                    input0.in = *reinterpret_cast<const uint4*>(rowInput + x);
                    input1.in = *reinterpret_cast<const uint4*>(rowInput + x + 8);
                    float gateSum = 0.0f;
                    float upSum = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int pair = (i & 3) * 2;
                        const float a0 = i < 4 ? __half2float(input0.out[pair])
                                               : __half2float(input1.out[pair]);
                        const float a1 = i < 4 ? __half2float(input0.out[pair + 1])
                                               : __half2float(input1.out[pair + 1]);
                        const uint8_t g0 = gatePacked.out[i];
                        const uint8_t u0 = upPacked.out[i];
                        gateSum += a0 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(g0 >> 4), gateScale, gateMin,
                            PACKED_ZEROS || useZeroPoint);
                        gateSum += a1 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(g0 & 15), gateScale, gateMin,
                            PACKED_ZEROS || useZeroPoint);
                        upSum += a0 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(u0 >> 4), upScale, upMin,
                            PACKED_ZEROS || useZeroPoint);
                        upSum += a1 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(u0 & 15), upScale, upMin,
                            PACKED_ZEROS || useZeroPoint);
                    }
                    // Keep the same reduction grouping as the standalone
                    // small-row INT4_GROUP GEMV used by the generic MoE path.
                    gateAcc += gateSum;
                    upAcc += upSum;
                }
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            gateAcc += __shfl_down_sync(0xffffffff, gateAcc, offset);
            upAcc += __shfl_down_sync(0xffffffff, upAcc, offset);
        }
        if (lane == 0) {
            // The generic path materializes gate/up in FP16 before running its
            // FP16 SwiGLU kernel. Preserve those rounding points for speculative
            // multi-token validation.
            half gateValue = __float2half_rn(gateAcc);
            half upValue = __float2half_rn(upAcc);
            half activated = __hmul(
                __hdiv(gateValue,
                       __hadd(__float2half(1.0f), hexp(-gateValue))),
                upValue);
            middle[(size_t)routedRow * inter + out] = activated;
        }
    }

    template <int WARPS_PER_BLOCK, bool PACKED_ZEROS>
    __global__ void FastllmCudaInt4GroupMoeDownReduceSmallBatchKernel(
            const half *middle,
            const uint8_t *const *downWeights,
            const half *scales,
            const half *mins,
            const uint8_t *packedZeros,
            const int32_t *indices,
            const float *scores,
            half *output,
            int batch, int topk, int expertCount, int hidden, int inter,
            int group, int groupCnt, bool useZeroPoint) {
        __shared__ float routeValues[WARPS_PER_BLOCK];
        const int route = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int inputRow = blockIdx.x / hidden;
        const int out = blockIdx.x - inputRow * hidden;
        float acc = 0.0f;
        if (inputRow < batch && route < topk) {
            const int routedRow = inputRow * topk + route;
            const int expert = __ldg(indices + routedRow);
            if (expert >= 0 && expert < expertCount) {
                const uint8_t *weight = downWeights[expert];
                if (weight != nullptr) {
                    const uint8_t *rowWeight = weight + (size_t)out * inter / 2;
                    const size_t rowMeta =
                        ((size_t)expert * hidden + out) * group;
                    const half *rowScales = scales + rowMeta;
                    const half *rowMins =
                        PACKED_ZEROS ? nullptr : mins + rowMeta;
                    const half *routeInput = middle + (size_t)routedRow * inter;
                    const int units = inter >> 4;
                    for (int unit = lane; unit < units; unit += 32) {
                        const int x = unit << 4;
                        const int gid = x / groupCnt;
                        const float scale = __half2float(__ldg(rowScales + gid));
                        const float minValue = PACKED_ZEROS ?
                            FastllmCudaLoadInt4GroupPackedZero(
                                packedZeros, rowMeta + gid) :
                            __half2float(__ldg(rowMins + gid));
                        union_char8 packed;
                        union_half8 input0, input1;
                        packed.in = *reinterpret_cast<const uint2*>(rowWeight + (size_t)unit * 8);
                        input0.in = *reinterpret_cast<const uint4*>(routeInput + x);
                        input1.in = *reinterpret_cast<const uint4*>(routeInput + x + 8);
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const uint8_t q = packed.out[i];
                            const int pair = (i & 3) * 2;
                            const float a0 = i < 4 ? __half2float(input0.out[pair])
                                                   : __half2float(input1.out[pair]);
                            const float a1 = i < 4 ? __half2float(input0.out[pair + 1])
                                                   : __half2float(input1.out[pair + 1]);
                            acc += a0 * FastllmCudaDequantInt4GroupHalfValue(
                                (float)(q >> 4), scale, minValue,
                                PACKED_ZEROS || useZeroPoint);
                            acc += a1 * FastllmCudaDequantInt4GroupHalfValue(
                                (float)(q & 15), scale, minValue,
                                PACKED_ZEROS || useZeroPoint);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, offset);
        }
        if (lane == 0) {
            // The generic path rounds each expert's down projection to FP16
            // before applying the router score.
            routeValues[route] = inputRow < batch && route < topk ?
                __half2float(__float2half_rn(acc)) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            // Generic MergeMOE visits experts in ascending expert-id order and
            // rounds the destination after every scored add.
            unsigned int usedRoutes = 0;
            half sum = __float2half(0.0f);
            for (int step = 0; step < topk; step++) {
                int bestRoute = -1;
                int bestExpert = expertCount;
                for (int candidate = 0; candidate < topk; candidate++) {
                    if ((usedRoutes & (1u << candidate)) != 0) {
                        continue;
                    }
                    int expert = __ldg(indices + inputRow * topk + candidate);
                    if (expert < bestExpert) {
                        bestExpert = expert;
                        bestRoute = candidate;
                    }
                }
                if (bestRoute < 0 || bestExpert < 0 || bestExpert >= expertCount) {
                    break;
                }
                usedRoutes |= 1u << bestRoute;
                int routedRow = inputRow * topk + bestRoute;
                sum = __float2half_rn(
                    __half2float(sum) +
                    __ldg(scores + routedRow) * routeValues[bestRoute]);
            }
            output[(size_t)inputRow * hidden + out] = sum;
        }
    }

    // Keep the established batch-1 kernels separate and byte-for-byte
    // equivalent to the pre-MTP path. Speculative validation uses different
    // FP16 materialization points, but enabling it must not perturb ordinary
    // token-at-a-time decode.
    template <int WARPS_PER_BLOCK, bool PACKED_ZEROS>
    __global__ void FastllmCudaInt4GroupMoeGateupSwigluBatch1Kernel(
            const half *input,
            const uint8_t *const *gateupWeights,
            const half *scales,
            const half *mins,
            const uint8_t *packedZeros,
            const int32_t *indices,
            half *middle,
            int topk, int expertCount, int hidden, int inter,
            int gateupRows, int group, int groupCnt, bool useZeroPoint) {
        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int task = blockIdx.x * WARPS_PER_BLOCK + warp;
        const int totalTasks = topk * inter;
        if (task >= totalTasks) {
            return;
        }

        const int route = task / inter;
        const int out = task - route * inter;
        const int expert = __ldg(indices + route);
        float gateAcc = 0.0f;
        float upAcc = 0.0f;
        if (expert >= 0 && expert < expertCount) {
            const uint8_t *weight = gateupWeights[expert];
            if (weight != nullptr) {
                const int gateRow = out;
                const int upRow = inter + out;
                const uint8_t *gateWeight = weight + (size_t)gateRow * hidden / 2;
                const uint8_t *upWeight = weight + (size_t)upRow * hidden / 2;
                const size_t gateMeta =
                    ((size_t)expert * gateupRows + gateRow) * group;
                const size_t upMeta =
                    ((size_t)expert * gateupRows + upRow) * group;
                const half *gateScales = scales + gateMeta;
                const half *gateMins =
                    PACKED_ZEROS ? nullptr : mins + gateMeta;
                const half *upScales = scales + upMeta;
                const half *upMins =
                    PACKED_ZEROS ? nullptr : mins + upMeta;
                const int units = hidden >> 4;
                for (int unit = lane; unit < units; unit += 32) {
                    const int x = unit << 4;
                    const int gid = x / groupCnt;
                    const float gateScale = __half2float(__ldg(gateScales + gid));
                    const float upScale = __half2float(__ldg(upScales + gid));
                    const float gateMin = PACKED_ZEROS ?
                        FastllmCudaLoadInt4GroupPackedZero(
                            packedZeros, gateMeta + gid) :
                        __half2float(__ldg(gateMins + gid));
                    const float upMin = PACKED_ZEROS ?
                        FastllmCudaLoadInt4GroupPackedZero(
                            packedZeros, upMeta + gid) :
                        __half2float(__ldg(upMins + gid));
                    union_char8 gatePacked, upPacked;
                    union_half8 input0, input1;
                    gatePacked.in = *reinterpret_cast<const uint2*>(gateWeight + (size_t)unit * 8);
                    upPacked.in = *reinterpret_cast<const uint2*>(upWeight + (size_t)unit * 8);
                    input0.in = *reinterpret_cast<const uint4*>(input + x);
                    input1.in = *reinterpret_cast<const uint4*>(input + x + 8);
#pragma unroll
                    for (int i = 0; i < 8; i++) {
                        const int pair = (i & 3) * 2;
                        const float a0 = i < 4 ? __half2float(input0.out[pair])
                                               : __half2float(input1.out[pair]);
                        const float a1 = i < 4 ? __half2float(input0.out[pair + 1])
                                               : __half2float(input1.out[pair + 1]);
                        const uint8_t g0 = gatePacked.out[i];
                        const uint8_t u0 = upPacked.out[i];
                        gateAcc += a0 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(g0 >> 4), gateScale, gateMin,
                            PACKED_ZEROS || useZeroPoint);
                        gateAcc += a1 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(g0 & 15), gateScale, gateMin,
                            PACKED_ZEROS || useZeroPoint);
                        upAcc += a0 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(u0 >> 4), upScale, upMin,
                            PACKED_ZEROS || useZeroPoint);
                        upAcc += a1 * FastllmCudaDequantInt4GroupHalfValue(
                            (float)(u0 & 15), upScale, upMin,
                            PACKED_ZEROS || useZeroPoint);
                    }
                }
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            gateAcc += __shfl_down_sync(0xffffffff, gateAcc, offset);
            upAcc += __shfl_down_sync(0xffffffff, upAcc, offset);
        }
        if (lane == 0) {
            const float activated = gateAcc / (1.0f + expf(-gateAcc));
            middle[(size_t)route * inter + out] = __float2half_rn(activated * upAcc);
        }
    }

    template <int ROUTES_PER_BLOCK, int LANES_PER_ROUTE, bool PACKED_ZEROS>
    __global__ void FastllmCudaInt4GroupMoeDownReduceBatch1Kernel(
            const half *middle,
            const uint8_t *const *downWeights,
            const half *scales,
            const half *mins,
            const uint8_t *packedZeros,
            const int32_t *indices,
            const float *scores,
            half *output,
            int topk, int expertCount, int hidden, int inter,
            int group, int groupCnt, bool useZeroPoint) {
        __shared__ float routeValues[ROUTES_PER_BLOCK];
        const int route = threadIdx.x / LANES_PER_ROUTE;
        const int lane = threadIdx.x & (LANES_PER_ROUTE - 1);
        const int out = blockIdx.x;
        float acc = 0.0f;
        if (route < topk) {
            const int expert = __ldg(indices + route);
            if (expert >= 0 && expert < expertCount) {
                const uint8_t *weight = downWeights[expert];
                if (weight != nullptr) {
                    const uint8_t *rowWeight = weight + (size_t)out * inter / 2;
                    const size_t rowMeta =
                        ((size_t)expert * hidden + out) * group;
                    const half *rowScales = scales + rowMeta;
                    const half *rowMins =
                        PACKED_ZEROS ? nullptr : mins + rowMeta;
                    const half *routeInput = middle + (size_t)route * inter;
                    const int units = inter >> 4;
                    for (int unit = lane; unit < units; unit += LANES_PER_ROUTE) {
                        const int x = unit << 4;
                        const int gid = x / groupCnt;
                        const float scale = __half2float(__ldg(rowScales + gid));
                        const float minValue = PACKED_ZEROS ?
                            FastllmCudaLoadInt4GroupPackedZero(
                                packedZeros, rowMeta + gid) :
                            __half2float(__ldg(rowMins + gid));
                        union_char8 packed;
                        union_half8 input0, input1;
                        packed.in = *reinterpret_cast<const uint2*>(rowWeight + (size_t)unit * 8);
                        input0.in = *reinterpret_cast<const uint4*>(routeInput + x);
                        input1.in = *reinterpret_cast<const uint4*>(routeInput + x + 8);
#pragma unroll
                        for (int i = 0; i < 8; i++) {
                            const uint8_t q = packed.out[i];
                            const int pair = (i & 3) * 2;
                            const float a0 = i < 4 ? __half2float(input0.out[pair])
                                                   : __half2float(input1.out[pair]);
                            const float a1 = i < 4 ? __half2float(input0.out[pair + 1])
                                                   : __half2float(input1.out[pair + 1]);
                            acc += a0 * FastllmCudaDequantInt4GroupHalfValue(
                                (float)(q >> 4), scale, minValue,
                                PACKED_ZEROS || useZeroPoint);
                            acc += a1 * FastllmCudaDequantInt4GroupHalfValue(
                                (float)(q & 15), scale, minValue,
                                PACKED_ZEROS || useZeroPoint);
                        }
                    }
                }
            }
        }

#pragma unroll
        for (int offset = LANES_PER_ROUTE / 2; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xffffffff, acc, offset, LANES_PER_ROUTE);
        }
        if (lane == 0) {
            routeValues[route] = route < topk ? acc * __ldg(scores + route) : 0.0f;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            float sum = 0.0f;
#pragma unroll
            for (int i = 0; i < ROUTES_PER_BLOCK; i++) {
                sum += routeValues[i];
            }
            output[out] = __float2half_rn(sum);
        }
    }
}

bool FastllmCudaHalfMergeMOEInt4GroupSmallBatchIndexed(
        const fastllm::Data &input,
        fastllm::Data &scratch,
        fastllm::Data &output,
        fastllm::Data **weights,
        int weightsBatch,
        const int32_t *indices,
        const float *scores,
        int batch,
        int topk) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.dims.size() != 2 || input.dims[0] != batch ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        indices == nullptr || scores == nullptr ||
        batch <= 1 || batch > 64 ||
        topk <= 0 || topk > INT4GROUP_MOE_WARPS) {
        return false;
    }

    Int4GroupMoeBatch1Table table;
    if (!PrepareInt4GroupMoeBatch1Table(weights, weightsBatch, table) ||
        input.dims[1] != table.hidden) {
        return false;
    }

    scratch.dataType = fastllm::DataType::FLOAT16;
    scratch.dataDevice = fastllm::DataDevice::CUDA;
    scratch.dataDeviceIds = input.dataDeviceIds;
    scratch.Resize({batch * topk, table.inter});
    scratch.Allocate(false);
    if (scratch.cudaData == nullptr) {
        return false;
    }

    const int gateupTasks = batch * topk * table.inter;
    const int blocks =
        (gateupTasks + INT4GROUP_MOE_WARPS - 1) / INT4GROUP_MOE_WARPS;
    const bool usePackedZeros =
        table.useZeroPoint && table.gateupPackedZeros != nullptr &&
        table.downPackedZeros != nullptr;
    if (usePackedZeros) {
        FastllmCudaInt4GroupMoeGateupSwigluSmallBatchKernel<
            INT4GROUP_MOE_WARPS, true>
            <<< blocks, INT4GROUP_MOE_WARPS * 32,
                 0, cudaStreamPerThread >>>(
                (const half*)input.cudaData, table.gateupWeights,
                table.gateupScales, table.gateupOffsets,
                table.gateupPackedZeros, indices,
                (half*)scratch.cudaData, batch, topk, table.expertCount,
                table.hidden, table.inter, table.gateupRows,
                table.gateupGroup, table.gateupGroupCnt, true);
        FastllmCudaInt4GroupMoeDownReduceSmallBatchKernel<
            INT4GROUP_MOE_WARPS, true>
            <<< batch * table.hidden, INT4GROUP_MOE_WARPS * 32,
                 0, cudaStreamPerThread >>>(
                (const half*)scratch.cudaData, table.downWeights,
                table.downScales, table.downOffsets,
                table.downPackedZeros, indices, scores,
                (half*)output.cudaData, batch, topk, table.expertCount,
                table.hidden, table.inter, table.downGroup,
                table.downGroupCnt, true);
    } else {
        FastllmCudaInt4GroupMoeGateupSwigluSmallBatchKernel<
            INT4GROUP_MOE_WARPS, false>
            <<< blocks, INT4GROUP_MOE_WARPS * 32,
                 0, cudaStreamPerThread >>>(
                (const half*)input.cudaData, table.gateupWeights,
                table.gateupScales, table.gateupOffsets, nullptr, indices,
                (half*)scratch.cudaData, batch, topk, table.expertCount,
                table.hidden, table.inter, table.gateupRows,
                table.gateupGroup, table.gateupGroupCnt,
                table.useZeroPoint);
        FastllmCudaInt4GroupMoeDownReduceSmallBatchKernel<
            INT4GROUP_MOE_WARPS, false>
            <<< batch * table.hidden, INT4GROUP_MOE_WARPS * 32,
                 0, cudaStreamPerThread >>>(
                (const half*)scratch.cudaData, table.downWeights,
                table.downScales, table.downOffsets, nullptr,
                indices, scores, (half*)output.cudaData,
                batch, topk, table.expertCount, table.hidden,
                table.inter, table.downGroup, table.downGroupCnt,
                table.useZeroPoint);
    }
    cudaError_t state = cudaGetLastError();
    if (state != cudaSuccess) {
        checkCudaErrors("Error: CUDA INT4_GROUP small-batch fused MoE failed.", state);
        return false;
    }
    return true;
#endif
}

bool FastllmCudaHalfMergeMOEInt4GroupBatch1Indexed(const fastllm::Data &input,
                                                   fastllm::Data &scratch,
                                                   fastllm::Data &output,
                                                   fastllm::Data **weights,
                                                   int weightsBatch,
                                                   const int32_t *indices,
                                                   const float *scores,
                                                   int topk) {
#ifdef CUDA_NO_TENSOR_CORE
    return false;
#else
    if (input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.dims.size() != 2 || input.dims[0] != 1 ||
        input.cudaData == nullptr || output.cudaData == nullptr ||
        indices == nullptr || scores == nullptr ||
        topk <= 0 || topk > INT4GROUP_MOE_WARPS) {
        return false;
    }

    Int4GroupMoeBatch1Table table;
    if (!PrepareInt4GroupMoeBatch1Table(weights, weightsBatch, table) ||
        input.dims[1] != table.hidden) {
        return false;
    }

    scratch.dataType = fastllm::DataType::FLOAT16;
    scratch.dataDevice = fastllm::DataDevice::CUDA;
    scratch.dataDeviceIds = input.dataDeviceIds;
    scratch.Resize({topk, table.inter});
    scratch.Allocate(false);
    if (scratch.cudaData == nullptr) {
        return false;
    }

    const int gateupTasks = topk * table.inter;
    const bool usePackedZeros =
        table.useZeroPoint && table.gateupPackedZeros != nullptr &&
        table.downPackedZeros != nullptr;
    if (usePackedZeros) {
        FastllmCudaInt4GroupMoeGateupSwigluBatch1Kernel<
            INT4GROUP_MOE_WARPS, true>
            <<< (gateupTasks + INT4GROUP_MOE_WARPS - 1) /
                     INT4GROUP_MOE_WARPS,
                 INT4GROUP_MOE_WARPS * 32, 0, cudaStreamPerThread >>>(
                (const half*)input.cudaData, table.gateupWeights,
                table.gateupScales, table.gateupOffsets,
                table.gateupPackedZeros, indices,
                (half*)scratch.cudaData, topk, table.expertCount,
                table.hidden, table.inter, table.gateupRows,
                table.gateupGroup, table.gateupGroupCnt, true);
    } else {
        FastllmCudaInt4GroupMoeGateupSwigluBatch1Kernel<
            INT4GROUP_MOE_WARPS, false>
            <<< (gateupTasks + INT4GROUP_MOE_WARPS - 1) /
                     INT4GROUP_MOE_WARPS,
                 INT4GROUP_MOE_WARPS * 32, 0, cudaStreamPerThread >>>(
                (const half*)input.cudaData, table.gateupWeights,
                table.gateupScales, table.gateupOffsets, nullptr, indices,
                (half*)scratch.cudaData, topk, table.expertCount,
                table.hidden, table.inter, table.gateupRows,
                table.gateupGroup, table.gateupGroupCnt,
                table.useZeroPoint);
    }
    if (table.inter == 256) {
        if (usePackedZeros) {
            FastllmCudaInt4GroupMoeDownReduceBatch1Kernel<
                INT4GROUP_MOE_WARPS, 16, true>
                <<< table.hidden, INT4GROUP_MOE_WARPS * 16,
                     0, cudaStreamPerThread >>>(
                    (const half*)scratch.cudaData, table.downWeights,
                    table.downScales, table.downOffsets,
                    table.downPackedZeros, indices, scores,
                    (half*)output.cudaData, topk, table.expertCount,
                    table.hidden, table.inter, table.downGroup,
                    table.downGroupCnt, true);
        } else {
            FastllmCudaInt4GroupMoeDownReduceBatch1Kernel<
                INT4GROUP_MOE_WARPS, 16, false>
                <<< table.hidden, INT4GROUP_MOE_WARPS * 16,
                     0, cudaStreamPerThread >>>(
                    (const half*)scratch.cudaData, table.downWeights,
                    table.downScales, table.downOffsets, nullptr,
                    indices, scores, (half*)output.cudaData, topk,
                    table.expertCount, table.hidden, table.inter,
                    table.downGroup, table.downGroupCnt,
                    table.useZeroPoint);
        }
    } else {
        if (usePackedZeros) {
            FastllmCudaInt4GroupMoeDownReduceBatch1Kernel<
                INT4GROUP_MOE_WARPS, 32, true>
                <<< table.hidden, INT4GROUP_MOE_WARPS * 32,
                     0, cudaStreamPerThread >>>(
                    (const half*)scratch.cudaData, table.downWeights,
                    table.downScales, table.downOffsets,
                    table.downPackedZeros, indices, scores,
                    (half*)output.cudaData, topk, table.expertCount,
                    table.hidden, table.inter, table.downGroup,
                    table.downGroupCnt, true);
        } else {
            FastllmCudaInt4GroupMoeDownReduceBatch1Kernel<
                INT4GROUP_MOE_WARPS, 32, false>
                <<< table.hidden, INT4GROUP_MOE_WARPS * 32,
                     0, cudaStreamPerThread >>>(
                    (const half*)scratch.cudaData, table.downWeights,
                    table.downScales, table.downOffsets, nullptr,
                    indices, scores, (half*)output.cudaData, topk,
                    table.expertCount, table.hidden, table.inter,
                    table.downGroup, table.downGroupCnt,
                    table.useZeroPoint);
        }
    }
    cudaError_t state = cudaGetLastError();
    if (state != cudaSuccess) {
        checkCudaErrors("Error: CUDA INT4_GROUP batch-1 fused MoE failed.", state);
        return false;
    }
    return true;
#endif
}

// ==================== group_size=256 prefill W8A8 (INT8 tensor core via cuBLAS) ====================
// Prefill n>16 currently dequantizes INT4_GROUP to FP16 scratch and calls FP16
// cuBLAS GEMM. This path instead requantizes each weight row to symmetric INT8
// (per-row scale) once per linear call, dynamically quantizes activations to
// symmetric INT8 per token (reusing the W4A8 quantizer), and calls INT8
// cuBLAS GEMM with INT32 accumulation, then applies per-row/per-column scales
// while converting to FP16. The weight scratch is bounded by the shared temp
// workspace; activation/output tiles are sized to fit the remaining bytes.

static bool FastllmCudaInt4GroupG256W8A8PrefillEnabled() {
    static const bool enabled = []() {
        const char *value = std::getenv("FASTLLM_INT4G_DISABLE_G256_W8A8_PREFILL");
        return !(value != nullptr && value[0] != '\0' && std::string(value) != "0");
    }();
    return enabled;
}

union FastllmInt4GInt8x16 {
    uint4 in;
    int8_t out[16];
};

__global__ void FastllmCudaInt4G256RepackWeightInt8Kernel(
        const uint8_t * __restrict__ packed,
        const half * __restrict__ scales, const half * __restrict__ mins,
        int8_t * __restrict__ out, float * __restrict__ rowScales,
        int k, int m, int groups) {
    int row = blockIdx.x;
    if (row >= k) return;
    int tid = threadIdx.x;
    int warp = tid >> 5;
    int lane = tid & 31;
    const uint8_t *rowW = packed + (size_t)row * (m >> 1);
    const half *rowS = scales + (size_t)row * groups;
    const half *rowM = mins + (size_t)row * groups;

    __shared__ float warpMax[8];
    float localMax = 0.0f;
    int chunks = m >> 4;
    for (int c = tid; c < chunks; c += blockDim.x) {
        union_char8 bw;
        bw.in = *reinterpret_cast<const uint2 *>(rowW + (size_t)c * 8);
        int g = c >> 4;
        float s = __half2float(__ldg(rowS + g));
        float mn = __half2float(__ldg(rowM + g));
#pragma unroll
        for (int b = 0; b < 8; b++) {
            uint8_t v = bw.out[b];
            float w0 = s * (float)(v >> 4) + mn;
            float w1 = s * (float)(v & 15) + mn;
            localMax = fmaxf(localMax, fmaxf(fabsf(w0), fabsf(w1)));
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        localMax = fmaxf(localMax, __shfl_down_sync(0xffffffffu, localMax, off));
    }
    if (lane == 0) warpMax[warp] = localMax;
    __syncthreads();
    if (warp == 0) {
        float v = lane < 8 ? warpMax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
        }
        if (lane == 0) warpMax[0] = v;
    }
    __syncthreads();

    float rowMax = warpMax[0];
    float invScale = rowMax > 0.0f ? 127.0f / rowMax : 0.0f;
    if (tid == 0) {
        rowScales[row] = rowMax > 0.0f ? rowMax * (1.0f / 127.0f) : 0.0f;
    }

    int8_t *outRow = out + (size_t)row * m;
    for (int c = tid; c < chunks; c += blockDim.x) {
        union_char8 bw;
        bw.in = *reinterpret_cast<const uint2 *>(rowW + (size_t)c * 8);
        int g = c >> 4;
        float s = __half2float(__ldg(rowS + g));
        float mn = __half2float(__ldg(rowM + g));
        FastllmInt4GInt8x16 packedOut;
#pragma unroll
        for (int b = 0; b < 8; b++) {
            uint8_t v = bw.out[b];
            int q0 = __float2int_rn((s * (float)(v >> 4) + mn) * invScale);
            int q1 = __float2int_rn((s * (float)(v & 15) + mn) * invScale);
            q0 = max(-127, min(127, q0));
            q1 = max(-127, min(127, q1));
            packedOut.out[b * 2] = (int8_t)q0;
            packedOut.out[b * 2 + 1] = (int8_t)q1;
        }
        *reinterpret_cast<uint4 *>(outRow + (size_t)c * 16) = packedOut.in;
    }
}

__global__ void FastllmCudaInt4G256W8A8ScaleKernel(
        const int32_t * __restrict__ C, half * __restrict__ out,
        const float * __restrict__ scaleX, const float * __restrict__ scaleW,
        const half * __restrict__ bias, int k) {
    int row = blockIdx.y;
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= k) return;
    size_t idx = (size_t)row * k + col;
    float v = (float)C[idx] * scaleX[row] * scaleW[col];
    if (bias != nullptr) v += __half2float(bias[col]);
    out[idx] = (half)v;
}

static bool FastllmCudaInt4GroupG256W8A8PrefillGemm(
        half *cudaInput, fastllm::Data &weight, const half *cudaBias,
        half *cudaOutput, int n, int m, int k) {
    if (!FastllmCudaInt4GroupG256W8A8PrefillEnabled() ||
        weight.groupCnt != 256 || (m & 255) != 0 || n <= 16) {
        return false;
    }
    const int groups = weight.group;
    if (groups <= 0 || m != groups * 256) return false;
    const uint8_t *packedWeight = (const uint8_t *)weight.cudaData;
    const half *cudaScales =
        (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
    const half *cudaMins =
        (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
    if (packedWeight == nullptr || cudaScales == nullptr ||
        cudaMins == nullptr || cudaOutput == nullptr) {
        return false;
    }

    const size_t wInt8Bytes = (size_t)k * m;
    const size_t wScaleOffset = (wInt8Bytes + 15ULL) & ~15ULL;
    const size_t wScaleBytes = (size_t)k * sizeof(float);
    const size_t chunkOffset = (wScaleOffset + wScaleBytes + 15ULL) & ~15ULL;

    auto chunkLayout = [&](int rows, size_t &scaleXOff, size_t &sumsOff,
                           size_t &cOff) -> size_t {
        size_t qBytes = (size_t)rows * m;
        scaleXOff = qBytes;
        sumsOff = (qBytes + (size_t)rows * sizeof(float) + 15ULL) & ~15ULL;
        cOff = (sumsOff + (size_t)rows * groups * sizeof(int32_t) + 15ULL) & ~15ULL;
        return cOff + (size_t)rows * k * sizeof(int32_t);
    };

    const int desiredTile = std::min(n, 2048);
    size_t scaleXOff = 0, sumsOff = 0, cOff = 0;
    size_t desiredChunk = chunkLayout(desiredTile, scaleXOff, sumsOff, cOff);
    size_t desiredNeed = chunkOffset + desiredChunk + 64;
    size_t borrowedBytes = 0;
    bool ownScratch = false;
    void *scratch = FastllmBorrowCudaTempBuffer(
        desiredNeed, &borrowedBytes, &ownScratch);
    if (scratch == nullptr || borrowedBytes < chunkOffset + 64) {
        FastllmReleaseCudaTempBuffer(scratch, ownScratch);
        return false;
    }
    int tile = desiredTile;
    size_t chunkBytes = desiredChunk;
    if (chunkOffset + chunkBytes + 64 > borrowedBytes) {
        const size_t perRowBytes = (size_t)m + sizeof(float) +
            (size_t)groups * sizeof(int32_t) + (size_t)k * sizeof(int32_t) + 48;
        size_t remaining = borrowedBytes > chunkOffset ? borrowedBytes - chunkOffset : 0;
        size_t maxTile = remaining > 64 ? (remaining - 64) / perRowBytes : 0;
        tile = (int)std::min<size_t>(maxTile, (size_t)desiredTile);
        if (tile < 1) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
        chunkBytes = chunkLayout(tile, scaleXOff, sumsOff, cOff);
        while (tile > 1 && chunkOffset + chunkBytes + 64 > borrowedBytes) {
            tile /= 2;
            chunkBytes = chunkLayout(tile, scaleXOff, sumsOff, cOff);
        }
        if (chunkOffset + chunkBytes + 64 > borrowedBytes) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
    }
    const size_t qBytes = (size_t)tile * m;

    int8_t *weightInt8 = (int8_t *)scratch;
    float *weightScales = (float *)((uint8_t *)scratch + wScaleOffset);
    uint8_t *chunkBase = (uint8_t *)scratch + chunkOffset;
    int8_t *qA = (int8_t *)chunkBase;
    float *scalesX = (float *)(chunkBase + scaleXOff);
    int32_t *sumsG = (int32_t *)(chunkBase + sumsOff);
    int32_t *cInt32 = (int32_t *)(chunkBase + cOff);

    FastllmCudaInt4G256RepackWeightInt8Kernel<<<k, 256>>>(
        packedWeight, cudaScales, cudaMins, weightInt8, weightScales,
        k, m, groups);

    cublasHandle_t handle = getFastllmCublasHandle();
    int32_t alpha = 1, beta = 0;
    for (int offset = 0; offset < n; offset += tile) {
        int rows = std::min(tile, n - offset);
        FastllmCudaInt4G256QuantizeActKernel<<<rows, 256>>>(
            cudaInput + (size_t)offset * m, qA, scalesX, sumsG,
            rows, m, groups);
        cublasStatus_t status = cublasGemmEx(
            handle, CUBLAS_OP_T, CUBLAS_OP_N,
            k, rows, m,
            &alpha,
            weightInt8, CUDA_R_8I, m,
            qA, CUDA_R_8I, m,
            &beta,
            cInt32, CUDA_R_32I, k,
            CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        if (status != CUBLAS_STATUS_SUCCESS) {
            printf("Error: cublas int8 error. status = %d\n", status);
            throw("cublas error");
        }
        dim3 grid((k + 255) / 256, rows);
        FastllmCudaInt4G256W8A8ScaleKernel<<<grid, 256>>>(
            cInt32, cudaOutput + (size_t)offset * k, scalesX, weightScales,
            cudaBias, k);
    }
    FastllmReleaseCudaTempBuffer(scratch, ownScratch);
    return cudaGetLastError() == cudaSuccess;
}

static bool FastllmCudaInt4G256W8A8PrepareMultiOutput(
        fastllm::Data &out, fastllm::DataType dataType,
        const std::vector<int> &dims, int device) {
    const bool reset = out.isFake ||
        out.dataDevice != fastllm::DataDevice::CUDA ||
        out.dataType != dataType ||
        out.cudaData == nullptr ||
        out.dataDeviceIds.size() != 1 ||
        out.dataDeviceIds[0] != device;
    if (!reset && out.dims == dims &&
        out.expansionBytes >= out.GetBytes()) {
        return true;
    }
    if (reset) {
        if (out.isFake) {
            out.isFake = false;
            out.cpuData = nullptr;
            out.cudaData = nullptr;
            out.deviceData = nullptr;
            out.expansionSize = 0;
            out.expansionBytes = 0;
        } else {
            out.FreeSpace();
        }
        out.dataType = dataType;
        out.UpdateUnitSize();
        out.dataDevice = fastllm::DataDevice::CUDA;
        out.dataDeviceIds = {device};
        out.multiDeviceData = false;
    }
    out.Resize(dims);
    out.Allocate(false);
    return out.cudaData != nullptr;
}

// Prefill W8A8 path for multiple weights sharing one FP16 input. The input
// activation is quantized once to full [n, m] INT8 (instead of once per
// weight and per row tile), then each weight is repacked to INT8 and run
// through the same cuBLAS INT8 GEMM + scale epilogue as the single-linear
// path. This removes repeated QKV+gate and MLP gate/up activation
// quantization in Muse-Glimmer prefill.
bool FastllmCudaInt4GroupG256W8A8MultiLinear(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count) {
    if (!FastllmCudaInt4GroupG256W8A8PrefillEnabled() ||
        weights == nullptr || outputs == nullptr ||
        count <= 0 || count > 4 ||
        input.dataDevice != fastllm::DataDevice::CUDA ||
        input.dataType != fastllm::DataType::FLOAT16 ||
        input.cudaData == nullptr || input.multiDeviceData ||
        input.dims.empty() || input.dims.back() <= 0) {
        return false;
    }
    const int m = input.dims.back();
    if ((m & 255) != 0) return false;
    const uint64_t inputCount = input.Count(0);
    const int n = (int) (inputCount / (uint64_t) m);
    if (n <= 16) return false;
    const int device = input.dataDeviceIds.empty()
        ? FastllmCudaGetDevice() : input.dataDeviceIds[0];

    int groups = 0, maxK = 0;
    std::vector<int> ks(count);
    std::vector<fastllm::Data *> mutableWeights(count);
    for (int i = 0; i < count; i++) {
        const fastllm::Data *cw = weights[i];
        fastllm::Data *out = outputs[i];
        if (cw == nullptr || out == nullptr ||
            cw->dataDevice != fastllm::DataDevice::CUDA ||
            cw->dataType != fastllm::DataType::INT4_GROUP ||
            cw->cudaData == nullptr || cw->multiDeviceData ||
            (!cw->dataDeviceIds.empty() && cw->dataDeviceIds[0] != device) ||
            cw->dims.size() != 2 || cw->dims[0] <= 0 || cw->dims[1] != m ||
            cw->groupCnt != 256 || cw->group <= 0 || m != cw->group * 256 ||
            (int) cw->scales.size() < (size_t) cw->dims[0] * cw->group ||
            (int) cw->mins.size() < (size_t) cw->dims[0] * cw->group ||
            cw->zeros.size() == (size_t) cw->dims[0] * cw->group ||
            out->cudaData == input.cudaData || out->cudaData == cw->cudaData) {
            return false;
        }
        for (int j = 0; j < i; j++) {
            if (out->cudaData != nullptr && out->cudaData == outputs[j]->cudaData) {
                return false;
            }
        }
        if (groups == 0) groups = cw->group;
        else if (groups != cw->group) return false;
        ks[i] = cw->dims[0];
        if (ks[i] > maxK) maxK = ks[i];
        mutableWeights[i] = const_cast<fastllm::Data *>(cw);
    }

    auto align16 = [](size_t v) -> size_t { return (v + 15ULL) & ~15ULL; };
    const size_t qBytes = (size_t) n * m;
    const size_t scaleXBytes = (size_t) n * sizeof(float);
    const size_t sumsBytes = (size_t) n * groups * sizeof(int32_t);
    const size_t qSection = align16(qBytes) + align16(scaleXBytes) + align16(sumsBytes);
    const size_t weightBytes = (size_t) maxK * m;
    const size_t weightScaleBytes = (size_t) maxK * sizeof(float);
    const size_t wSection = align16(weightBytes) + align16(weightScaleBytes);
    int tile = std::min(n, 1024);
    size_t total = qSection + wSection + (size_t) tile * maxK * sizeof(int32_t) + 64;
    size_t borrowedBytes = 0;
    bool ownScratch = false;
    void *scratch = FastllmBorrowCudaTempBuffer(total, &borrowedBytes, &ownScratch);
    if (scratch == nullptr || borrowedBytes < qSection + wSection + 64) {
        FastllmReleaseCudaTempBuffer(scratch, ownScratch);
        return false;
    }
    if (borrowedBytes < total) {
        size_t remaining = borrowedBytes - qSection - wSection - 64;
        int maxTile = (int) std::min<size_t>(
            (size_t) tile, remaining / ((size_t) maxK * sizeof(int32_t)));
        tile = maxTile;
        if (tile < 1) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
    }

    fastllm::Data emptyBias;
    for (int i = 0; i < count; i++) {
        fastllm::Data &w = *mutableWeights[i];
        FastllmCudaInt4GroupEnsureHalfBiasOnDevice(w, emptyBias, ks[i]);
        if (w.cudaData == nullptr ||
            w.extraCudaHalfData.size() <= (size_t) INT4GROUP_HALF_MINS_IDX ||
            w.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX] == nullptr ||
            w.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX] == nullptr) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
        std::vector<int> dims = input.dims;
        dims.back() = ks[i];
        if (!FastllmCudaInt4G256W8A8PrepareMultiOutput(
                *outputs[i], input.dataType, dims, device)) {
            FastllmReleaseCudaTempBuffer(scratch, ownScratch);
            return false;
        }
    }

    uint8_t *base = (uint8_t *) scratch;
    int8_t *qA = (int8_t *) base;
    float *scalesX = (float *) (base + align16(qBytes));
    int32_t *sumsG = (int32_t *) (base + align16(qBytes) + align16(scaleXBytes));
    int8_t *weightInt8 = (int8_t *) (base + qSection);
    float *weightScales = (float *) (base + qSection + align16(weightBytes));
    int32_t *cInt32 = (int32_t *) (base + qSection + wSection);

    FastllmCudaInt4G256QuantizeActKernel<<<n, 256>>>(
        (const half *) input.cudaData, qA, scalesX, sumsG, n, m, groups);

    cublasHandle_t handle = getFastllmCublasHandle();
    int32_t alpha = 1, beta = 0;
    for (int i = 0; i < count; i++) {
        fastllm::Data &w = *mutableWeights[i];
        const int k = ks[i];
        const half *cudaScales =
            (const half *) w.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
        const half *cudaMins =
            (const half *) w.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
        FastllmCudaInt4G256RepackWeightInt8Kernel<<<k, 256>>>(
            (const uint8_t *) w.cudaData, cudaScales, cudaMins,
            weightInt8, weightScales, k, m, groups);
        half *cudaOutput = (half *) outputs[i]->cudaData;
        for (int offset = 0; offset < n; offset += tile) {
            const int rows = std::min(tile, n - offset);
            cublasStatus_t status = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                k, rows, m,
                &alpha,
                weightInt8, CUDA_R_8I, m,
                qA + (size_t) offset * m, CUDA_R_8I, m,
                &beta,
                cInt32, CUDA_R_32I, k,
                CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (status != CUBLAS_STATUS_SUCCESS) {
                FastllmReleaseCudaTempBuffer(scratch, ownScratch);
                printf("Error: cublas int8 multi-linear error. status = %d\n", (int) status);
                return false;
            }
            dim3 grid((k + 255) / 256, rows);
            FastllmCudaInt4G256W8A8ScaleKernel<<<grid, 256>>>(
                cInt32, cudaOutput + (size_t) offset * k,
                scalesX + offset, weightScales, nullptr, k);
        }
    }
    bool ok = cudaGetLastError() == cudaSuccess;
    FastllmReleaseCudaTempBuffer(scratch, ownScratch);
    return ok;
}

bool FastllmCudaHalfMatMulFloatInt4Group(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    int group = weight.group, groupCnt = weight.groupCnt;
    const bool useZeroPoint = weight.zeros.size() == (size_t)k * group;
    // DFlash2 draft linears are QAT W4A16: they must keep FP16 activations
    // instead of using the target model's dynamic INT8 activation path.
    const bool forceW4A16 = weight.name.rfind("dflash.", 0) == 0;
    // Individual routed-expert tensors are consumed by the batch-1 fused MoE
    // kernel during decode. Keep their source AWQ layout intact during prefill;
    // converting even one selected expert to Marlin would invalidate the
    // device-side expert pointer table needed by the fused path.
    bool routedMoeWeight = weight.name.find(".mlp.experts.") != std::string::npos ||
                           weight.name.find(".block_sparse_moe.experts.") != std::string::npos;
    const bool hasMarlin = FastllmCudaInt4GroupHasMarlinOnDevice(weight);
    bool useMarlin = !routedMoeWeight &&
                     (hasMarlin ||
                      (weight.zeros.size() == (size_t)k * group &&
                       FastllmCudaInt4GroupMarlinEnabled(n, m, k, groupCnt) &&
                       FastllmCudaInt4GroupEnsureMarlinOnDevice(weight, m, k)));
    const bool hasSm70Awq = FastllmCudaInt4GroupHasSm70AwqOnDevice(weight);
    bool useSm70Awq = !useMarlin &&
                      (hasSm70Awq ||
                       (weight.zeros.size() == (size_t)k * group &&
                        FastllmCudaInt4GroupSm70AwqEnabled(n, m, k, groupCnt) &&
                        FastllmCudaInt4GroupEnsureSm70AwqOnDevice(weight, m, k)));
    if (!useMarlin && !useSm70Awq) {
        if (weight.cudaData == nullptr) {
            FastllmCudaInt4GroupFallbackUnavailable();
        }
        FastllmCudaInt4GroupEnsureHalfBiasOnDevice(weight, bias, k);
    }

    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    if (useSm70Awq) {
        bool ok = fastllm::awq_sm70::Gemm(g_sm70AwqHandles[&weight], cudaInput, cudaOutput, n, 0);
        if (!ok) {
            printf("Error: INT4_GROUP SM70 AWQ GEMM failed.\n");
            throw("int4group sm70 awq gemm error");
        }
        if (bias.dims.size() > 0) {
            half *cudaBiasData = FastllmCudaInt4GroupEnsureHalfBiasDataOnDevice(weight, bias, k);
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }
    } else if (useMarlin) {
        uint32_t *marlinQWeight = (uint32_t*)weight.extraCudaData[INT4GROUP_MARLIN_WEIGHT_IDX];
        uint32_t *marlinZeros = (uint32_t*)weight.extraCudaData[INT4GROUP_MARLIN_ZEROS_IDX];
        int *marlinWorkspace = (int*)weight.extraCudaData[INT4GROUP_MARLIN_WORKSPACE_IDX];
        half *marlinScales = (half*)weight.extraCudaHalfData[INT4GROUP_MARLIN_SCALES_HALF_IDX];

        bool marlinOk = FastllmCudaMarlinHalfInt4Gemm(cudaInput, marlinQWeight, marlinScales, marlinZeros,
                                                      cudaOutput, n, k, m, groupCnt, marlinWorkspace);
        if (!marlinOk) {
            printf("Error: INT4_GROUP Marlin GEMM failed after original CUDA weight was released.\n");
            throw("int4group marlin gemm error");
            exit(0);
        }
        if (bias.dims.size() > 0) {
            half *cudaBiasData = FastllmCudaInt4GroupEnsureHalfBiasDataOnDevice(weight, bias, k);
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }
    } else if (!forceW4A16 && !routedMoeWeight && !useZeroPoint &&
               groupCnt == 256 && (m & 255) == 0 && n <= 16 &&
               FastllmCudaInt4GroupG256W4A8Gemm(cudaInput, weight, bias, cudaOutput, n, m, k)) {
        // W4A8 path completed.
    } else if (!forceW4A16 && !routedMoeWeight && !useZeroPoint &&
               groupCnt == 256 && (m & 255) == 0 && n > 16 &&
               FastllmCudaInt4GroupG256W8A8PrefillGemm(
                   cudaInput, weight,
                   (const half *)weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX],
                   cudaOutput, n, m, k)) {
        // Prefill W8A8 (INT8 tensor core) path completed.
    } else if (n > 16) {
        half *cudaScales = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
        half *cudaMins = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
        auto fastllmCublasHandle = getFastllmCublasHandle();

        // 借用 FlashInfer 的 d_float_workspace 作为 INT4 -> FP16 的反量化临时缓冲；
        // 两次 attention 之间该 workspace 内容是无效的（attention 入口会重新 plan 覆盖）。
        // 如果一次 dequant 不下整张 weight (k*m*2B)，按 K 维分块多次执行。
        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

#ifdef CUDA_NO_TENSOR_CORE
        float *cudaFp32Output = (float *) FastllmCudaMalloc((size_t)n * k * sizeof(float));
        float h_alpha = 1.0, h_beta = 0.0;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
#else
        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
#endif
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);

            FastllmCudaInt4Group2HalfKernel <<< kc, 256 >>>(
                (uint8_t*)weight.cudaData + (size_t)kOff * m / 2,
                cudaScales + (size_t)kOff * group,
                cudaMins + (size_t)kOff * group,
                cudaFp16Weight, kc, m, group, groupCnt, useZeroPoint);

#ifdef CUDA_NO_TENSOR_CORE
            // 子矩阵写入 cudaFp32Output 的 [kOff:kOff+kc, :] 行段，ldc 仍为 k
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaFp32Output + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaOutput + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error. status = %d\n", status);
                throw("cublas error");
                exit(0);
            }
        }

#ifdef CUDA_NO_TENSOR_CORE
        int len = n * k;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp32Output, cudaOutput, len);
        FastllmCudaFree(cudaFp32Output);
#endif
        if (bias.dims.size() > 0) {
            half *cudaBiasData = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX];
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }

        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        half *cudaScales = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_SCALES_IDX];
        half *cudaMins = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_MINS_IDX];
        half *cudaBiasData = (half*)weight.extraCudaHalfData[INT4GROUP_HALF_BIAS_IDX];
        LaunchFastllmGemmFp16Int4Group(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData,
                                       cudaScales, cudaMins, n, m, k, group, groupCnt, useZeroPoint);
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ==================== FLOAT16 x INT4_GROUP128 ====================
// INT4_GROUP128 数据布局: 每行按128个元素分组
// 每个group: [64B int4 data] [4B float min] [4B float scale]，共72字节
// int4数据经过CPU端重排:
//   AVX512VNNI: 每32字节(64元素), packed[k]低4位=元素k, 高4位=元素k+32, halfBlock=32
//   AVX2:       每16字节(32元素), packed[k]低4位=元素k, 高4位=元素k+16, halfBlock=16

static int GetInt4Group128HalfBlock() {
    static int halfBlock = -1;
    if (halfBlock < 0) {
#if !defined(__aarch64__) && (defined(__GNUC__) || defined(__clang__))
        unsigned int eax, ebx, ecx, edx;
        __get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx);
        bool hasAVX512VNNI = (ecx & (1 << 11)) != 0;
        if (hasAVX512VNNI) {
            halfBlock = 32;
        } else {
            __get_cpuid(1, &eax, &ebx, &ecx, &edx);
            bool hasAVX2 = false;
            if (ecx & (1 << 27)) {
                unsigned int eax7, ebx7, ecx7, edx7;
                __get_cpuid_count(7, 0, &eax7, &ebx7, &ecx7, &edx7);
                hasAVX2 = (ebx7 & (1 << 5)) != 0;
            }
            halfBlock = hasAVX2 ? 16 : 0;
        }
#elif defined(_MSC_VER)
        int regs[4];
        __cpuidex(regs, 7, 0);
        bool hasAVX512VNNI = (regs[2] & (1 << 11)) != 0;
        if (hasAVX512VNNI) {
            halfBlock = 32;
        } else {
            __cpuid(regs, 1);
            bool hasAVX2 = false;
            if (regs[2] & (1 << 27)) {
                __cpuidex(regs, 7, 0);
                hasAVX2 = (regs[1] & (1 << 5)) != 0;
            }
            halfBlock = hasAVX2 ? 16 : 0;
        }
#else
        halfBlock = 0;
#endif
    }
    return halfBlock;
}

// halfBlock: 重排的半块大小 (32=AVX512VNNI, 16=AVX2, 0=无重排)
__global__ void FastllmCudaInt4Group1282HalfKernel(uint8_t *a, half *b, int k, int m, int halfBlock) {
    const int groupCnt = 128;
    const int groupStride = groupCnt / 2 + sizeof(float) * 2;
    int groups = m / groupCnt;

    unsigned int tid = threadIdx.x;
    unsigned int row = blockIdx.x;

    for (int g = 0; g < groups; g++) {
        uint8_t *groupData = a + row * groups * groupStride + g * groupStride;
        float minVal = *(float *)(groupData + groupCnt / 2);
        float scaleVal = *(float *)(groupData + groupCnt / 2 + sizeof(float));

        for (int i = tid; i < groupCnt / 2; i += blockDim.x) {
            uint8_t packed = groupData[i];
            if (halfBlock > 0) {
                int blockId = i / halfBlock;
                int offset = i % halfBlock;
                int outBase = row * m + g * groupCnt + blockId * halfBlock * 2;
                b[outBase + offset] = __float2half(scaleVal * (packed & 0xF) + minVal);
                b[outBase + offset + halfBlock] = __float2half(scaleVal * (packed >> 4) + minVal);
            } else {
                int outIdx = row * m + g * groupCnt + i * 2;
                b[outIdx] = __float2half(scaleVal * (packed >> 4) + minVal);
                b[outIdx + 1] = __float2half(scaleVal * (packed & 0xF) + minVal);
            }
        }
    }
}

// halfBlock: 重排的半块大小 (32=AVX512VNNI, 16=AVX2)
// 重排后: 每halfBlock字节中, packed[k]低4位=元素k, 高4位=元素k+halfBlock
template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4Group128KernelMultiRow(half *A, uint8_t *B, half *C,
                                             half *bias, int m, int k, int halfBlock) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    const int groupCnt = 128;
    const int groupStride = groupCnt / 2 + sizeof(float) * 2;
    int groups = m / groupCnt;
    int numBlocks = groupCnt / 2 / halfBlock;

    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    for (int g = 0; g < groups; g++) {
        uint8_t *groupData = B + st * groups * groupStride + g * groupStride;
        float minVal = *(float *)(groupData + groupCnt / 2);
        float scaleVal = *(float *)(groupData + groupCnt / 2 + sizeof(float));

        for (int blk = 0; blk < numBlocks; blk++) {
            for (int i = tid; i < halfBlock / 4; i += THREAD_PER_BLOCK) {
                int byteOff = blk * halfBlock + i * 4;
                union_char4 bBuffer;
                bBuffer.in = *reinterpret_cast<const uint32_t *>(groupData + byteOff);

                int elemBase = g * groupCnt + blk * halfBlock * 2;
                int loBase = elemBase + i * 4;
                int hiBase = elemBase + i * 4 + halfBlock;

                for (int x = 0; x < PART; x++) {
                    float aLo0 = (float)A[x * m + loBase + 0];
                    float aLo1 = (float)A[x * m + loBase + 1];
                    float aLo2 = (float)A[x * m + loBase + 2];
                    float aLo3 = (float)A[x * m + loBase + 3];
                    float aHi0 = (float)A[x * m + hiBase + 0];
                    float aHi1 = (float)A[x * m + hiBase + 1];
                    float aHi2 = (float)A[x * m + hiBase + 2];
                    float aHi3 = (float)A[x * m + hiBase + 3];

                    sdata[x][tid] += aLo0 * (minVal + scaleVal * (bBuffer.out[0] & 15))
                                   + aHi0 * (minVal + scaleVal * (bBuffer.out[0] >> 4));
                    sdata[x][tid] += aLo1 * (minVal + scaleVal * (bBuffer.out[1] & 15))
                                   + aHi1 * (minVal + scaleVal * (bBuffer.out[1] >> 4));
                    sdata[x][tid] += aLo2 * (minVal + scaleVal * (bBuffer.out[2] & 15))
                                   + aHi2 * (minVal + scaleVal * (bBuffer.out[2] >> 4));
                    sdata[x][tid] += aLo3 * (minVal + scaleVal * (bBuffer.out[3] & 15))
                                   + aHi3 * (minVal + scaleVal * (bBuffer.out[3] >> 4));
                }
            }
        }
    }

    __syncthreads();
    for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] + (float)(__ldg(bias + st)));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0]);
        }
    }
    __syncthreads();
}

// 无重排版本的GEMV kernel
template <int THREAD_PER_BLOCK, int PART>
__global__ void FastllmGemvHalfInt4Group128KernelMultiRowNoRepack(half *A, uint8_t *B, half *C,
                                             half *bias, int m, int k) {
    __shared__ float sdata[PART][THREAD_PER_BLOCK];
    unsigned int tid = threadIdx.x;

    const int groupCnt = 128;
    const int groupStride = groupCnt / 2 + sizeof(float) * 2;
    int groups = m / groupCnt;

    int st = blockIdx.x;
#pragma unroll
    for (int x = 0; x < PART; x++) sdata[x][tid] = 0;

    for (int g = 0; g < groups; g++) {
        uint8_t *groupData = B + st * groups * groupStride + g * groupStride;
        float minVal = *(float *)(groupData + groupCnt / 2);
        float scaleVal = *(float *)(groupData + groupCnt / 2 + sizeof(float));

        for (int i = tid; i < groupCnt / 8; i += THREAD_PER_BLOCK) {
            union_char4 bBuffer;
            bBuffer.in = *reinterpret_cast<const uint32_t *>(groupData + i * 4);

            int baseIdx = g * groupCnt + i * 8;
            for (int x = 0; x < PART; x++) {
                union_half8 aBuffer;
                aBuffer.in = *reinterpret_cast<const uint4 *>(A + x * m + baseIdx);
                sdata[x][tid] += ((float)aBuffer.out[0] * (minVal + scaleVal * (bBuffer.out[0] >> 4))
                             + (float)aBuffer.out[1] * (minVal + scaleVal * (bBuffer.out[0] & 15)));
                sdata[x][tid] += ((float)aBuffer.out[2] * (minVal + scaleVal * (bBuffer.out[1] >> 4))
                             + (float)aBuffer.out[3] * (minVal + scaleVal * (bBuffer.out[1] & 15)));
                sdata[x][tid] += ((float)aBuffer.out[4] * (minVal + scaleVal * (bBuffer.out[2] >> 4))
                             + (float)aBuffer.out[5] * (minVal + scaleVal * (bBuffer.out[2] & 15)));
                sdata[x][tid] += ((float)aBuffer.out[6] * (minVal + scaleVal * (bBuffer.out[3] >> 4))
                             + (float)aBuffer.out[7] * (minVal + scaleVal * (bBuffer.out[3] & 15)));
            }
        }
    }

    __syncthreads();
    for (unsigned int s = 1; s < THREAD_PER_BLOCK; s *= 2) {
#pragma unroll
        for (int x = 0; x < PART; x++) {
            if ((tid & (2 * s - 1)) == 0) {
                sdata[x][tid] += sdata[x][tid + s];
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        if (bias != nullptr) {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0] + (float)(__ldg(bias + st)));
        } else {
#pragma unroll
            for (int x = 0; x < PART; x++) C[st + k * x] = (half)(sdata[x][0]);
        }
    }
    __syncthreads();
}

#define LAUNCH_GEMV_INT4G128(TPB, N, ...) \
    FastllmGemvHalfInt4Group128KernelMultiRow<TPB, N> <<< k, TPB >>>(__VA_ARGS__)

#define LAUNCH_GEMV_INT4G128_NOREPACK(TPB, N, ...) \
    FastllmGemvHalfInt4Group128KernelMultiRowNoRepack<TPB, N> <<< k, TPB >>>(__VA_ARGS__)

void LaunchFastllmGemmFp16Int4Group128(half *input, uint8_t *weight, half *output, half *bias, int n, int m, int k, int halfBlock) {
    if (halfBlock > 0) {
        if (n == 1) { LAUNCH_GEMV_INT4G128(128, 1, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 2) { LAUNCH_GEMV_INT4G128(128, 2, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 3) { LAUNCH_GEMV_INT4G128(128, 3, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 4) { LAUNCH_GEMV_INT4G128(128, 4, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 5) { LAUNCH_GEMV_INT4G128(128, 5, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 6) { LAUNCH_GEMV_INT4G128(128, 6, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 7) { LAUNCH_GEMV_INT4G128(128, 7, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 8) { LAUNCH_GEMV_INT4G128(128, 8, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 9) { LAUNCH_GEMV_INT4G128(128, 9, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 10) { LAUNCH_GEMV_INT4G128(128, 10, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 11) { LAUNCH_GEMV_INT4G128(128, 11, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 12) { LAUNCH_GEMV_INT4G128(128, 12, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 13) { LAUNCH_GEMV_INT4G128(128, 13, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 14) { LAUNCH_GEMV_INT4G128(128, 14, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 15) { LAUNCH_GEMV_INT4G128(128, 15, input, weight, output, bias, m, k, halfBlock); }
        else if (n == 16) { LAUNCH_GEMV_INT4G128(128, 16, input, weight, output, bias, m, k, halfBlock); }
        else {
            for (int i = 0; i < n; i++) {
                LAUNCH_GEMV_INT4G128(128, 1, input + i * m, weight, output + i * k, bias, m, k, halfBlock);
            }
        }
    } else {
        if (n == 1) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 1, input, weight, output, bias, m, k); }
        else if (n == 2) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 2, input, weight, output, bias, m, k); }
        else if (n == 3) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 3, input, weight, output, bias, m, k); }
        else if (n == 4) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 4, input, weight, output, bias, m, k); }
        else if (n == 5) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 5, input, weight, output, bias, m, k); }
        else if (n == 6) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 6, input, weight, output, bias, m, k); }
        else if (n == 7) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 7, input, weight, output, bias, m, k); }
        else if (n == 8) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 8, input, weight, output, bias, m, k); }
        else if (n == 9) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 9, input, weight, output, bias, m, k); }
        else if (n == 10) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 10, input, weight, output, bias, m, k); }
        else if (n == 11) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 11, input, weight, output, bias, m, k); }
        else if (n == 12) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 12, input, weight, output, bias, m, k); }
        else if (n == 13) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 13, input, weight, output, bias, m, k); }
        else if (n == 14) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 14, input, weight, output, bias, m, k); }
        else if (n == 15) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 15, input, weight, output, bias, m, k); }
        else if (n == 16) { LAUNCH_GEMV_INT4G128_NOREPACK(64, 16, input, weight, output, bias, m, k); }
        else {
            for (int i = 0; i < n; i++) {
                LAUNCH_GEMV_INT4G128_NOREPACK(64, 1, input + i * m, weight, output + i * k, bias, m, k);
            }
        }
    }
}

static void FastllmCudaInt4Group128EnsureHalfBiasOnDevice(fastllm::Data &weight, const fastllm::Data &bias, int k) {
    if (weight.extraCudaHalfData.size() == 0) {
        half *cudaBiasData;
        cudaError_t state = cudaMalloc(&cudaBiasData, k * sizeof(half));
        if (bias.dims.size() > 0) {
            float *tempBiasData;
            state = cudaMalloc(&tempBiasData, k * sizeof(float));
            state = cudaMemcpy(tempBiasData, (uint8_t*)bias.cudaData, k * sizeof(float), cudaMemcpyDeviceToDevice);
            int threadPerBlock = std::min(256, k);
            FastllmCudaFloat2HalfKernel <<< (k - 1) / threadPerBlock + 1, threadPerBlock>>>(tempBiasData, cudaBiasData, k);
            state = cudaFree(tempBiasData);
        } else {
            state = cudaMemset(cudaBiasData, 0, k * sizeof(half));
        }
        checkCudaErrors("Error: CUDA error when moving bias to device!", state);
        weight.extraCudaHalfData.push_back((void*)cudaBiasData);
    }
}

bool FastllmCudaHalfMatMulFloatInt4Group128(const fastllm::Data &input, fastllm::Data &weight, const fastllm::Data &bias, fastllm::Data &output, int n, int m, int k) {
    FastllmCudaInt4Group128EnsureHalfBiasOnDevice(weight, bias, k);

    half *cudaBiasData = bias.dims.size() == 0 ? nullptr : (half*)weight.extraCudaHalfData[0];
    half *cudaInput = (half*)FastllmCudaPrepareInput(input);
    half *cudaOutput = (half*)FastllmCudaPrepareOutput(output);

    int halfBlock = GetInt4Group128HalfBlock();

    if (n > 16) {
        auto fastllmCublasHandle = getFastllmCublasHandle();

        size_t wsBytes = 0;
        bool ownScratch = false;
        half *cudaFp16Weight = (half *) FastllmBorrowDequantScratch((size_t)k * m * sizeof(half), &wsBytes, &ownScratch);
        size_t bytesPerRow = (size_t)m * sizeof(half);
        int maxRowsPerChunk = (int)std::min<size_t>((size_t)k, std::max<size_t>(1, wsBytes / bytesPerRow));

        // INT4_GROUP128 的物理 layout：每行字节数 = (m/128) * 72
        const int kGroupCnt = 128;
        const int kGroupStride = kGroupCnt / 2 + (int)sizeof(float) * 2;
        const int kRowBytes = (m / kGroupCnt) * kGroupStride;

#ifdef CUDA_NO_TENSOR_CORE
        float *cudaFp32Output = (float *) FastllmCudaMalloc((size_t)n * k * sizeof(float));
        float h_alpha = 1.0, h_beta = 0.0;
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_32F, ComputeType = CUDA_R_32F;
#else
        __half h_alpha = __float2half_rn(1.0), h_beta = __float2half_rn(0.0);
        cudaDataType_t AType = CUDA_R_16F, BType = CUDA_R_16F, CType = CUDA_R_16F, ComputeType = CUDA_R_16F;
#endif
        cublasStatus_t status = CUBLAS_STATUS_SUCCESS;

        for (int kOff = 0; kOff < k; kOff += maxRowsPerChunk) {
            int kc = std::min(maxRowsPerChunk, k - kOff);

            FastllmCudaInt4Group1282HalfKernel <<< kc, 256 >>>(
                (uint8_t*)weight.cudaData + (size_t)kOff * kRowBytes,
                cudaFp16Weight, kc, m, halfBlock);

#ifdef CUDA_NO_TENSOR_CORE
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaFp32Output + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
            status = cublasGemmEx(fastllmCublasHandle,
                                    CUBLAS_OP_T, CUBLAS_OP_N,
                                    kc, n, m,
                                    &h_alpha, cudaFp16Weight, AType,
                                    m, cudaInput, BType,
                                    m, &h_beta,
                                    cudaOutput + kOff, CType,
                                    k, ComputeType, static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
            if (status != CUBLAS_STATUS_SUCCESS) {
                printf("Error: cublas error. status = %d\n", status);
                throw("cublas error");
                exit(0);
            }
        }

#ifdef CUDA_NO_TENSOR_CORE
        int len = n * k;
        int threadPerBlock = std::min(256, len);
        FastllmCudaFloat2HalfKernel <<< (len - 1) / threadPerBlock + 1, threadPerBlock >>>(cudaFp32Output, cudaOutput, len);
        FastllmCudaFree(cudaFp32Output);
#endif
        if (bias.dims.size() > 0) {
            FastllmCudaBiasKernel <<< n, 256 >>> (cudaOutput, cudaBiasData, k);
        }

        FastllmReleaseDequantScratch(cudaFp16Weight, ownScratch);
    } else {
        LaunchFastllmGemmFp16Int4Group128(cudaInput, (uint8_t*)weight.cudaData, cudaOutput, cudaBiasData, n, m, k, halfBlock);
    }

    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

// ==================== symmetric INT4_GROUP32 with inline BF16 scales ====================
// Physical block: [up to four 16-byte packed groups] [their BF16 scales].
// Full blocks are 72 bytes, so every 8-byte CUDA weight load stays aligned.
// The final partial block has no padding.
// q0 is stored in the high nibble and the implicit zero point is 8.

template <typename T>
__device__ __forceinline__ float FastllmInt4Group32ToFloat(T value);

template <>
__device__ __forceinline__ float FastllmInt4Group32ToFloat<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ float FastllmInt4Group32ToFloat<half>(half value) {
    return __half2float(value);
}

template <>
__device__ __forceinline__ float FastllmInt4Group32ToFloat<__nv_bfloat16>(
        __nv_bfloat16 value) {
    return __bfloat162float(value);
}

template <typename T>
__device__ __forceinline__ T FastllmInt4Group32FromFloat(float value);

template <>
__device__ __forceinline__ float FastllmInt4Group32FromFloat<float>(float value) {
    return value;
}

template <>
__device__ __forceinline__ half FastllmInt4Group32FromFloat<half>(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 FastllmInt4Group32FromFloat<__nv_bfloat16>(
        float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
union __align__(16) FastllmInt4Group32Vector8 {
    uint4 packed[sizeof(T) * 8 / sizeof(uint4)];
    T values[8];
};

template <typename T, bool ALIGNED_ROWS>
__global__ void FastllmCudaInt4Group32CompactDequantVectorKernel(
        const uint8_t *weight, T *output, int rows, int columns) {
    const int row = blockIdx.x;
    const int groups = columns / 32;
    const size_t rowBytes = (size_t)groups * 18;
    const uint8_t *weightRow = weight + (size_t)row * rowBytes;
    T *outputRow = output + (size_t)row * columns;
    for (int column = threadIdx.x * 8; column < columns;
         column += blockDim.x * 8) {
        const int group = column / 32;
        const int block = group / 4;
        const int groupInBlock = group & 3;
        const int blockGroups = ALIGNED_ROWS ? 4 :
            min(4, groups - block * 4);
        const uint8_t *blockData = weightRow + (size_t)block * 72;
        const uint8_t *packedData = blockData +
            (size_t)groupInBlock * 16 + (column & 31) / 2;
        union_char4 packed;
        if constexpr (ALIGNED_ROWS) {
            packed.in = __ldg((const uint32_t*)packedData);
        } else {
            const uint16_t lo = __ldg((const uint16_t*)packedData);
            const uint16_t hi = __ldg((const uint16_t*)(packedData + 2));
            packed.in = (uint32_t)lo | ((uint32_t)hi << 16);
        }
        const __nv_bfloat16 *scaleData = (const __nv_bfloat16*)(
            blockData + (size_t)blockGroups * 16 + groupInBlock * 2);
        const float scale = __bfloat162float(__ldg(scaleData));
        FastllmInt4Group32Vector8<T> result;
#pragma unroll
        for (int i = 0; i < 4; i++) {
            result.values[i * 2] = FastllmInt4Group32FromFloat<T>(
                (float)((int)(packed.out[i] >> 4) - 8) * scale);
            result.values[i * 2 + 1] = FastllmInt4Group32FromFloat<T>(
                (float)((int)(packed.out[i] & 0x0f) - 8) * scale);
        }
#pragma unroll
        for (int i = 0; i < (int)(sizeof(T) * 8 / sizeof(uint4)); i++) {
            reinterpret_cast<uint4*>(outputRow + column)[i] = result.packed[i];
        }
    }
}

template <typename T>
static void LaunchFastllmCudaInt4Group32CompactDequantVector(
        const uint8_t *weight, T *output, int rows, int columns) {
    if (columns % 128 == 0) {
        FastllmCudaInt4Group32CompactDequantVectorKernel<T, true>
            <<<rows, 64, 0, cudaStreamPerThread>>>(
                weight, output, rows, columns);
    } else {
        FastllmCudaInt4Group32CompactDequantVectorKernel<T, false>
            <<<rows, 64, 0, cudaStreamPerThread>>>(
                weight, output, rows, columns);
    }
}

template <typename T>
__device__ __forceinline__ float FastllmInt4Group32Dot16(
        const T *input, const float *weights) {
    float sum = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        sum += FastllmInt4Group32ToFloat(input[i]) * weights[i];
    }
    return sum;
}

template <>
__device__ __forceinline__ float FastllmInt4Group32Dot16<float>(
        const float *input, const float *weights) {
    const float4 a0 = *reinterpret_cast<const float4*>(input);
    const float4 a1 = *reinterpret_cast<const float4*>(input + 4);
    const float4 a2 = *reinterpret_cast<const float4*>(input + 8);
    const float4 a3 = *reinterpret_cast<const float4*>(input + 12);
    return
        a0.x * weights[0]  + a0.y * weights[1]  +
        a0.z * weights[2]  + a0.w * weights[3]  +
        a1.x * weights[4]  + a1.y * weights[5]  +
        a1.z * weights[6]  + a1.w * weights[7]  +
        a2.x * weights[8]  + a2.y * weights[9]  +
        a2.z * weights[10] + a2.w * weights[11] +
        a3.x * weights[12] + a3.y * weights[13] +
        a3.z * weights[14] + a3.w * weights[15];
}

template <typename T, int WARPS_PER_BLOCK, int PART, bool ALIGNED_BLOCKS>
__global__ void FastllmGemvInt4Group32CompactKernel(
        const T * __restrict__ input, const uint8_t * __restrict__ weight,
        T * __restrict__ output, const float * __restrict__ bias,
        int m, int k) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int out = blockIdx.x * WARPS_PER_BLOCK + warp;
    if (out >= k) {
        return;
    }
    const int groups = m / 32;
    const size_t rowBytes = (size_t)groups * 18;
    const uint8_t *weightRow = weight + (size_t)out * rowBytes;
    float acc[PART];
#pragma unroll
    for (int part = 0; part < PART; part++) {
        acc[part] = 0.0f;
    }

    const int units = m / 16;
    for (int unit = lane; unit < units; unit += 32) {
        const int start = unit * 16;
        const int group = unit / 2;
        const int block = group / 4;
        const int groupInBlock = group & 3;
        const int blockGroups = ALIGNED_BLOCKS ? 4 :
            min(4, groups - block * 4);
        const uint8_t *blockData = weightRow + (size_t)block * 72;
        const uint8_t *weightBlock = blockData + (size_t)groupInBlock * 16;
        const __nv_bfloat16 *scaleData = (const __nv_bfloat16*)(
            blockData + (size_t)blockGroups * 16 + groupInBlock * 2);
        const float scale = __bfloat162float(__ldg(scaleData));
        union_char8 packed;
        const uint8_t *packedData = weightBlock + (size_t)(unit & 1) * 8;
        if constexpr (ALIGNED_BLOCKS) {
            packed.in = __ldg(reinterpret_cast<const uint2*>(packedData));
        } else {
            // A partial final block makes following rows only 2-byte aligned.
            const uint16_t packed0 = __ldg((const uint16_t*)(packedData));
            const uint16_t packed1 = __ldg((const uint16_t*)(packedData + 2));
            const uint16_t packed2 = __ldg((const uint16_t*)(packedData + 4));
            const uint16_t packed3 = __ldg((const uint16_t*)(packedData + 6));
            packed.in.x = (uint32_t)packed0 | ((uint32_t)packed1 << 16);
            packed.in.y = (uint32_t)packed2 | ((uint32_t)packed3 << 16);
        }
        float unpacked[16];
#pragma unroll
        for (int i = 0; i < 8; i++) {
            const uint8_t q = packed.out[i];
            unpacked[i * 2] = (float)((int)(q >> 4) - 8);
            unpacked[i * 2 + 1] = (float)((int)(q & 0x0f) - 8);
        }
#pragma unroll
        for (int part = 0; part < PART; part++) {
            const T *inputPart = input + (size_t)part * m + start;
            acc[part] += FastllmInt4Group32Dot16(inputPart, unpacked) * scale;
        }
    }

#pragma unroll
    for (int part = 0; part < PART; part++) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc[part] += __shfl_down_sync(0xffffffff, acc[part], offset);
        }
    }
    if (lane == 0) {
        const float biasValue = bias == nullptr ? 0.0f : __ldg(bias + out);
#pragma unroll
        for (int part = 0; part < PART; part++) {
            output[(size_t)part * k + out] =
                FastllmInt4Group32FromFloat<T>(acc[part] + biasValue);
        }
    }
}

template <typename T>
__global__ void FastllmCudaInt4Group32CompactBiasKernel(
        T *output, const float *bias, int total, int k) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < total) {
        float value = FastllmInt4Group32ToFloat(output[index]) +
                      __ldg(bias + index % k);
        output[index] = FastllmInt4Group32FromFloat<T>(value);
    }
}

template <typename T>
static void LaunchFastllmGemmInt4Group32Compact(
        const T *input, const uint8_t *weight, T *output, const float *bias,
        int n, int m, int k) {
    constexpr int warps = 8;
    const int grid = (k + warps - 1) / warps;
#define FASTLLM_LAUNCH_INT4G32(PART, OFFSET) \
    if (m % 128 == 0) { \
        FastllmGemvInt4Group32CompactKernel<T, warps, PART, true> \
            <<<grid, warps * 32, 0, cudaStreamPerThread>>>( \
                input + (size_t)(OFFSET) * m, weight, \
                output + (size_t)(OFFSET) * k, bias, m, k); \
    } else { \
        FastllmGemvInt4Group32CompactKernel<T, warps, PART, false> \
            <<<grid, warps * 32, 0, cudaStreamPerThread>>>( \
                input + (size_t)(OFFSET) * m, weight, \
                output + (size_t)(OFFSET) * k, bias, m, k); \
    }
    int offset = 0;
    for (; offset + 7 < n; offset += 8) {
        FASTLLM_LAUNCH_INT4G32(8, offset);
    }
    if (offset + 3 < n) {
        FASTLLM_LAUNCH_INT4G32(4, offset);
        offset += 4;
    }
    if (offset + 1 < n) {
        FASTLLM_LAUNCH_INT4G32(2, offset);
        offset += 2;
    }
    if (offset < n) {
        FASTLLM_LAUNCH_INT4G32(1, offset);
    }
#undef FASTLLM_LAUNCH_INT4G32
}

template <typename T>
static bool FastllmCudaMatMulInt4Group32CompactBase(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k, cudaDataType_t cudaType,
        cudaDataType_t computeType) {
    if (m <= 0 || m % 32 != 0 || weight.cudaData == nullptr) {
        return false;
    }
    T *cudaInput = (T*)FastllmCudaPrepareInput(input);
    T *cudaOutput = (T*)FastllmCudaPrepareOutput(output);
    const float *cudaBias = bias.dims.empty() ? nullptr : (const float*)bias.cudaData;

    // Small decode batches are bandwidth-bound and use the compact weights
    // directly. Above nine rows, tensor-core GEMM amortizes one compact
    // dequantization and is faster than launching repeated multi-row GEMVs.
    // Keeping 1-9 rows direct also preserves FLOAT32 regression precision.
    if (n <= 9) {
        LaunchFastllmGemmInt4Group32Compact(
            cudaInput, (const uint8_t*)weight.cudaData, cudaOutput, cudaBias,
            n, m, k);
    } else {
        if constexpr (std::is_same<T, float>::value) {
            half *halfInput = (half*)FastllmCudaMalloc(
                (size_t)n * m * sizeof(half));
#ifndef CUDA_NO_TENSOR_CORE
            half *halfOutput = (half*)FastllmCudaMalloc(
                (size_t)n * k * sizeof(half));
#endif
            const int inputTotal = n * m;
            FastllmCudaFloat2HalfKernel
                <<<(inputTotal + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    cudaInput, halfInput, inputTotal);

            size_t scratchBytes = 0;
            bool ownScratch = false;
            half *dequant = (half*)FastllmBorrowDequantScratch(
                (size_t)k * m * sizeof(half), &scratchBytes, &ownScratch);
            const size_t bytesPerRow = (size_t)m * sizeof(half);
            const int rowsPerChunk = (int)std::min<size_t>(
                (size_t)k, std::max<size_t>(1, scratchBytes / bytesPerRow));
            const size_t compactRowBytes = fastllm::GetDataBytes(
                fastllm::DataType::INT4_GROUP32, 1, m);
            auto handle = getFastllmCublasHandle();
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            for (int row = 0; row < k; row += rowsPerChunk) {
                const int rows = std::min(rowsPerChunk, k - row);
                LaunchFastllmCudaInt4Group32CompactDequantVector(
                    (const uint8_t*)weight.cudaData +
                        (size_t)row * compactRowBytes,
                    dequant, rows, m);
#ifdef CUDA_NO_TENSOR_CORE
                float alpha = 1.0f, beta = 0.0f;
                status = cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                    &alpha, dequant, CUDA_R_16F, m,
                    halfInput, CUDA_R_16F, m,
                    &beta, cudaOutput + row, CUDA_R_32F, k, CUDA_R_32F,
                    static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#else
                half alpha = __float2half(1.0f), beta = __float2half(0.0f);
                status = cublasGemmEx(
                    handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                    &alpha, dequant, CUDA_R_16F, m,
                    halfInput, CUDA_R_16F, m,
                    &beta, halfOutput + row, CUDA_R_16F, k, CUDA_R_16F,
                    static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
#endif
                if (status != CUBLAS_STATUS_SUCCESS) {
                    FastllmReleaseDequantScratch(dequant, ownScratch);
                    FastllmCudaFree(halfInput);
#ifndef CUDA_NO_TENSOR_CORE
                    FastllmCudaFree(halfOutput);
#endif
                    printf("Error: INT4_GROUP32 compact FP16 cuBLAS error. status = %d\n",
                           status);
                    throw("int4_group32 compact fp16 cublas error");
                }
            }
#ifndef CUDA_NO_TENSOR_CORE
            const int outputTotal = n * k;
            FastllmCudaHalf2FloatKernel
                <<<(outputTotal + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                    halfOutput, cudaOutput, outputTotal);
#endif
            if (cudaBias != nullptr) {
                const int outputTotal = n * k;
                FastllmCudaInt4Group32CompactBiasKernel<float>
                    <<<(outputTotal + 255) / 256, 256, 0,
                       cudaStreamPerThread>>>(
                        cudaOutput, cudaBias, outputTotal, k);
            }
            FastllmReleaseDequantScratch(dequant, ownScratch);
            FastllmCudaFree(halfInput);
#ifndef CUDA_NO_TENSOR_CORE
            FastllmCudaFree(halfOutput);
#endif
        } else {
            size_t scratchBytes = 0;
            bool ownScratch = false;
            T *dequant = (T*)FastllmBorrowDequantScratch(
                (size_t)k * m * sizeof(T), &scratchBytes, &ownScratch);
            const size_t bytesPerRow = (size_t)m * sizeof(T);
            const int rowsPerChunk = (int)std::min<size_t>(
                (size_t)k, std::max<size_t>(1, scratchBytes / bytesPerRow));
            const size_t compactRowBytes = fastllm::GetDataBytes(
                fastllm::DataType::INT4_GROUP32, 1, m);
            auto handle = getFastllmCublasHandle();
            cublasStatus_t status = CUBLAS_STATUS_SUCCESS;
            for (int row = 0; row < k; row += rowsPerChunk) {
                const int rows = std::min(rowsPerChunk, k - row);
                LaunchFastllmCudaInt4Group32CompactDequantVector(
                    (const uint8_t*)weight.cudaData +
                        (size_t)row * compactRowBytes,
                    dequant, rows, m);
                if constexpr (std::is_same<T, half>::value) {
                    half alpha = __float2half(1.0f), beta = __float2half(0.0f);
                    status = cublasGemmEx(
                        handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                        &alpha, dequant, cudaType, m, cudaInput, cudaType, m,
                        &beta, cudaOutput + row, cudaType, k, computeType,
                        static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
                } else {
                    float alpha = 1.0f, beta = 0.0f;
                    status = cublasGemmEx(
                        handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, n, m,
                        &alpha, dequant, cudaType, m, cudaInput, cudaType, m,
                        &beta, cudaOutput + row, cudaType, k, computeType,
                        static_cast<cublasGemmAlgo_t>(CUBLAS_GEMM_DEFAULT));
                }
                if (status != CUBLAS_STATUS_SUCCESS) {
                    FastllmReleaseDequantScratch(dequant, ownScratch);
                    printf("Error: INT4_GROUP32 compact cuBLAS error. status = %d\n",
                           status);
                    throw("int4_group32 compact cublas error");
                }
            }
            if (cudaBias != nullptr) {
                const int total = n * k;
                FastllmCudaInt4Group32CompactBiasKernel<T>
                    <<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(
                        cudaOutput, cudaBias, total, k);
            }
            FastllmReleaseDequantScratch(dequant, ownScratch);
        }
    }
    FastllmCudaFinishInput(input, cudaInput);
    FastllmCudaFinishOutput(output, cudaOutput);
    return true;
}

bool FastllmCudaHalfMatMulFloatInt4Group32(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k) {
    return FastllmCudaMatMulInt4Group32CompactBase<half>(
        input, weight, bias, output, n, m, k, CUDA_R_16F, CUDA_R_16F);
}

bool FastllmCudaBFloat16MatMulInt4Group32(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k) {
    return FastllmCudaMatMulInt4Group32CompactBase<__nv_bfloat16>(
        input, weight, bias, output, n, m, k, CUDA_R_16BF, CUDA_R_32F);
}

bool FastllmCudaMatMulFloatInt4Group32(
        const fastllm::Data &input, fastllm::Data &weight,
        const fastllm::Data &bias, fastllm::Data &output,
        int n, int m, int k) {
    return FastllmCudaMatMulInt4Group32CompactBase<float>(
        input, weight, bias, output, n, m, k, CUDA_R_32F, CUDA_R_32F);
}
