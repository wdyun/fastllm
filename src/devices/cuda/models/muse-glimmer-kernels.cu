//
// Sliding-window prefill attention for Muse-Glimmer local layers.
//
// The generic Attention path materializes a dense [qLen, kLen] mask and
// computes the full q*k score matrix for every local layer. For long prompts
// that dominates both memory and time, while each query only needs the most
// recent sliding_window keys. This kernel tiles the query dimension, runs QK
// and AV through cuBLAS on the bounded key slice of each query tile, and
// applies the causal + sliding-window mask inside an in-place softmax kernel.
//

#include "devices/cuda/fastllm-cuda.cuh"
#include "fastllm.h"
#if !defined(FASTLLM_CUDA_LEGACY_ONLY) && (!defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 700))
#ifndef FASTLLM_ENABLE_FLASHINFER
#define FASTLLM_ENABLE_FLASHINFER
#endif
#endif
#ifdef FASTLLM_ENABLE_FLASHINFER
#include "devices/cuda/fastllm-dense-prefill.cuh"
#endif

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <climits>
#include <cstdint>
#include <vector>

#include <cuda_fp16.h>

namespace {

constexpr size_t kMuseSlidingPrefillScratchLimit = 64ULL * 1024ULL * 1024ULL;

bool MusePrepareOutput(fastllm::Data &output, fastllm::DataType type,
                       const std::vector<int> &dims, int device) {
    output.dataType = type;
    output.Resize(dims);
    output.ToDevice(fastllm::DataDevice::CUDA, {device}, false);
    output.Allocate(false);
    return output.cudaData != nullptr;
}

__global__ void MuseSlidingAttentionPrefillSoftmaxKernel(
        __half *scores, int queryOffset, int queryChunk,
        int keyStart, int keyCount, int queryStartAbs, int keySlotOffset,
        int windowSize, float scale) {
    constexpr int warps = 8;
    int row = blockIdx.x;
    int token = queryOffset + row % queryChunk;
    int queryAbs = queryStartAbs + token;
    int firstSlot = max(keyStart, queryAbs - keySlotOffset - windowSize + 1);
    int lastSlot = min(keyStart + keyCount, queryAbs - keySlotOffset + 1);
    int visible = lastSlot - firstSlot;
    int visibleOffset = firstSlot - keyStart;
    __half *rowScores = scores + (uint64_t) row * keyCount;
    extern __shared__ float probabilities[];
    __shared__ float warpValues[warps];
    __shared__ float rowMaximum;
    __shared__ float rowSum;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    float localMaximum = -FLT_MAX;
    for (int i = threadIdx.x; i < visible; i += blockDim.x) {
        float value = __half2float(rowScores[visibleOffset + i]) * scale;
        probabilities[i] = value;
        localMaximum = fmaxf(localMaximum, value);
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        localMaximum = fmaxf(
            localMaximum,
            __shfl_down_sync(0xffffffffu, localMaximum, offset));
    }
    if (lane == 0) {
        warpValues[warp] = localMaximum;
    }
    __syncthreads();
    if (warp == 0) {
        float value = lane < warps ? warpValues[lane] : -FLT_MAX;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value = fmaxf(
                value, __shfl_down_sync(0xffffffffu, value, offset));
        }
        if (lane == 0) {
            rowMaximum = value;
        }
    }
    __syncthreads();

    float localSum = 0.0f;
    for (int i = threadIdx.x; i < visible; i += blockDim.x) {
        float value = __expf(probabilities[i] - rowMaximum);
        probabilities[i] = value;
        localSum += value;
    }
    for (int offset = 16; offset > 0; offset >>= 1) {
        localSum += __shfl_down_sync(0xffffffffu, localSum, offset);
    }
    if (lane == 0) {
        warpValues[warp] = localSum;
    }
    __syncthreads();
    if (warp == 0) {
        float value = lane < warps ? warpValues[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            value += __shfl_down_sync(0xffffffffu, value, offset);
        }
        if (lane == 0) {
            rowSum = value;
        }
    }
    __syncthreads();

    // Only clear the masked prefix/suffix; the visible slice is overwritten
    // below. This avoids rewriting every score row twice.
    for (int key = threadIdx.x; key < visibleOffset; key += blockDim.x) {
        rowScores[key] = __float2half_rn(0.0f);
    }
    for (int key = visibleOffset + visible + threadIdx.x;
         key < keyCount; key += blockDim.x) {
        rowScores[key] = __float2half_rn(0.0f);
    }
    for (int i = threadIdx.x; i < visible; i += blockDim.x) {
        rowScores[visibleOffset + i] = __float2half_rn(
            probabilities[i] / rowSum);
    }
}

#ifdef FASTLLM_ENABLE_FLASHINFER
__global__ void MuseCopyNhdToHndKernel(
        const half *__restrict__ source, half *__restrict__ output,
        int seqlen, int heads, int headDim) {
    size_t index = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t) seqlen * heads * headDim;
    if (index >= total) return;
    size_t channel = index % headDim;
    size_t token = (index / headDim) % seqlen;
    size_t head = index / ((size_t) headDim * seqlen);
    // source is NHD [seqlen, heads, headDim]
    output[(head * seqlen + token) * headDim + channel] =
        source[(token * heads + head) * headDim + channel];
}
#endif

__global__ void MuseLogitTransformKernel(float *data, int count,
                                         float factor, float multiplier,
                                         float softcap) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    float value = data[idx];
    if (softcap > 0.0f) {
        data[idx] = tanhf(value * factor) * softcap;
    } else {
        data[idx] = value * multiplier;
    }
}

} // namespace

bool FastllmCudaMuseApplyLogitTransform(fastllm::Data &logits,
                                        float multiplier, float softcap) {
    if (logits.dataDevice != fastllm::DataDevice::CUDA ||
        logits.dataType != fastllm::DataType::FLOAT32 ||
        logits.cudaData == nullptr) {
        return false;
    }
    int device = GetPointerDeviceId(logits.cudaData);
    if (device < 0) {
        return false;
    }
    FastllmCudaSetDevice(device);
    int count = (int) logits.Count(0);
    if (count <= 0) {
        return true;
    }
    const int threads = 256;
    int blocks = (count + threads - 1) / threads;
    float factor = softcap > 0.0f ? multiplier / softcap : 0.0f;
    MuseLogitTransformKernel<<<blocks, threads, 0, cudaStreamPerThread>>>(
        (float *) logits.cudaData, count, factor, multiplier, softcap);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMuseSlidingAttentionPrefill(
        const fastllm::Data &q, const fastllm::Data &k,
        const fastllm::Data &v, int queryStartAbs, int keySlotOffset,
        int windowSize, float scale, fastllm::Data &output) {
    if (windowSize <= 0 || windowSize > 8192 ||
        q.dataDevice != fastllm::DataDevice::CUDA ||
        q.dataType != fastllm::DataType::FLOAT16 ||
        q.cudaData == nullptr || q.dims.size() != 3 ||
        q.dims[0] <= 0 || q.dims[1] <= 0 || q.dims[2] <= 0 ||
        q.strides[2] != 1 ||
        k.dataDevice != fastllm::DataDevice::CUDA ||
        k.dataType != fastllm::DataType::FLOAT16 ||
        k.cudaData == nullptr || k.dims.size() != 3 ||
        k.dims[0] <= 0 || k.dims[1] <= 0 || k.dims[2] != q.dims[2] ||
        k.strides[2] != 1 ||
        v.dataDevice != fastllm::DataDevice::CUDA ||
        v.dataType != fastllm::DataType::FLOAT16 ||
        v.cudaData == nullptr || v.dims.size() != 3 ||
        v.dims[0] != k.dims[0] || v.dims[1] != k.dims[1] ||
        v.dims[2] <= 0 || v.strides[2] != 1) {
        return false;
    }
    int device = GetPointerDeviceId(q.cudaData);
    if (device < 0 || GetPointerDeviceId(k.cudaData) != device ||
        GetPointerDeviceId(v.cudaData) != device) {
        return false;
    }
    FastllmCudaSetDevice(device);

    const int qHeads = q.dims[0];
    const int kvHeads = k.dims[0];
    const int seqlen = q.dims[1];
    const int qkDim = q.dims[2];
    const int totalLen = k.dims[1];
    const int valueDim = v.dims[2];
    if (qHeads % kvHeads != 0) {
        return false;
    }
    const int group = qHeads / kvHeads;

    if (!MusePrepareOutput(output, fastllm::DataType::FLOAT16,
                           {qHeads, seqlen, valueDim}, device)) {
        return false;
    }

#ifdef FASTLLM_ENABLE_FLASHINFER
    if (qkDim == 128 && valueDim == 128 &&
        q.strides.size() == 3 && k.strides.size() == 3 && v.strides.size() == 3 &&
        q.strides[2] == 1 && k.strides[2] == 1 && v.strides[2] == 1 &&
        FastllmCudaFlashInferSupported() && !FastllmCudaGraphIsCapturingFast() &&
        std::getenv("FASTLLM_MUSE_DISABLE_SLIDING_FLASHINFER") == nullptr) {
        size_t outBytes = (size_t) seqlen * qHeads * valueDim * sizeof(half);
        size_t available = 0;
        bool own = false;
        half *nhd = (half *) FastllmBorrowCudaTempBuffer(outBytes, &available, &own);
        if (nhd != nullptr && available >= outBytes) {
            flashinfer::SinglePrefillParams<half, half, half> params(
                (half *) q.cudaData,
                (half *) k.cudaData,
                (half *) v.cudaData,
                nullptr, nhd, nullptr, nullptr,
                qHeads, kvHeads, seqlen, totalLen,
                (uint32_t) q.strides[1], (uint32_t) q.Count(1),
                (uint32_t) k.strides[1], (uint32_t) k.Count(1),
                qkDim, windowSize - 1, 0.0f, scale, 1.0f, 10000.0f);
            params.v_stride_n = (uint32_t) v.strides[1];
            params.v_stride_h = (uint32_t) v.Count(1);
            cudaError_t state = fastllm::DensePrefillHalf128Sliding(params, cudaStreamPerThread);
            if (state == cudaSuccess) {
                size_t total = (size_t) seqlen * qHeads * valueDim;
                int blocks = (int) ((total + 255) / 256);
                MuseCopyNhdToHndKernel<<<blocks, 256, 0, cudaStreamPerThread>>>(
                    nhd, (half *) output.cudaData, seqlen, qHeads, valueDim);
                bool ok = cudaGetLastError() == cudaSuccess;
                FastllmReleaseCudaTempBuffer(nhd, own);
                if (ok) return true;
            } else {
                cudaGetLastError();
                FastllmReleaseCudaTempBuffer(nhd, own);
            }
        } else {
            FastllmReleaseCudaTempBuffer(nhd, own);
        }
    }
#endif

    int queryChunk = std::min(seqlen, std::min(256, windowSize));
    __half *scores = nullptr;
    while (queryChunk > 0) {
        int maxKeyCount = std::min(totalLen, windowSize + queryChunk - 1);
        size_t scratchBytes =
            (size_t) qHeads * queryChunk * maxKeyCount * sizeof(__half);
        if (scratchBytes <= kMuseSlidingPrefillScratchLimit) {
            void *allocation = nullptr;
            FastllmCudaTryMallocResult result =
                FastllmCudaTryMalloc(&allocation, scratchBytes);
            if (result == FASTLLM_CUDA_TRY_MALLOC_SUCCESS && allocation != nullptr) {
                scores = (__half *) allocation;
                break;
            }
            if (result == FASTLLM_CUDA_TRY_MALLOC_ERROR) {
                return false;
            }
        }
        if (queryChunk == 1) {
            break;
        }
        queryChunk = (queryChunk + 1) / 2;
    }
    if (scores == nullptr) {
        return false;
    }

    const __half *qData = (const __half *) q.cudaData;
    const __half *kData = (const __half *) k.cudaData;
    const __half *vData = (const __half *) v.cudaData;
    __half *outputData = (__half *) output.cudaData;
    cublasHandle_t handle = getFastllmCublasHandle();
    const float alpha = 1.0f;
    const float beta = 0.0f;
    bool ok = true;
    for (int queryOffset = 0; queryOffset < seqlen && ok;
         queryOffset += queryChunk) {
        int current = std::min(queryChunk, seqlen - queryOffset);
        int firstSlot = std::max(
            0, queryStartAbs + queryOffset - keySlotOffset - windowSize + 1);
        int lastSlot = std::min(
            totalLen,
            queryStartAbs + queryOffset + current - 1 - keySlotOffset + 1);
        int keyCount = lastSlot - firstSlot;
        if (keyCount <= 0) {
            ok = false;
            break;
        }

        for (int kvh = 0; kvh < kvHeads && ok; kvh++) {
            int headStart = kvh * group;
            const __half *kHead =
                kData + (uint64_t) kvh * k.strides[0];
            const __half *kChunk =
                kHead + (uint64_t) firstSlot * k.strides[1];
            const __half *qHead =
                qData + (uint64_t) headStart * q.strides[0] +
                (uint64_t) queryOffset * q.strides[1];
            __half *scoresHead =
                scores + (uint64_t) headStart * current * keyCount;

            cublasStatus_t status = cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N,
                keyCount, current, qkDim, &alpha,
                kChunk, CUDA_R_16F, (int) k.strides[1], 0,
                qHead, CUDA_R_16F, (int) q.strides[1],
                (long long) q.strides[0], &beta,
                scoresHead, CUDA_R_16F, keyCount,
                (long long) current * keyCount, group,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (status != CUBLAS_STATUS_SUCCESS) {
                ok = false;
            }
        }
        if (!ok) {
            break;
        }

        MuseSlidingAttentionPrefillSoftmaxKernel<<<
            qHeads * current, 256,
            (size_t) windowSize * sizeof(float),
            cudaStreamPerThread>>>(
                scores, queryOffset, current, firstSlot, keyCount,
                queryStartAbs, keySlotOffset, windowSize, scale);
        if (cudaGetLastError() != cudaSuccess) {
            ok = false;
            break;
        }

        for (int kvh = 0; kvh < kvHeads && ok; kvh++) {
            int headStart = kvh * group;
            const __half *vHead =
                vData + (uint64_t) kvh * v.strides[0];
            const __half *vChunk =
                vHead + (uint64_t) firstSlot * v.strides[1];
            __half *scoresHead =
                scores + (uint64_t) headStart * current * keyCount;
            __half *outputHead =
                outputData + (uint64_t) headStart * output.strides[0];
            __half *outputChunk =
                outputHead + (uint64_t) queryOffset * output.strides[1];

            cublasStatus_t status = cublasGemmStridedBatchedEx(
                handle, CUBLAS_OP_N, CUBLAS_OP_N,
                valueDim, current, keyCount, &alpha,
                vChunk, CUDA_R_16F, (int) v.strides[1], 0,
                scoresHead, CUDA_R_16F, keyCount,
                (long long) current * keyCount, &beta,
                outputChunk, CUDA_R_16F, valueDim,
                (long long) output.strides[0], group,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (status != CUBLAS_STATUS_SUCCESS) {
                ok = false;
            }
        }
    }
    cudaError_t launchState = cudaGetLastError();
    DeviceSync();
    FastllmCudaFree(scores);
    return ok && launchState == cudaSuccess;
}

namespace {

__global__ void MuseDFlashConvFp16Kernel(
        const __half *__restrict__ source,
        const __half *__restrict__ dynamicProjection,
        const __half *__restrict__ baseKernel,
        __half *__restrict__ output,
        int tokenCount, int blockSize, int hiddenSize,
        int groupSize, int kernelSize, int side) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = tokenCount * hiddenSize;
    if (index >= total) {
        return;
    }
    int row = index / hiddenSize;
    int channel = index - row * hiddenSize;
    int groups = hiddenSize / groupSize;
    int group = channel / groupSize;
    int tokenInBlock = row % blockSize;
    float accumulated = 0.0f;
    for (int tap = 0; tap < kernelSize && tap <= tokenInBlock; tap++) {
        size_t dynamicIndex =
            (((size_t) row * 2 + side) * kernelSize + tap) * groups + group;
        size_t baseIndex =
            ((size_t) side * kernelSize + tap) * hiddenSize + channel;
        float coefficient =
            __half2float(dynamicProjection[dynamicIndex]) +
            __half2float(baseKernel[baseIndex]);
        float value = __half2float(source[(size_t) (row - tap) * hiddenSize + channel]);
        accumulated += coefficient * value;
    }
    output[index] = __float2half_rn(accumulated);
}

__global__ void MuseLogitsArgmaxRowsKernel(
        const float *__restrict__ logits, int rows, int columns, int *out) {
    const int row = blockIdx.x;
    if (row >= rows) {
        return;
    }
    const float *rowLogits = logits + (size_t) row * columns;
    float bestValue = -FLT_MAX;
    int bestIndex = INT_MAX;
    for (int column = threadIdx.x; column < columns; column += blockDim.x) {
        float value = rowLogits[column];
        if (value > bestValue || (value == bestValue && column < bestIndex)) {
            bestValue = value;
            bestIndex = column;
        }
    }
    __shared__ float sharedValues[256];
    __shared__ int sharedIndices[256];
    sharedValues[threadIdx.x] = bestValue;
    sharedIndices[threadIdx.x] = bestIndex;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            float otherValue = sharedValues[threadIdx.x + stride];
            int otherIndex = sharedIndices[threadIdx.x + stride];
            float mineValue = sharedValues[threadIdx.x];
            int mineIndex = sharedIndices[threadIdx.x];
            if (otherValue > mineValue ||
                (otherValue == mineValue && otherIndex < mineIndex)) {
                sharedValues[threadIdx.x] = otherValue;
                sharedIndices[threadIdx.x] = otherIndex;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out[row] = sharedIndices[0];
    }
}

} // namespace

bool FastllmCudaMuseDFlashConv(const fastllm::Data &source,
                               const fastllm::Data &dynamicProjection,
                               const fastllm::Data &baseKernel,
                               int side, int blockSize, int hiddenSize,
                               int groupSize, int kernelSize,
                               fastllm::Data &output) {
    if (side < 0 || side >= 2 || blockSize <= 0 || hiddenSize <= 0 ||
        groupSize <= 0 || kernelSize <= 0 ||
        hiddenSize % groupSize != 0 ||
        source.dataType != fastllm::DataType::FLOAT16 ||
        dynamicProjection.dataType != fastllm::DataType::FLOAT16 ||
        baseKernel.dataType != fastllm::DataType::FLOAT16 ||
        output.dataType != fastllm::DataType::FLOAT16 ||
        source.dataDevice != fastllm::DataDevice::CUDA ||
        dynamicProjection.dataDevice != fastllm::DataDevice::CUDA ||
        baseKernel.dataDevice != fastllm::DataDevice::CUDA ||
        output.dataDevice != fastllm::DataDevice::CUDA ||
        source.cudaData == nullptr || dynamicProjection.cudaData == nullptr ||
        baseKernel.cudaData == nullptr || output.cudaData == nullptr ||
        source.dims.empty() || source.dims.back() != hiddenSize ||
        source.Count(0) % ((uint64_t) blockSize * hiddenSize) != 0 ||
        output.Count(0) != source.Count(0) ||
        baseKernel.Count(0) != (uint64_t) 2 * kernelSize * hiddenSize ||
        dynamicProjection.Count(0) !=
            (source.Count(0) / hiddenSize) * 2 * kernelSize *
                (hiddenSize / groupSize)) {
        return false;
    }
    int device = GetPointerDeviceId(source.cudaData);
    if (device < 0 ||
        GetPointerDeviceId(dynamicProjection.cudaData) != device ||
        GetPointerDeviceId(baseKernel.cudaData) != device ||
        GetPointerDeviceId(output.cudaData) != device) {
        return false;
    }
    FastllmCudaSetDevice(device);
    int tokenCount = (int) (source.Count(0) / hiddenSize);
    int total = tokenCount * hiddenSize;
    MuseDFlashConvFp16Kernel<<<(total + 255) / 256, 256, 0, cudaStreamPerThread>>>(
        (const __half *) source.cudaData,
        (const __half *) dynamicProjection.cudaData,
        (const __half *) baseKernel.cudaData,
        (__half *) output.cudaData,
        tokenCount, blockSize, hiddenSize, groupSize, kernelSize, side);
    return cudaGetLastError() == cudaSuccess;
}

bool FastllmCudaMuseLogitsArgmaxRows(const fastllm::Data &logits,
                                     int rows, int columns,
                                     std::vector<int> &out) {
    if (rows <= 0 || columns <= 0 ||
        logits.dataType != fastllm::DataType::FLOAT32 ||
        logits.dataDevice != fastllm::DataDevice::CUDA ||
        logits.cudaData == nullptr ||
        logits.Count(0) < (uint64_t) rows * columns) {
        return false;
    }
    int device = GetPointerDeviceId(logits.cudaData);
    if (device < 0) {
        return false;
    }
    FastllmCudaSetDevice(device);
    int *deviceOut = (int *) FastllmCudaMalloc((size_t) rows * sizeof(int));
    if (deviceOut == nullptr) {
        return false;
    }
    MuseLogitsArgmaxRowsKernel<<<rows, 256, 0, cudaStreamPerThread>>>(
        (const float *) logits.cudaData, rows, columns, deviceOut);
    bool ok = cudaGetLastError() == cudaSuccess;
    out.resize(rows);
    if (ok) {
        FastllmCudaSyncCurrentThreadStream();
        FastllmCudaCopyFromDeviceToHost(out.data(), deviceOut,
                                        (size_t) rows * sizeof(int));
    }
    FastllmCudaFree(deviceOut);
    return ok;
}
