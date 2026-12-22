#include "utils.h"
#include "muse_glimmer.h"
#include "executor.h"
#ifdef USE_CUDA
#include "devices/cuda/fastllm-cuda.cuh"
#include "devices/cuda/fastllm-cuda-sampling.h"
#include "devices/multicuda/fastllm-multicuda.cuh"
bool FastllmCudaMuseApplyLogitTransform(fastllm::Data &logits,
                                        float multiplier, float softcap);
bool FastllmCudaInt4GroupG256W4A8MultiLinear(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count);
bool FastllmCudaInt4GroupG256W8A8MultiLinear(
        const fastllm::Data &input, const fastllm::Data *const *weights,
        fastllm::Data *const *outputs, int count);
bool FastllmCudaMuseDFlashConv(
        const fastllm::Data &source,
        const fastllm::Data &dynamicProjection,
        const fastllm::Data &baseKernel,
        int side, int blockSize, int hiddenSize,
        int groupSize, int kernelSize,
        fastllm::Data &output);
bool FastllmCudaMuseLogitsArgmaxRows(
        const fastllm::Data &logits, int rows, int columns,
        std::vector<int> &out);
#endif

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <set>
#include <limits>
#include <random>

#include "json11.hpp"

namespace fastllm {
    static std::string MuseGetDictValue(const std::map<std::string, std::string> &dicts,
                                        const std::string &key1,
                                        const std::string &key2,
                                        const std::string &defaultVal = "") {
        auto it = dicts.find(key1);
        if (it != dicts.end()) return it->second;
        it = dicts.find(key2);
        if (it != dicts.end()) return it->second;
        return defaultVal;
    }

    static bool MuseIsTrue(const std::string &s) {
        return s == "true" || s == "True" || s == "1";
    }

    static bool MuseSlidingPrefillEnabled() {
        static const bool enabled = []() {
            const char *value = std::getenv("FASTLLM_MUSE_DISABLE_SLIDING_PREFILL");
            return !(value != nullptr && value[0] != '\0' &&
                     std::string(value) != "0");
        }();
        return enabled;
    }

    MuseGlimmerModel::MuseGlimmerModel() {
        this->model_struct = "muse_glimmer";
        this->model_type = "muse_glimmer";
        this->use_new_engine = false;
        this->dataType = DataType::FLOAT16;
        this->kvCacheDataType = DataType::FLOAT16;

        this->pre_prompt = "";
        this->user_role = "";
        this->bot_role = "";
        this->history_sep = "";

        block_cnt = 52;
        embed_dim = 6656;
        num_attention_heads = 32;
        num_key_value_heads = 2;
        head_dim = 128;
        rotary_dim = 128;

        weight.embeddingNames.insert("model.language_model.embed_tokens.weight");
        weight.linearNames = {
            "lm_head.weight",
            "model.language_model.layers.*.self_attn.q_proj.weight",
            "model.language_model.layers.*.self_attn.k_proj.weight",
            "model.language_model.layers.*.self_attn.v_proj.weight",
            "model.language_model.layers.*.self_attn.o_proj.weight",
            "model.language_model.layers.*.self_attn.gate_proj.weight",
            "model.language_model.layers.*.mlp.gate_proj.weight",
            "model.language_model.layers.*.mlp.up_proj.weight",
            "model.language_model.layers.*.mlp.down_proj.weight"
        };
    }

    int MuseGlimmerModel::FloatBitsKey(float value) {
        int key = 0;
        memcpy(&key, &value, sizeof(value));
        return key;
    }

    DataType MuseGlimmerModel::ModelDataType() const {
        return this->dataType;
    }

    std::map<std::string, std::vector<std::pair<std::string, DataType>>>
    MuseGlimmerModel::GetTensorMap(const std::vector<std::string> &tensorNames) {
        std::map<std::string, std::vector<std::pair<std::string, DataType>>> result;
        // Text-only support for now: skip the vision tower / adapter weights so
        // we do not load or allocate unused multimodal parameters.
        std::vector<std::string> filtered;
        filtered.reserve(tensorNames.size());
        for (const auto &name : tensorNames) {
            if (dflashEnabled) {
                if (StartWith(name, "layers.") || name.rfind("candidate_selector.", 0) == 0 ||
                    name == "fc.weight_packed" || name == "hidden_norm.weight" || name == "norm.weight") {
                    std::string mapped = "dflash." + name;
                    if (name.size() >= 14 &&
                        name.compare(name.size() - 14, 14, ".weight_packed") == 0) {
                        // Muse assistant linears: fc, attention q/k/v/o, MLP gate/up/down.
                        mapped = "dflash." + name.substr(0, name.size() - 14) + ".weight";
                        result[name].push_back({mapped, DataType::INT4_GROUP});
                        continue;
                    }
                    if ((name.size() >= 13 &&
                         name.compare(name.size() - 13, 13, ".weight_scale") == 0) ||
                        (name.size() >= 14 &&
                         name.compare(name.size() - 14, 14, ".weight_offset") == 0)) {
                        // Auxiliary tensors are consumed by the packed INT4 loader.
                        continue;
                    }
                    static const std::set<std::string> dflashRootNorms = {
                        "hidden_norm.weight", "norm.weight"
                    };
                    if (dflashRootNorms.count(name) != 0) {
                        result[name].push_back({mapped, DataType::FLOAT32});
                        continue;
                    }
                    if (name.rfind("layers.", 0) == 0) {
                        const size_t dot = name.find('.', 7);
                        if (dot != std::string::npos) {
                            const std::string suffix = name.substr(dot + 1);
                            static const std::set<std::string> layerNorms = {
                                "input_layernorm.weight",
                                "post_attention_layernorm.weight",
                                "self_attn.q_norm.weight",
                                "self_attn.k_norm.weight"
                            };
                            if (layerNorms.count(suffix) != 0) {
                                result[name].push_back({mapped, DataType::FLOAT32});
                                continue;
                            }
                            if (suffix == "attention_conv.base_kernel" ||
                                suffix == "mlp_conv.base_kernel" ||
                                suffix == "attention_conv.kernel_projection.weight" ||
                                suffix == "mlp_conv.kernel_projection.weight") {
                                result[name].push_back({mapped, DataType::FLOAT16});
                                continue;
                            }
                        }
                    }
                    if (name == "candidate_selector.hidden_projection.weight") {
                        result[name].push_back({mapped, DataType::FLOAT16});
                        continue;
                    }
                    if (name == "candidate_selector.predecessor_codebook" ||
                        name == "candidate_selector.successor_codebook") {
                        result[name].push_back({mapped, DataType::BFLOAT16});
                        continue;
                    }
                }
            }
            if (StartWith(name, "model.language_model.") || name == "lm_head.weight" ||
                StartWith(name, "lm_head.")) {
                filtered.push_back(name);
            }
        }
        auto targetMap = basellm::GetTensorMap(filtered);
        result.insert(targetMap.begin(), targetMap.end());
        return result;
    }

    void MuseGlimmerModel::InitParams() {
        basellm::InitParams();
        auto &d = this->weight.dicts;

        std::string val = MuseGetDictValue(d, "text_config.hidden_size", "hidden_size", "6656");
        hidden_size = atoi(val.c_str());
        embed_dim = hidden_size;

        val = MuseGetDictValue(d, "text_config.intermediate_size", "intermediate_size", "19968");
        intermediate_size = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.num_attention_heads", "num_attention_heads", "32");
        num_attention_heads = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.num_key_value_heads", "num_key_value_heads", "2");
        num_key_value_heads = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.head_dim", "head_dim", "128");
        head_dim = atoi(val.c_str());
        rotary_dim = head_dim;

        val = MuseGetDictValue(d, "text_config.num_hidden_layers", "num_hidden_layers", "52");
        block_cnt = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.vocab_size", "vocab_size", "202048");
        vocab_size = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.sliding_window", "sliding_window", "2048");
        sliding_window = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.rms_norm_eps", "rms_norm_eps", "1e-5");
        rms_norm_eps = atof(val.c_str());

        val = MuseGetDictValue(d, "text_config.post_norm_eps", "post_norm_eps", "1e-8");
        post_norm_eps = atof(val.c_str());

        val = MuseGetDictValue(d, "text_config.qk_scale_factor", "qk_scale_factor", "3.87");
        qk_scale_factor = atof(val.c_str());

        val = MuseGetDictValue(d, "text_config.output_multiplier", "output_multiplier", "0.19611613513818404");
        output_multiplier = atof(val.c_str());

        val = MuseGetDictValue(d, "text_config.final_logit_softcapping", "final_logit_softcapping", "20.0");
        if (val != "None" && val != "null" && !val.empty()) {
            final_logit_softcapping = atof(val.c_str());
        }

        val = MuseGetDictValue(d, "text_config.max_position_embeddings", "max_position_embeddings", "1048576");
        max_positions = atoi(val.c_str());

        val = MuseGetDictValue(d, "text_config.eos_token_id", "eos_token_id", "");
        if (!val.empty() && val != "None" && val != "null") {
            if (val[0] == '[') {
                std::string error;
                auto parsed = json11::Json::parse(val, error);
                if (error.empty() && parsed.is_array() && !parsed.array_items().empty()) {
                    this->eos_token_id = parsed.array_items()[0].int_value();
                }
            } else {
                this->eos_token_id = atoi(val.c_str());
            }
        }
        val = MuseGetDictValue(d, "text_config.bos_token_id", "bos_token_id", "");
        if (!val.empty() && val != "None" && val != "null") {
            this->bos_token_id = atoi(val.c_str());
        }

        val = MuseGetDictValue(d, "text_config.rope_parameters.rope_theta",
                               "rope_parameters.rope_theta", "500000.0");
        rope_theta = atof(val.c_str());

        layer_types.clear();
        val = MuseGetDictValue(d, "text_config.layer_types", "layer_types", "");
        if (!val.empty() && val[0] == '[') {
            std::string error;
            auto arr = json11::Json::parse(val, error);
            if (error.empty() && arr.is_array()) {
                for (auto &item : arr.array_items()) {
                    layer_types.push_back(item.string_value() == "full_attention" ? 1 : 0);
                }
            }
        }
        if ((int) layer_types.size() < block_cnt) {
            layer_types.clear();
            for (int i = 0; i < block_cnt; i++) {
                layer_types.push_back(((block_cnt - 1 - i) % 4 == 0) ? 1 : 0);
            }
        }
        layer_types.resize(block_cnt);

        layer_rope_theta.clear();
        val = MuseGetDictValue(d, "text_config.layer_rope_theta", "layer_rope_theta", "");
        if (!val.empty() && val[0] == '[') {
            std::string error;
            auto arr = json11::Json::parse(val, error);
            if (error.empty() && arr.is_array()) {
                for (auto &item : arr.array_items()) {
                    layer_rope_theta.push_back((float) item.number_value());
                }
            }
        }
        if ((int) layer_rope_theta.size() < block_cnt) {
            layer_rope_theta.resize(block_cnt, 0.0f);
            for (int i = 0; i < block_cnt; i++) {
                if (layer_types[i] == 0) {
                    layer_rope_theta[i] = rope_theta;
                }
            }
        }
        layer_rope_theta.resize(block_cnt);

        // Build weightless RMSNorm scales used by embedding / qk normalization.
        {
            std::vector<float> onesHidden(hidden_size, 1.0f);
            this->weight["__muse_embed_norm.weight"].CopyFrom(
                Data(DataType::FLOAT32, {hidden_size}, onesHidden));
            std::vector<float> onesHead(head_dim, 1.0f);
            this->weight["__muse_qk_norm.weight"].CopyFrom(
                Data(DataType::FLOAT32, {head_dim}, onesHead));
        }

        ropeTables.clear();
        prepared = false;
        if (!layer_types.empty()) {
            dflashSlidingWindow = sliding_window;
        }
        ConfigureDFlash();
    }

    void MuseGlimmerModel::OnModelWeightsLoaded() {
        // Muse uses centered RMSNorm: output *= (1 + weight) for all decoder
        // layer norms. Fold the +1 once at load time so inference can use the
        // ordinary RMSNorm operator.
        static const std::string suffixes[] = {
            ".input_layernorm.weight",
            ".post_attention_layernorm.weight",
            ".pre_feedforward_layernorm.weight",
            ".post_feedforward_layernorm.weight"
        };
        for (auto &entry : this->weight.weight) {
            const std::string &name = entry.first;
            if (!StartWith(name, "model.language_model.layers.")) {
                continue;
            }
            bool centered = false;
            for (const auto &suffix : suffixes) {
                if (StringEndWith(name, suffix)) {
                    centered = true;
                    break;
                }
            }
            if (!centered) {
                continue;
            }
            Data &w = entry.second;
            w.ToDevice(DataDevice::CPU);
            if (w.dataType != DataType::FLOAT32) {
                ToDataType(w, DataType::FLOAT32);
                w.ToDevice(DataDevice::CPU);
            }
            float *ptr = (float*) w.cpuData;
            const int len = (int) w.Count(0);
            for (int i = 0; i < len; i++) {
                ptr[i] += 1.0f;
            }
        }
    }

    bool MuseGlimmerModel::NeedAttentionMask(int qlen, int klen) {
        if (((qlen == 1) || (qlen >= 1024))) {
            return false;
        }
        return true;
    }

    int MuseGlimmerModel::GetKVCacheRetainedTokens(int layer) const {
        if (layer < 0 || layer >= (int) layer_types.size() ||
            layer_types[layer] == 1) {
            return -1;
        }
        return std::max(0, sliding_window - 1);
    }

    void MuseGlimmerModel::EnsureRopeTables(const Data &positionIds) {
        Data posCpu(positionIds);
        posCpu.ToDevice(DataDevice::CPU);
        if (posCpu.dataType != DataType::FLOAT32) {
            ToDataType(posCpu, DataType::FLOAT32);
            posCpu.ToDevice(DataDevice::CPU);
        }
        float maxPosValue = 0.0f;
        const float *posPtr = (const float*) posCpu.cpuData;
        const int posCount = (int) posCpu.Count(0);
        for (int i = 0; i < posCount; i++) {
            maxPosValue = std::max(maxPosValue, posPtr[i]);
        }
        int required = (int) std::floor(maxPosValue) + 1;
        required = std::max(1, required);

        for (int layer = 0; layer < block_cnt; layer++) {
            float theta = layer_rope_theta[layer];
            if (theta <= 0.0f) {
                continue;
            }
            int key = FloatBitsKey(theta);
            auto it = ropeTables.find(key);
            if (it == ropeTables.end()) {
                it = ropeTables.emplace(key, std::make_pair(Data(), Data())).first;
            }
            Data &sinData = it->second.first;
            Data &cosData = it->second.second;
            int currentPositions = sinData.dims.size() == 2 ? sinData.dims[0] : 0;
            if (currentPositions >= required) {
                continue;
            }
            int positions = std::max(16384, required);
            positions = ((positions + 4095) / 4096) * 4096;
            int halfDim = head_dim / 2;
            std::vector<float> invFreq(halfDim);
            for (int i = 0; i < halfDim; i++) {
                invFreq[i] = 1.0f / powf(theta, (float) (2 * i) / (float) head_dim);
            }
            std::vector<float> fsin((size_t) positions * halfDim);
            std::vector<float> fcos((size_t) positions * halfDim);
            for (int p = 0; p < positions; p++) {
                for (int j = 0; j < halfDim; j++) {
                    float angle = (float) p * invFreq[j];
                    fsin[(size_t) p * halfDim + j] = sinf(angle);
                    fcos[(size_t) p * halfDim + j] = cosf(angle);
                }
            }
            sinData.CopyFrom(Data(DataType::FLOAT32, {positions, halfDim}, fsin));
            cosData.CopyFrom(Data(DataType::FLOAT32, {positions, halfDim}, fcos));
        }
    }

    Data &MuseGlimmerModel::GetRopeSinData(float theta) {
        return ropeTables[FloatBitsKey(theta)].first;
    }

    Data &MuseGlimmerModel::GetRopeCosData(float theta) {
        return ropeTables[FloatBitsKey(theta)].second;
    }

    void MuseGlimmerModel::BuildSlidingMask(const Data &attentionMask,
                                            const Data &positionIds,
                                            const std::vector<float> &positionValues,
                                            int bsz, int qLen, int kLen, int pastLen,
                                            Data &outMask) {
        BuildAttentionMask(attentionMask, positionIds, positionValues,
                           bsz, qLen, kLen, pastLen, sliding_window, outMask);
    }

    void MuseGlimmerModel::BuildAttentionMask(const Data &attentionMask,
                                              const Data &positionIds,
                                              const std::vector<float> &positionValues,
                                              int bsz, int qLen, int kLen, int pastLen,
                                              int windowSize, Data &outMask) {
        (void) positionIds;
        std::vector<float> baseMask;
        int baseDims = (int) attentionMask.dims.size();
        bool hasBase = baseDims > 0;
        if (hasBase) {
            Data baseCpu(attentionMask);
            baseCpu.ToDevice(DataDevice::CPU);
            if (baseCpu.dataType != DataType::FLOAT32) {
                ToDataType(baseCpu, DataType::FLOAT32);
                baseCpu.ToDevice(DataDevice::CPU);
            }
            const float *ptr = (const float*) baseCpu.cpuData;
            baseMask.assign(ptr, ptr + baseCpu.Count(0));
        }
        std::vector<float> mask((size_t) bsz * qLen * kLen, 0.0f);
        auto baseAt = [&](int b, int q, int k) -> float {
            if (!hasBase) return 0.0f;
            if (baseDims == 2) {
                if (attentionMask.dims[0] == qLen && attentionMask.dims[1] == kLen) {
                    return baseMask[(size_t) q * kLen + k];
                }
                if (attentionMask.dims[0] == bsz && attentionMask.dims[1] == kLen && qLen == 1) {
                    return baseMask[(size_t) b * kLen + k];
                }
                return 0.0f;
            }
            if (baseDims == 3) {
                int row = std::min(b, attentionMask.dims[0] - 1);
                int qi = std::min(q, attentionMask.dims[1] - 1);
                int ki = std::min(k, attentionMask.dims[2] - 1);
                return baseMask[((size_t) row * attentionMask.dims[1] + qi) * attentionMask.dims[2] + ki];
            }
            return 0.0f;
        };

        for (int b = 0; b < bsz; b++) {
            int lastPosIndex = b * qLen + (qLen - 1);
            int lastQueryAbs = lastPosIndex < (int) positionValues.size()
                               ? (int) std::lround(positionValues[lastPosIndex])
                               : pastLen + qLen - 1;
            int slotOffset = lastQueryAbs - (pastLen + qLen - 1);
            for (int q = 0; q < qLen; q++) {
                int posIndex = b * qLen + q;
                int queryAbs = posIndex < (int) positionValues.size()
                               ? (int) std::lround(positionValues[posIndex])
                               : pastLen + q;
                for (int k = 0; k < kLen; k++) {
                    bool masked = baseAt(b, q, k) > 0.5f;
                    int keyAbs = k + slotOffset;
                    if (!masked && (keyAbs > queryAbs ||
                                    (windowSize > 0 && queryAbs - keyAbs >= windowSize))) {
                        masked = true;
                    }
                    mask[((size_t) b * qLen + q) * kLen + k] = masked ? 1.0f : 0.0f;
                }
            }
        }
        DataType maskType = (this->dataType == DataType::FLOAT32) ? DataType::FLOAT32 : DataType::FLOAT16;
        if (bsz == 1) {
            outMask.CopyFrom(Data(maskType, {qLen, kLen}, mask));
        } else {
            outMask.CopyFrom(Data(maskType, {bsz, qLen, kLen}, mask));
        }
    }

    void MuseGlimmerModel::ConfigureDFlash() {
        dflashEnabled = false;
        auto getDictValue = [&](const std::string &key, const std::string &defaultValue) {
            auto it = this->weight.dicts.find(key);
            return it == this->weight.dicts.end() ? defaultValue : it->second;
        };
        dflashEnabled = !getDictValue("dflash.model_path", "").empty();
        if (!dflashEnabled) return;
        auto requireInt = [&](const std::string &key) {
            const std::string value = getDictValue("dflash." + key, "");
            AssertInFastLLM(!value.empty(), "DFlash config is missing " + key + ".");
            return atoi(value.c_str());
        };
        dflashCheckpointBlockSize = requireInt("dflash_config.block_size");
        dflashLayers = requireInt("num_hidden_layers");
        dflashHeads = requireInt("num_attention_heads");
        dflashKvHeads = requireInt("num_key_value_heads");
        dflashHeadDim = requireInt("head_dim");
        dflashIntermediateSize = requireInt("intermediate_size");
        dflashMaskTokenId = requireInt("dflash_config.mask_token_id");
        dflashConvGroupSize = requireInt("dflash_config.conv_group_size");
        dflashConvKernelSize = requireInt("dflash_config.conv_kernel_size");
        dflashSelectorRank = requireInt("dflash_config.selector_rank");
        dflashSelectorTopK = requireInt("dflash_config.selector_top_k");
        dflashSlidingWindow = requireInt("sliding_window");
        dflashRmsNormEps = (float) atof(getDictValue("dflash.rms_norm_eps", "1e-5").c_str());
        std::string ropeTheta = getDictValue("dflash.rope_parameters.rope_theta",
                                             getDictValue("dflash.rope_theta", "500000.0"));
        if (ropeTheta.empty()) ropeTheta = "500000.0";
        dflashRopeTheta = (float) atof(ropeTheta.c_str());
        dflashRuntimeBlockSize = std::min(dflashCheckpointBlockSize, 8);
        if (const char *runtimeBlock = std::getenv("FASTLLM_DFLASH_BLOCK_SIZE")) {
            if (runtimeBlock[0] != '\0') {
                dflashRuntimeBlockSize = atoi(runtimeBlock);
            }
        }
        dflashTargetLayerIds.clear();
        std::string targetLayerError;
        auto targetLayerJson = json11::Json::parse(
            getDictValue("dflash.dflash_config.target_layer_ids", ""),
            targetLayerError);
        AssertInFastLLM(targetLayerError.empty() && targetLayerJson.is_array(),
                        "DFlash target_layer_ids must be an integer array.");
        for (const auto &item : targetLayerJson.array_items()) {
            dflashTargetLayerIds.push_back(item.int_value());
        }
        const int dflashHiddenSize = requireInt("hidden_size");
        const int dflashVocabSize = requireInt("vocab_size");
        AssertInFastLLM(
            dflashRuntimeBlockSize >= 2 &&
            dflashRuntimeBlockSize <= dflashCheckpointBlockSize &&
            dflashHiddenSize == hidden_size &&
            dflashHeads > 0 && dflashKvHeads > 0 &&
            dflashHeads % dflashKvHeads == 0 &&
            dflashHeadDim == head_dim &&
            dflashConvKernelSize == 2 &&
            dflashConvGroupSize > 0 &&
            dflashHiddenSize % dflashConvGroupSize == 0 &&
            dflashLayers > 0 && dflashVocabSize == vocab_size &&
            !dflashTargetLayerIds.empty(),
            "DFlash checkpoint is incompatible with the target model.");
        for (int layer : dflashTargetLayerIds) {
            AssertInFastLLM(layer >= 0 && layer < block_cnt,
                            "DFlash target layer id is out of range.");
        }
        const std::string namePrefix = "dflash.layers.";
        this->weight.linearNames.insert("dflash.fc.weight");
        this->weight.linearNames.insert("dflash.candidate_selector.hidden_projection.weight");
        for (int layer = 0; layer < dflashLayers; layer++) {
            const std::string prefix = namePrefix + std::to_string(layer) + ".";
            for (const std::string &suffix : {
                     "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                     "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                     "mlp.gate_proj.weight", "mlp.up_proj.weight",
                     "mlp.down_proj.weight",
                     "attention_conv.kernel_projection.weight",
                     "mlp_conv.kernel_projection.weight"}) {
                this->weight.linearNames.insert(prefix + suffix);
            }
        }
        dflashSessions.clear();
        dflashDraftPrepared = false;
        dflashPreparedDevice = -1;
    }

    void MuseGlimmerModel::OnResponseContextCreated(ResponseContext *context) {
        if (context == nullptr || context->pastKeyValues.empty()) return;
        EraseDFlashSession(&context->pastKeyValues[0].first);
    }

    void MuseGlimmerModel::OnResponseContextRemoved(ResponseContext *context) {
        if (context == nullptr || context->pastKeyValues.empty()) return;
        EraseDFlashSession(&context->pastKeyValues[0].first);
    }

    bool MuseGlimmerModel::DFlashGenerationSupported(const GenerationConfig &generationConfig) const {
        if (!dflashEnabled || generationConfig.output_logits) return false;
        if (fabs(generationConfig.repeat_penalty - 1.0f) > 1e-6f) return false;
        if (generationConfig.tool_call_token_mask ||
            !generationConfig.tool_call_allowed_token_ids.empty() ||
            !generationConfig.tool_call_allowed_names.empty() ||
            generationConfig.tool_call_name_constraint_enabled ||
            generationConfig.tool_call_parameter_name_constraint_enabled) {
            return false;
        }
        return true;
    }

    MuseGlimmerModel::DFlashSession &MuseGlimmerModel::GetDFlashSession(const void *key) {
        std::lock_guard<std::mutex> lock(dflashSessionMutex);
        auto &holder = dflashSessions[key];
        if (!holder) {
            holder.reset(new DFlashSession());
        }
        return *holder;
    }

    void MuseGlimmerModel::ResetDFlashSession(DFlashSession &session) {
        session.initialized = false;
        session.disabled = false;
        session.committedTokens = 0;
        session.ClearDraftKeyValues();
        session.pendingOutputs.clear();
    }

    void MuseGlimmerModel::EraseDFlashSession(const void *key) {
        std::lock_guard<std::mutex> lock(dflashSessionMutex);
        dflashSessions.erase(key);
    }

    Data &MuseGlimmerModel::DFlashWeight(const std::string &name) {
        auto it = this->weight.weight.find(name);
        AssertInFastLLM(it != this->weight.weight.end() && !it->second.dims.empty(),
                        "DFlash weight is missing: " + name);
        return it->second;
    }

    void MuseGlimmerModel::PrepareDFlash(int device) {
#ifdef USE_CUDA
        const bool tp = museTpPrepared && museTpDevices.size() == 2;
        if (dflashDraftPrepared && dflashPreparedDevice == device &&
            dflashTpPrepared == tp) return;
        FastllmCudaSetDevice(device);
        if (tp) {
            const std::vector<int> &devices = museTpDevices;
            auto replicateWeight = [&](const std::string &name) {
                Data &w = DFlashWeight(name);
                w.name = name;
                ReplicateMuseWeight(w, devices);
            };
            auto moveWeight = [&](const std::string &name) {
                Data &w = DFlashWeight(name);
                w.name = name;
                w.ToDevice(DataDevice::CUDA, {device}, true);
            };
            auto splitRows = [&](const std::string &name) {
                Data &w = DFlashWeight(name);
                w.name = name;
                if (w.multiDeviceData) return;
                Data emptyBias;
                std::vector<int> devCopy = devices;
                DivisionScheme scheme = BuildMultiCudaRowSplitScheme(
                    w, devCopy, const_cast<std::map<int, int>&>(museTpRatios));
                AssertInFastLLM(SplitMultiCudaWeight(w, emptyBias, devCopy, scheme, 0),
                                "Muse DFlash TP failed to split row weight: " + name);
            };
            auto splitColumns = [&](const std::string &name) {
                Data &w = DFlashWeight(name);
                w.name = name;
                if (w.multiDeviceData) return;
                Data emptyBias;
                std::vector<int> devCopy = devices;
                DivisionScheme scheme = BuildMultiCudaColumnSplitScheme(
                    w, devCopy, const_cast<std::map<int, int>&>(museTpRatios));
                AssertInFastLLM(SplitMultiCudaWeight(w, emptyBias, devCopy, scheme, 1),
                                "Muse DFlash TP failed to split column weight: " + name);
            };
            // Context projection and selector projection run on rank 0 only;
            // norms and dynamic-convolution kernels are replicated on both ranks.
            moveWeight("dflash.fc.weight");
            moveWeight("dflash.candidate_selector.hidden_projection.weight");
            replicateWeight("dflash.hidden_norm.weight");
            replicateWeight("dflash.norm.weight");
            for (int layer = 0; layer < dflashLayers; layer++) {
                const std::string prefix =
                    "dflash.layers." + std::to_string(layer) + ".";
                for (const std::string &suffix : {
                         "input_layernorm.weight", "post_attention_layernorm.weight",
                         "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                         "attention_conv.base_kernel",
                         "attention_conv.kernel_projection.weight",
                         "mlp_conv.base_kernel",
                         "mlp_conv.kernel_projection.weight"}) {
                    replicateWeight(prefix + suffix);
                }
                splitRows(prefix + "self_attn.q_proj.weight");
                splitRows(prefix + "self_attn.k_proj.weight");
                splitRows(prefix + "self_attn.v_proj.weight");
                splitRows(prefix + "mlp.gate_proj.weight");
                splitRows(prefix + "mlp.up_proj.weight");
                splitColumns(prefix + "self_attn.o_proj.weight");
                splitColumns(prefix + "mlp.down_proj.weight");
            }
            DFlashWeight("dflash.candidate_selector.predecessor_codebook").ToDevice(DataDevice::CPU);
            DFlashWeight("dflash.candidate_selector.successor_codebook").ToDevice(DataDevice::CPU);
            int halfDim = dflashHeadDim / 2;
            std::vector<float> invFreq(halfDim);
            for (int i = 0; i < halfDim; i++) {
                invFreq[i] = 1.0f / powf(dflashRopeTheta,
                                         (float) (2 * i) / (float) dflashHeadDim);
            }
            dflashRopeInvFreq = Data();
            dflashRopeInvFreq.CopyFrom(
                Data(DataType::FLOAT32, {halfDim}, invFreq));
            ReplicateMuseWeight(dflashRopeInvFreq, devices);
        } else {
            auto moveWeight = [&](const std::string &name) {
                Data &w = DFlashWeight(name);
                w.name = name;
                w.ToDevice(DataDevice::CUDA, {device}, true);
            };
            moveWeight("dflash.fc.weight");
            moveWeight("dflash.hidden_norm.weight");
            moveWeight("dflash.norm.weight");
            moveWeight("dflash.candidate_selector.hidden_projection.weight");
            for (int layer = 0; layer < dflashLayers; layer++) {
                const std::string prefix =
                    "dflash.layers." + std::to_string(layer) + ".";
                for (const std::string &suffix : {
                         "input_layernorm.weight", "post_attention_layernorm.weight",
                         "self_attn.q_norm.weight", "self_attn.k_norm.weight",
                         "self_attn.q_proj.weight", "self_attn.k_proj.weight",
                         "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                         "mlp.gate_proj.weight", "mlp.up_proj.weight",
                         "mlp.down_proj.weight",
                         "attention_conv.base_kernel",
                         "attention_conv.kernel_projection.weight",
                         "mlp_conv.base_kernel",
                         "mlp_conv.kernel_projection.weight"}) {
                    moveWeight(prefix + suffix);
                }
            }
            DFlashWeight("dflash.candidate_selector.predecessor_codebook").ToDevice(DataDevice::CPU);
            DFlashWeight("dflash.candidate_selector.successor_codebook").ToDevice(DataDevice::CPU);
            int halfDim = dflashHeadDim / 2;
            std::vector<float> invFreq(halfDim);
            for (int i = 0; i < halfDim; i++) {
                invFreq[i] = 1.0f / powf(dflashRopeTheta,
                                         (float) (2 * i) / (float) dflashHeadDim);
            }
            dflashRopeInvFreq = Data();
            dflashRopeInvFreq.CopyFrom(
                Data(DataType::FLOAT32, {halfDim}, invFreq));
            dflashRopeInvFreq.ToDevice(DataDevice::CUDA, {device}, true);
        }
        FastllmCudaSetDevice(device);
        ForceDeviceSync();
        dflashDraftPrepared = true;
        dflashTpPrepared = tp;
        dflashPreparedDevice = device;
#else
        (void) device;
#endif
    }

    static void MusePrepareCudaData(Data &data, DataType type,
                                    const std::vector<int> &dims, int device) {
        data.dataType = type;
        data.UpdateUnitSize();
        data.Resize(dims);
        data.ToDevice(DataDevice::CUDA, {device}, false);
        data.Allocate(false);
    }

    static bool MuseEnsureDraftCache(Data &cache, int heads, int headDim,
                                     int required, int allocationUnit, int device) {
        if (cache.dims.empty() && cache.expansionDims.empty()) {
            cache.dataType = DataType::FLOAT16;
            cache.UpdateUnitSize();
            cache.dataDevice = DataDevice::CUDA;
            cache.dataDeviceIds = {device};
        }
        const int current = cache.dims.empty() ? 0 : cache.dims[1];
        if (cache.expansionDims.size() >= 3 &&
            cache.expansionDims[0] == heads &&
            cache.expansionDims[1] >= current + required &&
            cache.expansionDims[2] == headDim) {
            return true;
        }
        int need = current + required;
        int capacity = std::min(256, allocationUnit);
        if (need < allocationUnit) {
            while (capacity < need) capacity = std::min(capacity * 2, allocationUnit);
        } else {
            capacity = ((need - 1) / allocationUnit + 1) * allocationUnit;
        }
        if (cache.dims.empty() && cache.expansionSize > 0) {
            cache.FreeSpace();
        }
        cache.Expansion({heads, capacity, headDim});
        return true;
    }

    static bool MuseDataToCpuFloat32(const Data &input, std::vector<float> &out) {
        Data temp(input);
        temp.ToDevice(DataDevice::CPU);
        if (temp.dataType != DataType::FLOAT32) {
            ToDataType(temp, DataType::FLOAT32);
            temp.ToDevice(DataDevice::CPU);
        }
        if (temp.cpuData == nullptr) return false;
        const float *ptr = (const float *) temp.cpuData;
        out.assign(ptr, ptr + temp.Count(0));
        return true;
    }

    static bool MuseDataToCpuInts(const Data &input, std::vector<int> &out) {
        std::vector<float> values;
        if (!MuseDataToCpuFloat32(input, values)) return false;
        out.resize(values.size());
        for (size_t i = 0; i < values.size(); i++) {
            out[i] = (int) std::lround(values[i]);
        }
        return true;
    }

    namespace {
    class MuseScopedThreadExecutor {
    public:
        explicit MuseScopedThreadExecutor(int device) : oldExecutor(GetExecutor()) {
            static thread_local std::unique_ptr<Executor> threadExecutor;
            if (!threadExecutor) {
                threadExecutor.reset(new Executor());
            }
            threadExecutor->SetFirstDevice("cuda:" + std::to_string(device));
            SetCurrentThreadExecutor(threadExecutor.get());
        }

        ~MuseScopedThreadExecutor() {
            SetCurrentThreadExecutor(oldExecutor);
        }

        MuseScopedThreadExecutor(const MuseScopedThreadExecutor &) = delete;
        MuseScopedThreadExecutor &operator=(const MuseScopedThreadExecutor &) = delete;

    private:
        void *oldExecutor;
    };
    } // namespace

    void MuseGlimmerModel::CompactDFlashContext(DFlashSession &session) {
        int keepTokens = std::max(1, dflashSlidingWindow - 1);
        int threshold = keepTokens + 128;
        std::vector<std::vector<std::pair<Data, Data> >*> lists;
        if (!session.draftKeyValues.empty()) lists.push_back(&session.draftKeyValues);
        if (!session.draftKeyValuesRank1.empty()) lists.push_back(&session.draftKeyValuesRank1);
        for (auto *list : lists) {
            if (list->empty()) continue;
            Data &firstKey = (*list)[0].first;
            if (firstKey.dims.size() != 3 ||
                firstKey.dims[1] <= threshold) {
                continue;
            }
            if (!firstKey.dataDeviceIds.empty()) {
                FastllmCudaSetDevice(firstKey.dataDeviceIds[0]);
            }
            for (auto &kv : *list) {
                for (Data *cache : {&kv.first, &kv.second}) {
                    if (cache->dims.size() != 3 || cache->dims[1] <= keepTokens) continue;
                    int oldTokens = cache->dims[1];
                    int heads = cache->dims[0];
                    int headDim = cache->dims[2];
                    Data tail;
                    Split(*cache, 1, oldTokens - keepTokens, oldTokens, tail);
                    cache->CopyFrom(tail);
                    cache->Expansion({heads, keepTokens + 256, headDim});
                }
            }
        }
    }

    bool MuseGlimmerModel::AppendDFlashContext(int device, DFlashSession &session,
                                               const std::vector<Data> &features,
                                               const std::vector<float> &positions,
                                               int rows) {
#ifdef USE_CUDA
        if (rows <= 0 || features.size() != dflashTargetLayerIds.size() ||
            (int) positions.size() < rows) {
            return false;
        }
        const bool tp = museTpPrepared && museTpDevices.size() == 2 && dflashTpPrepared;
        const int tpSize = tp ? 2 : 1;
        const int localKvHeads = dflashKvHeads / tpSize;
        FastllmCudaSetDevice(device);
        Data combined;
        for (size_t i = 0; i < features.size(); i++) {
            Data part;
            if (features[i].dims.size() == 3 && features[i].dims[1] > rows) {
                Split(features[i], 1, 0, rows, part);
            } else {
                part.CopyFrom(features[i]);
            }
            if (part.dataType != DataType::FLOAT16) {
                ToDataType(part, DataType::FLOAT16);
            }
            if (part.dataDevice != DataDevice::CUDA) {
                part.ToDevice(DataDevice::CUDA, {device}, true);
            }
            if (i == 0) {
                combined.CopyFrom(part);
            } else {
                Data next;
                Cat(combined, part, 2, next);
                combined.CopyFrom(next);
            }
        }
        Data projected;
        Linear(combined, DFlashWeight("dflash.fc.weight"), *GetEmptyData(), projected);
        if (projected.dataType != DataType::FLOAT16) {
            ToDataType(projected, DataType::FLOAT16);
        }
        Data contextHidden;
        RMSNorm(projected,
                *GetMuseWeightForDevice("dflash.hidden_norm.weight", device),
                dflashRmsNormEps, contextHidden);
        if (contextHidden.dataType != DataType::FLOAT16) {
            ToDataType(contextHidden, DataType::FLOAT16);
        }
        session.EnsureDraftKeyValues(dflashLayers, tpSize);
        auto appendRank = [&](int rank, int dev, Data &context) {
            FastllmCudaSetDevice(dev);
            Data posData(DataType::FLOAT32, {1, rows},
                         std::vector<float>(positions.begin(),
                                            positions.begin() + rows));
            posData.ToDevice(DataDevice::CUDA, {dev}, true);
            Data &ropeInvFreq = dflashRopeInvFreq.multiDeviceData
                                    ? *dflashRopeInvFreq.multiDeviceDatas.at(dev)
                                    : dflashRopeInvFreq;
            auto &kvs = session.DraftKeyValues(rank);
            for (int layer = 0; layer < dflashLayers; layer++) {
                const std::string prefix =
                    "dflash.layers." + std::to_string(layer) + ".";
                Data emptyBias;
                Data key, value;
                Linear(context,
                       *GetMuseWeightForDevice(prefix + "self_attn.k_proj.weight", dev),
                       emptyBias, key);
                Linear(context,
                       *GetMuseWeightForDevice(prefix + "self_attn.v_proj.weight", dev),
                       emptyBias, value);
                key.Reshape({1, rows, localKvHeads, dflashHeadDim});
                Data keyNormed;
                RMSNorm(key, *GetMuseWeightForDevice(prefix + "self_attn.k_norm.weight", dev),
                        dflashRmsNormEps, keyNormed);
                if (keyNormed.dataType != DataType::FLOAT16) {
                    ToDataType(keyNormed, DataType::FLOAT16);
                }
                if (keyNormed.dataDevice != DataDevice::CUDA) {
                    keyNormed.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                if (!FastllmCudaDFlashApplyRope(keyNormed, posData, ropeInvFreq)) {
                    return false;
                }
                PermuteSelf(keyNormed, {0, 2, 1, 3});
                keyNormed.Reshape({localKvHeads, rows, dflashHeadDim});
                value.Reshape({1, rows, localKvHeads, dflashHeadDim});
                if (value.dataType != DataType::FLOAT16) {
                    ToDataType(value, DataType::FLOAT16);
                }
                PermuteSelf(value, {0, 2, 1, 3});
                value.Reshape({localKvHeads, rows, dflashHeadDim});
                Data &keyCache = kvs[layer].first;
                Data &valueCache = kvs[layer].second;
                MuseEnsureDraftCache(keyCache, localKvHeads, dflashHeadDim,
                                     rows, 256, dev);
                MuseEnsureDraftCache(valueCache, localKvHeads, dflashHeadDim,
                                     rows, 256, dev);
                if (keyCache.dataDevice != DataDevice::CUDA) {
                    keyCache.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                if (valueCache.dataDevice != DataDevice::CUDA) {
                    valueCache.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                CatDirect(keyCache, keyNormed, 1);
                CatDirect(valueCache, value, 1);
            }
            return true;
        };
        if (!tp) {
            if (!appendRank(0, device, contextHidden)) return false;
        } else {
            std::vector<Data> rankContext(tpSize);
            rankContext[0].CopyFrom(contextHidden);
            FastllmCudaSetDevice(device);
            ForceDeviceSync();
            const int broadcastElements = (int) contextHidden.Count(0);
            std::vector<int> rankOk(tpSize, 1);
            std::vector<std::exception_ptr> errors(tpSize);
            museTpWorkerGroup.Run(museTpDevices, [&](int r) {
                const int dev = museTpDevices[r];
                MuseScopedThreadExecutor scopedExecutor(dev);
                FastllmCudaSetDevice(dev);
                if (r > 0) {
                    MusePrepareCudaData(rankContext[r], DataType::FLOAT16,
                                        contextHidden.dims, dev);
                }
                FastllmNcclBroadcast(rankContext[r].cudaData, broadcastElements,
                                     (int) DataType::FLOAT16,
                                     museTpDevices[0], dev);
                rankOk[r] = appendRank(r, dev, rankContext[r]) ? 1 : 0;
                FastllmCudaSetDevice(dev);
                ForceDeviceSync();
            }, errors);
            for (auto &error : errors) {
                if (error) std::rethrow_exception(error);
            }
            for (int r = 0; r < tpSize; r++) {
                if (!rankOk[r]) return false;
            }
        }
        CompactDFlashContext(session);
        return true;
#else
        (void) device; (void) session; (void) features; (void) positions; (void) rows;
        return false;
#endif
    }

    namespace {
    static float MuseDFlashSelectorUniform() {
        static thread_local std::mt19937 rng(std::random_device{}());
        static thread_local std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
        return uniform(rng);
    }

    static void MuseDFlashBf16Scores(const uint16_t *book, const int *ids,
                                     const float *hidden, float *scores,
                                     int rank, int count) {
        for (int candidate = 0; candidate < count; candidate++) {
            const uint16_t *row = book + (size_t) ids[candidate] * rank;
            float sum = scores[candidate];
            for (int r = 0; r < rank; r++) {
                sum += hidden[r] * BFloat16BitsToFloat32(row[r]);
            }
            scores[candidate] = sum;
        }
    }
    } // namespace

    bool MuseGlimmerModel::DraftDFlash(int device, DFlashSession &session,
                                       int anchorToken,
                                       const GenerationConfig &generationConfig,
                                       std::vector<int> &draftTokens,
                                       std::vector<int> &candidateIds,
                                       std::vector<float> &candidateProbs) {
#ifdef USE_CUDA
        PrepareDFlash(device);
        const bool tp = museTpPrepared && museTpDevices.size() == 2 && dflashTpPrepared;
        const int tpSize = tp ? 2 : 1;
        const int localHeads = dflashHeads / tpSize;
        const int localKvHeads = dflashKvHeads / tpSize;
        FastllmCudaSetDevice(device);
        // Only the first runtimeBlockSize rows can affect the selected slots:
        // attention masks out draft keys beyond runtimeBlockSize and the conv
        // taps are causal, so running the unused tail rows is pure overhead.
        const int blockSize = dflashRuntimeBlockSize;
        const int slots = dflashRuntimeBlockSize - 1;
        std::vector<float> tokenValues(blockSize, (float) dflashMaskTokenId);
        tokenValues[0] = (float) anchorToken;
        Data blockIds(DataType::FLOAT32, {1, blockSize}, tokenValues);
        std::string embName = "model.language_model.embed_tokens.weight";
        if (weight.weight.find(embName) == weight.weight.end()) {
            embName = "model.embed_tokens.weight";
        }
        Data &targetEmbed = weight[embName];
        if (!targetEmbed.multiDeviceData) {
            targetEmbed.ToDevice(DataDevice::CUDA, {device}, true);
        }
        std::vector<float> positionValues(blockSize);
        for (int i = 0; i < blockSize; i++) {
            positionValues[i] = (float) (session.committedTokens + i);
        }
        if (!tp) {
            if ((int) session.draftKeyValues.size() != dflashLayers) {
                return false;
            }
        } else {
            if ((int) session.draftKeyValues.size() != dflashLayers ||
                (int) session.draftKeyValuesRank1.size() != dflashLayers) {
                return false;
            }
        }
        int localVocab = vocab_size;
        if (tp) {
            Data &lmRoot = weight["lm_head.weight"];
            if (lmRoot.multiDeviceData) {
                localVocab = lmRoot.multiDeviceDatas.at(device)->dims[0];
            }
        }
        std::vector<Data> rankHidden(tpSize);
        std::vector<Data> rankSlotHidden(tpSize);
        std::vector<Data> rankFullGather(tpSize);
        std::vector<Data> rankResultLogits(tpSize);
        auto runRank = [&](int rank, int dev) {
            FastllmCudaSetDevice(dev);
            Data &hidden = rankHidden[rank];
            if (rank == 0) {
                Data embedded;
                Embedding(blockIds, targetEmbed, embedded);
                if (embedded.dataType != DataType::FLOAT16) {
                    ToDataType(embedded, DataType::FLOAT16);
                }
                if (embedded.dataDevice != DataDevice::CUDA) {
                    embedded.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                RMSNorm(embedded,
                        *GetMuseWeightForDevice("__muse_embed_norm.weight", dev),
                        rms_norm_eps, hidden);
                if (hidden.dataType != DataType::FLOAT16) {
                    ToDataType(hidden, DataType::FLOAT16);
                }
                if (hidden.dataDevice != DataDevice::CUDA) {
                    hidden.ToDevice(DataDevice::CUDA, {dev}, true);
                }
            } else {
                MusePrepareCudaData(hidden, DataType::FLOAT16,
                                    {1, blockSize, hidden_size}, dev);
            }
            if (tp) {
                FastllmNcclBroadcast(hidden.cudaData,
                                     blockSize * hidden_size,
                                     (int) DataType::FLOAT16,
                                     museTpDevices[0], dev);
            }
            Data positions(DataType::FLOAT32, {1, blockSize}, positionValues);
            positions.ToDevice(DataDevice::CUDA, {dev}, true);
            for (int layer = 0; layer < dflashLayers; layer++) {
                const std::string prefix =
                    "dflash.layers." + std::to_string(layer) + ".";
                Data emptyBias;
                Data normed;
                RMSNorm(hidden,
                        *GetMuseWeightForDevice(prefix + "input_layernorm.weight", dev),
                        dflashRmsNormEps, normed);
                if (normed.dataType != DataType::FLOAT16) {
                    ToDataType(normed, DataType::FLOAT16);
                }
                if (normed.dataDevice != DataDevice::CUDA) {
                    normed.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                Data attentionDynamic;
                Linear(normed,
                       *GetMuseWeightForDevice(
                           prefix + "attention_conv.kernel_projection.weight", dev),
                       emptyBias, attentionDynamic);
                if (attentionDynamic.dataType != DataType::FLOAT16) {
                    ToDataType(attentionDynamic, DataType::FLOAT16);
                }
                if (attentionDynamic.dataDevice != DataDevice::CUDA) {
                    attentionDynamic.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                Data attentionConv;
                MusePrepareCudaData(attentionConv, DataType::FLOAT16,
                                    normed.dims, dev);
                Data &attentionBase =
                    *GetMuseWeightForDevice(prefix + "attention_conv.base_kernel", dev);
                if (!FastllmCudaMuseDFlashConv(
                        normed, attentionDynamic, attentionBase, 0,
                        blockSize, hidden_size, dflashConvGroupSize,
                        dflashConvKernelSize, attentionConv)) {
                    return false;
                }
                Data query, key, value;
                Linear(attentionConv,
                       *GetMuseWeightForDevice(prefix + "self_attn.q_proj.weight", dev),
                       emptyBias, query);
                Linear(attentionConv,
                       *GetMuseWeightForDevice(prefix + "self_attn.k_proj.weight", dev),
                       emptyBias, key);
                Linear(attentionConv,
                       *GetMuseWeightForDevice(prefix + "self_attn.v_proj.weight", dev),
                       emptyBias, value);
                query.Reshape({1, blockSize, localHeads, dflashHeadDim});
                key.Reshape({1, blockSize, localKvHeads, dflashHeadDim});
                value.Reshape({1, blockSize, localKvHeads, dflashHeadDim});
                Data queryNormed, keyNormed;
                RMSNorm(query,
                        *GetMuseWeightForDevice(prefix + "self_attn.q_norm.weight", dev),
                        dflashRmsNormEps, queryNormed);
                RMSNorm(key,
                        *GetMuseWeightForDevice(prefix + "self_attn.k_norm.weight", dev),
                        dflashRmsNormEps, keyNormed);
                for (Data *d : {&queryNormed, &keyNormed}) {
                    if (d->dataType != DataType::FLOAT16) ToDataType(*d, DataType::FLOAT16);
                    if (d->dataDevice != DataDevice::CUDA) d->ToDevice(DataDevice::CUDA, {dev}, true);
                }
                Data &ropeInvFreq = dflashRopeInvFreq.multiDeviceData
                                        ? *dflashRopeInvFreq.multiDeviceDatas.at(dev)
                                        : dflashRopeInvFreq;
                if (!FastllmCudaDFlashApplyRope(queryNormed, positions, ropeInvFreq) ||
                    !FastllmCudaDFlashApplyRope(keyNormed, positions, ropeInvFreq)) {
                    return false;
                }
                for (Data *d : {&queryNormed, &keyNormed, &value}) {
                    if (d->dataType != DataType::FLOAT16) ToDataType(*d, DataType::FLOAT16);
                }
                PermuteSelf(queryNormed, {0, 2, 1, 3});
                PermuteSelf(keyNormed, {0, 2, 1, 3});
                PermuteSelf(value, {0, 2, 1, 3});
                queryNormed.Reshape({localHeads, blockSize, dflashHeadDim});
                keyNormed.Reshape({localKvHeads, blockSize, dflashHeadDim});
                value.Reshape({localKvHeads, blockSize, dflashHeadDim});
                auto &rankKVs = session.DraftKeyValues(rank);
                Data &keyCache = rankKVs[layer].first;
                Data &valueCache = rankKVs[layer].second;
                if (keyCache.dims.size() != 3 || valueCache.dims.size() != 3) {
                    return false;
                }
                int oldTokens = keyCache.dims[1];
                MuseEnsureDraftCache(keyCache, localKvHeads, dflashHeadDim,
                                     blockSize, 256, dev);
                MuseEnsureDraftCache(valueCache, localKvHeads, dflashHeadDim,
                                     blockSize, 256, dev);
                CatDirect(keyCache, keyNormed, 1);
                CatDirect(valueCache, value, 1);
                Data attentionHeads;
                MusePrepareCudaData(attentionHeads, DataType::FLOAT16,
                                    {localHeads, blockSize, dflashHeadDim}, dev);
                bool attentionOk = FastllmCudaDFlashAttention(
                    queryNormed, keyCache, valueCache, attentionHeads,
                    localHeads / localKvHeads,
                    1.0f / sqrtf((float) dflashHeadDim),
                    dflashRuntimeBlockSize, dflashSlidingWindow);
                keyCache.Resize({localKvHeads, oldTokens, dflashHeadDim});
                valueCache.Resize({localKvHeads, oldTokens, dflashHeadDim});
                if (!attentionOk) {
                    return false;
                }
                PermuteSelf(attentionHeads, {1, 0, 2});
                attentionHeads.Reshape({1, blockSize, localHeads * dflashHeadDim});
                Data attentionOutput;
                Linear(attentionHeads,
                       *GetMuseWeightForDevice(prefix + "self_attn.o_proj.weight", dev),
                       emptyBias, attentionOutput);
                if (attentionOutput.dataType != DataType::FLOAT16) {
                    ToDataType(attentionOutput, DataType::FLOAT16);
                }
                if (attentionOutput.dataDevice != DataDevice::CUDA) {
                    attentionOutput.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                if (tp) {
                    FastllmCudaSetDevice(dev);
                    FastllmNcclAllReduce(attentionOutput.cudaData,
                                         attentionOutput.cudaData,
                                         (int) attentionOutput.Count(0),
                                         (int) attentionOutput.dataType, dev);
                }
                Data attentionResidual;
                MusePrepareCudaData(attentionResidual, DataType::FLOAT16,
                                    attentionOutput.dims, dev);
                if (!FastllmCudaMuseDFlashConv(
                        attentionOutput, attentionDynamic, attentionBase, 1,
                        blockSize, hidden_size, dflashConvGroupSize,
                        dflashConvKernelSize, attentionResidual)) {
                    return false;
                }
                AddTo(hidden, attentionResidual);

                Data postNormed;
                RMSNorm(hidden,
                        *GetMuseWeightForDevice(
                            prefix + "post_attention_layernorm.weight", dev),
                        dflashRmsNormEps, postNormed);
                if (postNormed.dataType != DataType::FLOAT16) {
                    ToDataType(postNormed, DataType::FLOAT16);
                }
                if (postNormed.dataDevice != DataDevice::CUDA) {
                    postNormed.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                Data mlpDynamic;
                Linear(postNormed,
                       *GetMuseWeightForDevice(
                           prefix + "mlp_conv.kernel_projection.weight", dev),
                       emptyBias, mlpDynamic);
                if (mlpDynamic.dataType != DataType::FLOAT16) {
                    ToDataType(mlpDynamic, DataType::FLOAT16);
                }
                if (mlpDynamic.dataDevice != DataDevice::CUDA) {
                    mlpDynamic.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                Data mlpInput;
                MusePrepareCudaData(mlpInput, DataType::FLOAT16,
                                    postNormed.dims, dev);
                Data &mlpBase =
                    *GetMuseWeightForDevice(prefix + "mlp_conv.base_kernel", dev);
                if (!FastllmCudaMuseDFlashConv(
                        postNormed, mlpDynamic, mlpBase, 0,
                        blockSize, hidden_size, dflashConvGroupSize,
                        dflashConvKernelSize, mlpInput)) {
                    return false;
                }
                Data gate, up;
                Linear(mlpInput,
                       *GetMuseWeightForDevice(prefix + "mlp.gate_proj.weight", dev),
                       emptyBias, gate);
                Linear(mlpInput,
                       *GetMuseWeightForDevice(prefix + "mlp.up_proj.weight", dev),
                       emptyBias, up);
                Silu(gate, gate);
                MulTo(gate, up);
                Data mlpOutput;
                Linear(gate,
                       *GetMuseWeightForDevice(prefix + "mlp.down_proj.weight", dev),
                       emptyBias, mlpOutput);
                if (mlpOutput.dataType != DataType::FLOAT16) {
                    ToDataType(mlpOutput, DataType::FLOAT16);
                }
                if (mlpOutput.dataDevice != DataDevice::CUDA) {
                    mlpOutput.ToDevice(DataDevice::CUDA, {dev}, true);
                }
                if (tp) {
                    FastllmCudaSetDevice(dev);
                    FastllmNcclAllReduce(mlpOutput.cudaData, mlpOutput.cudaData,
                                         (int) mlpOutput.Count(0),
                                         (int) mlpOutput.dataType, dev);
                }
                Data mlpResidual;
                MusePrepareCudaData(mlpResidual, DataType::FLOAT16,
                                    mlpOutput.dims, dev);
                if (!FastllmCudaMuseDFlashConv(
                        mlpOutput, mlpDynamic, mlpBase, 1,
                        blockSize, hidden_size, dflashConvGroupSize,
                        dflashConvKernelSize, mlpResidual)) {
                    return false;
                }
                AddTo(hidden, mlpResidual);
            }
            Data finalNormed;
            RMSNorm(hidden,
                    *GetMuseWeightForDevice("dflash.norm.weight", dev),
                    dflashRmsNormEps, finalNormed);
            if (finalNormed.dataType != DataType::FLOAT16) {
                ToDataType(finalNormed, DataType::FLOAT16);
            }
            Data slotHidden;
            Split(finalNormed, 1, 1, blockSize, slotHidden);
            rankSlotHidden[rank].CopyFrom(slotHidden);
            Data logits;
            Data emptyBias;
            Linear(slotHidden,
                   *GetMuseWeightForDevice("lm_head.weight", dev),
                   emptyBias, logits);
            ToDataType(logits, DataType::FLOAT32);
            if (tp) {
                Data &full = rankFullGather[rank];
                full.dataType = DataType::FLOAT32;
                full.UpdateUnitSize();
                full.Resize({tpSize, slots, localVocab});
                full.ToDevice(DataDevice::CUDA, {dev}, false);
                full.Allocate(false);
                AssertInFastLLM(
                    FastllmNcclAllGather(logits.cudaData, full.cudaData,
                                         slots * localVocab,
                                         (int) DataType::FLOAT32, dev),
                    "Muse DFlash TP vocab gather failed.");
            } else {
                rankResultLogits[0].CopyFrom(logits);
            }
            return true;
        };

        if (tp) {
            FastllmCudaSetDevice(device);
            ForceDeviceSync();
            std::vector<int> rankOk(tpSize, 0);
            std::vector<std::exception_ptr> errors(tpSize);
            museTpWorkerGroup.Run(museTpDevices, [&](int r) {
                const int dev = museTpDevices[r];
                MuseScopedThreadExecutor scopedExecutor(dev);
                FastllmCudaSetDevice(dev);
                rankOk[r] = runRank(r, dev) ? 1 : 0;
                FastllmCudaSetDevice(dev);
                ForceDeviceSync();
            }, errors);
            for (auto &error : errors) {
                if (error) std::rethrow_exception(error);
            }
            for (int r = 0; r < tpSize; r++) {
                if (!rankOk[r]) return false;
            }
        } else {
            if (!runRank(0, device)) return false;
        }
        FastllmCudaSetDevice(device);
        Data fullLogits;
        if (tp) {
            fullLogits.CopyFrom(rankFullGather[0]);
            PermuteSelf(fullLogits, {1, 0, 2});
            fullLogits.Reshape({slots, tpSize * localVocab});
        } else {
            fullLogits.CopyFrom(rankResultLogits[0]);
            fullLogits.Reshape({slots, vocab_size});
        }
        bool usedFastTopK = false;
        std::vector<FastllmCudaTopKCandidate> fastCandidates;
        Data candidateTopK;
        const bool disableFastTopK = []() {
            const char *value = std::getenv("FASTLLM_MUSE_DFLASH_OLD_TOPK");
            return value != nullptr && value[0] != '\0' && std::string(value) != "0";
        }();
        if (!disableFastTopK && fullLogits.dataDevice == DataDevice::CUDA &&
            fullLogits.dataType == DataType::FLOAT32 &&
            fullLogits.cudaData != nullptr && slots <= 64) {
            const int topkDevice = fullLogits.dataDeviceIds.empty()
                                       ? FastllmCudaGetDevice()
                                       : fullLogits.dataDeviceIds[0];
            FastllmCudaSetDevice(topkDevice);
            struct TopKWorkspace {
                Data scratch;
                Data selected;
            };
            static thread_local std::map<int, TopKWorkspace> workspaces;
            TopKWorkspace &ws = workspaces[topkDevice];
            const size_t bytes =
                FastllmCudaLogitsTopKWorkspaceBytes(slots, vocab_size);
            if (bytes > 0 && (bytes + 3) / 4 <= (size_t) INT_MAX) {
                auto allocate = [&](Data &data, int count) {
                    if (data.dataType != DataType::INT32 ||
                        data.Count(0) < (uint64_t) count) {
                        data.dataType = DataType::INT32;
                        data.UpdateUnitSize();
                        data.Resize({count});
                    }
                    data.ToDevice(DataDevice::CUDA, {topkDevice}, false);
                    data.Allocate(false);
                };
                allocate(ws.scratch, (int) ((bytes + 3) / 4));
                allocate(ws.selected,
                         slots * FastllmCudaLogitsTopKCapacity *
                         (int) (sizeof(FastllmCudaTopKCandidate) / sizeof(int)));
                std::vector<FastllmCudaTopKRow> rows(slots);
                for (int i = 0; i < slots; i++) {
                    rows[i].logits = (const float *) fullLogits.cudaData +
                                     (size_t) i * vocab_size;
                    rows[i].inverseTemperature = 1.0f;
                }
                if (ws.scratch.cudaData != nullptr &&
                    ws.selected.cudaData != nullptr &&
                    FastllmCudaLogitsTopK(
                        rows.data(), slots, vocab_size,
                        (FastllmCudaTopKCandidate *) ws.selected.cudaData,
                        ws.scratch.cudaData, bytes)) {
                    FastllmCudaSyncCurrentThreadStream();
                    fastCandidates.resize(
                        (size_t) slots * FastllmCudaLogitsTopKCapacity);
                    FastllmCudaCopyFromDeviceToHost(
                        fastCandidates.data(), ws.selected.cudaData,
                        fastCandidates.size() *
                            sizeof(FastllmCudaTopKCandidate));
                    usedFastTopK = true;
                }
            }
        }
        if (!usedFastTopK) {
            TopK(fullLogits, candidateTopK, dflashSelectorTopK);
            candidateTopK.ToDevice(DataDevice::CPU);
            if (candidateTopK.cpuData == nullptr) {
                return false;
            }
        }
        Data selectorHidden;
        Linear(rankSlotHidden[0],
               DFlashWeight("dflash.candidate_selector.hidden_projection.weight"),
               *GetEmptyData(), selectorHidden);
        ToDataType(selectorHidden, DataType::FLOAT32);
        selectorHidden.Reshape({slots, dflashSelectorRank});
        selectorHidden.ToDevice(DataDevice::CPU);
        if (selectorHidden.cpuData == nullptr) {
            return false;
        }
        Data &predecessor =
            DFlashWeight("dflash.candidate_selector.predecessor_codebook");
        Data &successor =
            DFlashWeight("dflash.candidate_selector.successor_codebook");
        predecessor.ToDevice(DataDevice::CPU);
        successor.ToDevice(DataDevice::CPU);
        AssertInFastLLM(
            predecessor.dims.size() == 2 && successor.dims.size() == 2 &&
            predecessor.dims[1] == dflashSelectorRank &&
            successor.dims[1] == dflashSelectorRank &&
            (predecessor.dataType == DataType::BFLOAT16 ||
             predecessor.dataType == DataType::FLOAT32) &&
            (successor.dataType == DataType::BFLOAT16 ||
             successor.dataType == DataType::FLOAT32),
            "DFlash selector codebook shape or dtype mismatch.");
        auto codebookValue = [&](const Data &table, int token, int rank) {
            const size_t index = (size_t) token * dflashSelectorRank + rank;
            if (table.dataType == DataType::BFLOAT16) {
                return BFloat16BitsToFloat32(((const uint16_t*) table.cpuData)[index]);
            }
            return ((const float*) table.cpuData)[index];
        };
        const float *candidateTopKPtr =
            usedFastTopK ? nullptr : (const float *) candidateTopK.cpuData;
        const float *selectorPtr = (const float *) selectorHidden.cpuData;
        draftTokens.clear();
        candidateIds.clear();
        candidateProbs.clear();
        const bool greedy = generationConfig.IsSimpleGreedy();
        const float temperature = std::max(generationConfig.temperature, 1.0e-5f);
        float confidenceThreshold = 0.7f;
        if (const char *thresholdEnv = std::getenv("FASTLLM_DFLASH_CONF_THRESHOLD")) {
            confidenceThreshold = std::max(0.0f, (float) atof(thresholdEnv));
        }
        int previousToken = anchorToken;
        std::vector<float> predecessorHidden(dflashSelectorRank);
        for (int position = 0; position < slots; position++) {
            AssertInFastLLM(previousToken >= 0 && previousToken < predecessor.dims[0],
                            "DFlash selector predecessor id is out of range.");
            const float *positionHidden =
                selectorPtr + (size_t) position * dflashSelectorRank;
            for (int rank = 0; rank < dflashSelectorRank; rank++) {
                predecessorHidden[rank] =
                    codebookValue(predecessor, previousToken, rank) *
                    positionHidden[rank];
            }
            std::vector<float> scores(dflashSelectorTopK);
            for (int candidate = 0; candidate < dflashSelectorTopK; candidate++) {
                int candidateToken;
                float score;
                if (usedFastTopK) {
                    const FastllmCudaTopKCandidate &value =
                        fastCandidates[(size_t) position *
                                           FastllmCudaLogitsTopKCapacity +
                                       candidate];
                    candidateToken = value.token;
                    score = value.score;
                } else {
                    const size_t topKOffset =
                        ((size_t) position * dflashSelectorTopK + candidate) * 2;
                    candidateToken =
                        (int) (candidateTopKPtr[topKOffset] + 1.0e-3f);
                    score = candidateTopKPtr[topKOffset + 1];
                }
                if (!std::isfinite(score) || candidateToken < 0 ||
                    candidateToken >= successor.dims[0]) {
                    return false;
                }
                scores[candidate] = score;
                candidateIds.push_back(candidateToken);
            }
            if (successor.dataType == DataType::BFLOAT16) {
                MuseDFlashBf16Scores(
                    (const uint16_t *) successor.cpuData,
                    candidateIds.data() + (size_t) position * dflashSelectorTopK,
                    predecessorHidden.data(), scores.data(),
                    dflashSelectorRank, dflashSelectorTopK);
            } else {
                for (int candidate = 0; candidate < dflashSelectorTopK; candidate++) {
                    const int candidateToken =
                        candidateIds[(size_t) position * dflashSelectorTopK + candidate];
                    float sum = scores[candidate];
                    for (int rank = 0; rank < dflashSelectorRank; rank++) {
                        sum += predecessorHidden[rank] *
                            codebookValue(successor, candidateToken, rank);
                    }
                    scores[candidate] = sum;
                }
            }
            for (float score : scores) {
                if (!std::isfinite(score)) {
                    return false;
                }
            }
            int bestCandidate = 0;
            for (int candidate = 1; candidate < dflashSelectorTopK; candidate++) {
                if (scores[candidate] > scores[bestCandidate]) {
                    bestCandidate = candidate;
                }
            }
            std::vector<float> probabilities(dflashSelectorTopK, 0.0f);
            int selectedCandidate = bestCandidate;
            float maxScaled = -std::numeric_limits<float>::infinity();
            for (float score : scores) {
                maxScaled = std::max(maxScaled, score / temperature);
            }
            float sum = 0.0f;
            for (int candidate = 0; candidate < dflashSelectorTopK; candidate++) {
                probabilities[candidate] =
                    expf(scores[candidate] / temperature - maxScaled);
                sum += probabilities[candidate];
            }
            AssertInFastLLM(std::isfinite(sum) && sum > 0.0f,
                            "DFlash selector probability is invalid.");
            const float invSum = 1.0f / sum;
            for (float &p : probabilities) p *= invSum;
            if (!greedy) {
                const float uniform = MuseDFlashSelectorUniform();
                float cumulative = 0.0f;
                selectedCandidate = dflashSelectorTopK - 1;
                for (int candidate = 0; candidate < dflashSelectorTopK; candidate++) {
                    cumulative += probabilities[candidate];
                    if (uniform < cumulative) {
                        selectedCandidate = candidate;
                        break;
                    }
                }
            }
            if (greedy) {
                float confidence = probabilities[bestCandidate];
                if (confidenceThreshold > 0.0f && position > 0 &&
                    confidence < confidenceThreshold) {
                    candidateIds.resize((size_t) position * dflashSelectorTopK);
                    break;
                }
            }
            candidateProbs.insert(candidateProbs.end(),
                                  probabilities.begin(), probabilities.end());
            const int bestToken =
                candidateIds[(size_t) position * dflashSelectorTopK + selectedCandidate];
            draftTokens.push_back(bestToken);
            previousToken = bestToken;
        }
        return true;
#else
        (void) device; (void) session; (void) anchorToken;
        (void) generationConfig; (void) draftTokens;
        (void) candidateIds; (void) candidateProbs;
        return false;
#endif
    }

    namespace {
    static std::string MuseTpTrim(const std::string &value) {
        int l = 0, r = (int) value.size();
        while (l < r && std::isspace((unsigned char) value[l])) l++;
        while (r > l && std::isspace((unsigned char) value[r - 1])) r--;
        return value.substr(l, r - l);
    }

    static bool MuseTpDisabledSpec(const std::string &value) {
        std::string v = MuseTpTrim(value);
        std::transform(v.begin(), v.end(), v.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        return v.empty() || v == "false" || v == "off" || v == "none" || v == "disable";
    }

    static bool MuseTpAppendSpec(const std::string &spec, const std::string &type,
                                 int defaultRatio, std::vector<int> &devices,
                                 std::map<int, int> &ratios) {
        std::map<int, int> parsedRatios;
        std::string parse = spec;
        std::string lower = parse;
        std::transform(lower.begin(), lower.end(), lower.begin(),
                       [](unsigned char c) { return (char) std::tolower(c); });
        if (!StartWith(lower, "cuda") && !StartWith(lower, "multicuda")) {
            parse = "cuda:" + parse;
        }
        std::vector<int> parsed = ParseDeviceIds(parse, type, parsedRatios);
        if (parsed.empty() && lower == "cuda") parsed.push_back(0);
        if (parsed.empty() && lower == "multicuda") parsed.push_back(0);
        for (int device : parsed) {
            if (device < 0) continue;
            int ratio = defaultRatio;
            auto it = parsedRatios.find(device);
            if (it != parsedRatios.end() && it->second > 0) ratio = it->second;
            if (ratio <= 0) ratio = 1;
            if (std::find(devices.begin(), devices.end(), device) == devices.end()) {
                devices.push_back(device);
            }
            ratios[device] += ratio;
        }
        return !parsed.empty();
    }

    static void MuseCompactLocalCachePair(Data &pastKey, Data &pastValue,
                                          int retainedTokens, int unitLen) {
        if (pastKey.dims.size() < 2) return;
        int compactThreshold = retainedTokens + unitLen;
        int cachedTokens = pastKey.dims[1];
        if (cachedTokens <= compactThreshold) return;
        int start = cachedTokens - retainedTokens;
        Data compactKey, compactValue;
        Split(pastKey, 1, start, cachedTokens, compactKey);
        Split(pastValue, 1, start, cachedTokens, compactValue);
        pastKey.CopyFrom(compactKey);
        pastValue.CopyFrom(compactValue);
        std::vector<int> keyCapacity = pastKey.dims;
        std::vector<int> valueCapacity = pastValue.dims;
        keyCapacity[1] = retainedTokens + unitLen;
        valueCapacity[1] = retainedTokens + unitLen;
        pastKey.Expansion(keyCapacity);
        pastValue.Expansion(valueCapacity);
        pastKey.SetKVCache();
        pastValue.SetKVCache();
    }

    static Data *MuseEnsureTpLocalCache(Data &root, int device, DataType dataType) {
        root.multiDeviceData = true;
        root.isKVCache = true;
        root.dataDevice = DataDevice::CUDA;
        auto &local = root.multiDeviceDatas[device];
        if (local == nullptr) {
            local = new Data(dataType);
            local->SetKVCache();
            local->cacheUid = root.cacheUid;
            local->dataDevice = DataDevice::CUDA;
            local->dataDeviceIds = {device};
        } else if (local->dataType != dataType && local->dims.empty()) {
            local->dataType = dataType;
            local->UpdateUnitSize();
        }
        return local;
    }

    static void MuseSyncTpRootCache(Data &root, const std::vector<int> &devices,
                                    int globalKvHeads, int headDim) {
        if (devices.empty()) return;
        Data *local = nullptr;
        for (int device : devices) {
            auto it = root.multiDeviceDatas.find(device);
            if (it != root.multiDeviceDatas.end() && it->second != nullptr &&
                it->second->dims.size() >= 2) {
                local = it->second;
                break;
            }
        }
        if (local == nullptr) return;
        int length = local->dims[1];
        int capacity = local->expansionDims.size() >= 2 ? local->expansionDims[1] : length;
        root.multiDeviceData = true;
        root.dataType = local->dataType;
        root.UpdateUnitSize();
        root.isKVCache = true;
        root.dataDevice = DataDevice::CUDA;
        root.dataDeviceIds = devices;
        root.cudaData = nullptr;
        root.cpuData = nullptr;
        root.tpLayout = TP_LAYOUT_SHARDED;
        root.tpAxis = 0;
        root.dims = {globalKvHeads, length, headDim};
        root.expansionDims = {globalKvHeads, capacity, headDim};
        root.tpGlobalDims = root.dims;
        root.tpRanges.clear();
        for (int device : devices) {
            root.tpRanges[device].push_back({0, globalKvHeads / (int) devices.size()});
        }
    }

    static void MuseResizeTpCache(Data &root, int desiredLen) {
        if (root.multiDeviceData) {
            for (auto &entry : root.multiDeviceDatas) {
                Data *local = entry.second;
                if (local != nullptr && local->dims.size() >= 2 &&
                    local->dims[1] > desiredLen) {
                    local->Resize({local->dims[0], desiredLen, local->dims[2]});
                }
            }
            if (root.dims.size() >= 2 && root.dims[1] > desiredLen) {
                root.dims[1] = desiredLen;
            }
        } else if (root.dims.size() >= 2 && root.dims[1] > desiredLen) {
            root.Resize({root.dims[0], desiredLen, root.dims[2]});
        }
    }
    } // namespace

    bool MuseGlimmerModel::MuseGetTpDevices(std::vector<int> &devices,
                                            std::map<int, int> &ratios) const {
        devices.clear();
        ratios.clear();
        const char *env = std::getenv("FASTLLM_TP");
        if (env != nullptr && !MuseTpDisabledSpec(env)) {
            std::string spec = MuseTpTrim(env);
            std::string lower = spec;
            std::transform(lower.begin(), lower.end(), lower.begin(),
                           [](unsigned char c) { return (char) std::tolower(c); });
            std::string type = StartWith(lower, "multicuda") ? "multicuda" : "cuda";
            MuseTpAppendSpec(spec, type, 1, devices, ratios);
        }
        if (devices.empty()) {
            for (const auto &entry : this->deviceMap) {
                std::string lower = entry.first;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return (char) std::tolower(c); });
                if (StartWith(lower, "multicuda")) {
                    MuseTpAppendSpec(entry.first, "multicuda", entry.second, devices, ratios);
                }
            }
        }
        if (devices.empty()) {
            for (const auto &entry : this->deviceMap) {
                std::string lower = entry.first;
                std::transform(lower.begin(), lower.end(), lower.begin(),
                               [](unsigned char c) { return (char) std::tolower(c); });
                if (StartWith(lower, "cuda")) {
                    MuseTpAppendSpec(entry.first, "cuda", entry.second, devices, ratios);
                }
            }
        }
        std::vector<int> unique;
        std::set<int> seen;
        for (int device : devices) {
            if (device >= 0 && seen.insert(device).second) {
                unique.push_back(device);
                if (ratios.find(device) == ratios.end() || ratios[device] <= 0) {
                    ratios[device] = 1;
                }
            }
        }
        devices.swap(unique);
        return devices.size() > 1;
    }

    Data *MuseGlimmerModel::GetMuseWeightForDevice(const std::string &name, int device) {
        auto it = this->weight.weight.find(name);
        AssertInFastLLM(it != this->weight.weight.end(), "Muse weight is missing: " + name);
        Data &w = it->second;
        if (w.multiDeviceData) {
            auto local = w.multiDeviceDatas.find(device);
            AssertInFastLLM(local != w.multiDeviceDatas.end() && local->second != nullptr,
                            "Muse TP local weight is missing: " + name);
            return local->second;
        }
        return &w;
    }

    void MuseGlimmerModel::ReplicateMuseWeight(Data &data, const std::vector<int> &devices) {
#ifdef USE_CUDA
        if (data.dims.empty()) return;
        if (data.dataDevice != DataDevice::CPU) {
            data.ToDevice(DataDevice::CPU, true);
        }
        data.multiDeviceData = true;
        for (int device : devices) {
            Data *&local = data.multiDeviceDatas[device];
            bool needsCopy = local == nullptr || local->dims != data.dims ||
                             local->dataType != data.dataType ||
                             local->dataDevice != DataDevice::CUDA ||
                             local->cudaData == nullptr ||
                             local->dataDeviceIds.size() != 1 ||
                             local->dataDeviceIds[0] != device ||
                             GetPointerDeviceId(local->cudaData) != device;
            if (!needsCopy) continue;
            if (local == nullptr) local = new Data();
            else if (local->cudaData != nullptr || local->cpuData != nullptr) local->FreeSpace();
            local->CopyFrom(data);
            local->ToDevice(DataDevice::CUDA, {device}, true);
            local->dataDeviceIds = {device};
        }
#else
        (void) data; (void) devices;
#endif
    }

    void MuseGlimmerModel::EnsureMuseTpRopeTables(const std::vector<int> &devices) {
        for (auto &entry : ropeTables) {
            ReplicateMuseWeight(entry.second.first, devices);
            ReplicateMuseWeight(entry.second.second, devices);
        }
    }

    void MuseGlimmerModel::PrepareMuseTp() {
#ifdef USE_CUDA
        if (museTpPrepared) return;
        const std::vector<int> devices = museTpDevices;
        const std::map<int, int> ratios = museTpRatios;
        AssertInFastLLM(devices.size() == 2,
                        "Muse-Glimmer tensor parallel currently supports exactly two CUDA devices.");
        FastllmInitNccl(devices);
        std::string layerPrefix = "model.language_model.layers.";
        if (weight.weight.find(layerPrefix + "0.input_layernorm.weight") == weight.weight.end()) {
            layerPrefix = "model.layers.";
        }
        std::string normName = "model.language_model.norm.weight";
        if (weight.weight.find(normName) == weight.weight.end()) {
            normName = "model.norm.weight";
        }
        auto replicate = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            if (it != weight.weight.end() && !it->second.dims.empty()) {
                ReplicateMuseWeight(it->second, devices);
            }
        };
        replicate("__muse_embed_norm.weight");
        replicate("__muse_qk_norm.weight");
        replicate(normName);
        for (int i = 0; i < block_cnt; i++) {
            const std::string pre = layerPrefix + std::to_string(i);
            for (const std::string &suffix : {
                     ".input_layernorm.weight",
                     ".post_attention_layernorm.weight",
                     ".pre_feedforward_layernorm.weight",
                     ".post_feedforward_layernorm.weight"}) {
                replicate(pre + suffix);
            }
        }
        auto splitRows = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            AssertInFastLLM(it != weight.weight.end() && !it->second.dims.empty(),
                            "Muse TP missing weight: " + name);
            Data &w = it->second;
            if (w.multiDeviceData) return;
            Data emptyBias;
            std::vector<int> devCopy = devices;
            DivisionScheme scheme = BuildMultiCudaRowSplitScheme(w, devCopy, const_cast<std::map<int,int>&>(ratios));
            AssertInFastLLM(SplitMultiCudaWeight(w, emptyBias, devCopy, scheme, 0),
                            "Muse TP failed to split row weight: " + name);
        };
        auto splitColumns = [&](const std::string &name) {
            auto it = weight.weight.find(name);
            AssertInFastLLM(it != weight.weight.end() && !it->second.dims.empty(),
                            "Muse TP missing weight: " + name);
            Data &w = it->second;
            if (w.multiDeviceData) return;
            Data emptyBias;
            std::vector<int> devCopy = devices;
            DivisionScheme scheme = BuildMultiCudaColumnSplitScheme(w, devCopy, const_cast<std::map<int,int>&>(ratios));
            AssertInFastLLM(SplitMultiCudaWeight(w, emptyBias, devCopy, scheme, 1),
                            "Muse TP failed to split column weight: " + name);
        };
        splitRows("lm_head.weight");
        for (int i = 0; i < block_cnt; i++) {
            const std::string pre = layerPrefix + std::to_string(i);
            splitRows(pre + ".self_attn.q_proj.weight");
            splitRows(pre + ".self_attn.k_proj.weight");
            splitRows(pre + ".self_attn.v_proj.weight");
            splitRows(pre + ".self_attn.gate_proj.weight");
            splitRows(pre + ".mlp.gate_proj.weight");
            splitRows(pre + ".mlp.up_proj.weight");
            splitColumns(pre + ".self_attn.o_proj.weight");
            splitColumns(pre + ".mlp.down_proj.weight");
        }
        museTpPrepared = true;
#else
        ErrorInFastLLM("Muse-Glimmer TP requires CUDA.");
#endif
    }

    void MuseGlimmerModel::RunMuseTpRank(
            int rank, const std::vector<int> &devices,
            const Data &inputIds, const Data &attentionMask,
            const Data &positionIds,
            const std::vector<float> &positionValues,
            std::vector<std::pair<Data*, Data*> > &localPastKeyValues,
            Data &hiddenStates,
            DFlashForwardOptions *options,
            DFlashForwardResult *result) {
#ifdef USE_CUDA
        const int device = devices[rank];
        const int tpSize = (int) devices.size();
        const int localQHeads = num_attention_heads / tpSize;
        const int localKVHeads = num_key_value_heads / tpSize;
        MuseScopedThreadExecutor scopedExecutor(device);
        FastllmCudaSetDevice(device);
        std::string embName = "model.language_model.embed_tokens.weight";
        if (weight.weight.find(embName) == weight.weight.end()) {
            embName = "model.embed_tokens.weight";
        }
        std::string layerPrefix = "model.language_model.layers.";
        if (weight.weight.find(layerPrefix + "0.input_layernorm.weight") == weight.weight.end()) {
            layerPrefix = "model.layers.";
        }
        int bsz = inputIds.dims[0];
        int seqlen = inputIds.dims[1];
        if (rank == 0) {
            Data localInputIds(inputIds);
            if (localInputIds.dataDevice != DataDevice::CPU) {
                localInputIds.ToDevice(DataDevice::CPU, true);
            }
            Embedding(localInputIds, *GetMuseWeightForDevice(embName, device), hiddenStates);
            if (hiddenStates.dataType != DataType::FLOAT16) {
                ToDataType(hiddenStates, DataType::FLOAT16);
            }
            Data embedNormed;
            RMSNorm(hiddenStates, *GetMuseWeightForDevice("__muse_embed_norm.weight", device),
                    rms_norm_eps, embedNormed);
            hiddenStates.CopyFrom(embedNormed);
        } else {
            MusePrepareCudaData(hiddenStates, DataType::FLOAT16,
                                {bsz, seqlen, hidden_size}, device);
        }
        if (devices.size() > 1) {
            FastllmCudaSetDevice(device);
            FastllmNcclBroadcast(hiddenStates.cudaData,
                                 (int) hiddenStates.Count(0),
                                 (int) DataType::FLOAT16,
                                 devices[0], device);
        }
        Data localPositionIds(positionIds);
        if (localPositionIds.dataDevice != DataDevice::CPU) {
            localPositionIds.ToDevice(DataDevice::CPU, true);
        }
        if (localPositionIds.dataType != DataType::FLOAT32) {
            ToDataType(localPositionIds, DataType::FLOAT32);
            localPositionIds.ToDevice(DataDevice::CPU);
        }
        Data localAttentionMask(attentionMask);
        if (localAttentionMask.dims.size() > 0 &&
            localAttentionMask.dataDevice != DataDevice::CPU) {
            localAttentionMask.ToDevice(DataDevice::CPU, true);
        }
        Data emptyBias;
        Data attenInput, q, k, v, gate, qkv, attenOutput, w1, w2, w3;
        Data slidingMask, fullMask;
        int slidingMaskPastLen = -1;
        bool slidingMaskBuilt = false;
        std::vector<int> layerToCapture;
        if (options != nullptr && options->capture && result != nullptr && rank == 0) {
            layerToCapture.assign(block_cnt, -1);
            result->captured.clear();
            result->captured.resize(dflashTargetLayerIds.size());
            result->capturedRows = 0;
            result->capturedPositions.clear();
            result->rows = seqlen;
            for (int idx = 0; idx < (int) dflashTargetLayerIds.size(); idx++) {
                int layer = dflashTargetLayerIds[idx];
                if (layer >= 0 && layer < block_cnt) layerToCapture[layer] = idx;
            }
        }
        for (int i = 0; i < block_cnt; i++) {
            bool isSliding = (layer_types[i] == 0);
            bool useRope = layer_rope_theta[i] > 0.0f;
            float theta = layer_rope_theta[i];
            const std::string pre = layerPrefix + std::to_string(i);
            Data &normW = *GetMuseWeightForDevice(pre + ".input_layernorm.weight", device);
            RMSNorm(hiddenStates, normW, rms_norm_eps, attenInput);
            bsz = attenInput.dims[0];
            seqlen = attenInput.dims[1];
            Data &qW = *GetMuseWeightForDevice(pre + ".self_attn.q_proj.weight", device);
            Data &kW = *GetMuseWeightForDevice(pre + ".self_attn.k_proj.weight", device);
            Data &vW = *GetMuseWeightForDevice(pre + ".self_attn.v_proj.weight", device);
            Data &gateW = *GetMuseWeightForDevice(pre + ".self_attn.gate_proj.weight", device);
            bool fusedQkvGate = false;
#ifdef USE_CUDA
            {
                const Data *weights[4] = { &qW, &kW, &vW, &gateW };
                Data *outputs[4] = { &q, &k, &v, &gate };
                fusedQkvGate = FastllmCudaInt4GroupG256W8A8MultiLinear(
                    attenInput, weights, outputs, 4);
            }
#endif
            if (!fusedQkvGate) {
                Linear(attenInput, qW, emptyBias, q);
                Linear(attenInput, kW, emptyBias, k);
                Linear(attenInput, vW, emptyBias, v);
                Linear(attenInput, gateW, emptyBias, gate);
            }
            q.Reshape({bsz, seqlen, localQHeads, head_dim});
            k.Reshape({bsz, seqlen, localKVHeads, head_dim});
            v.Reshape({bsz, seqlen, localKVHeads, head_dim});
            Data qkNorm = *GetMuseWeightForDevice("__muse_qk_norm.weight", device);
            {
                Data qNormed, kNormed;
                RMSNorm(q, qkNorm, rms_norm_eps, qNormed);
                RMSNorm(k, qkNorm, rms_norm_eps, kNormed);
                Mul(qNormed, qk_scale_factor, q);
                k.CopyFrom(kNormed);
            }
            if (useRope) {
                Data &sinRoot = GetRopeSinData(theta);
                Data &cosRoot = GetRopeCosData(theta);
                Data *sinData = sinRoot.multiDeviceData ? sinRoot.multiDeviceDatas.at(device) : &sinRoot;
                Data *cosData = cosRoot.multiDeviceData ? cosRoot.multiDeviceDatas.at(device) : &cosRoot;
                fastllm::LlamaRotatePosition2D(q, localPositionIds, *sinData, *cosData, head_dim);
                fastllm::LlamaRotatePosition2D(k, localPositionIds, *sinData, *cosData, head_dim);
            }
            PermuteSelf(q, {0, 2, 1, 3});
            PermuteSelf(k, {0, 2, 1, 3});
            PermuteSelf(v, {0, 2, 1, 3});
            std::vector<int> qkvSize = {-1, seqlen, head_dim};
            q.Reshape(qkvSize);
            k.Reshape(qkvSize);
            v.Reshape(qkvSize);
            Data &pastKey = *localPastKeyValues[i].first;
            Data &pastValue = *localPastKeyValues[i].second;
            pastKey.ToDevice(DataDevice::CUDA, {device}, false);
            pastValue.ToDevice(DataDevice::CUDA, {device}, false);
            int pastLen = (pastKey.dims.size() >= 2) ? pastKey.dims[1] : 0;
            int unitLen = 128;
            while ((pastKey.dims.size() == 0 && (pastKey.expansionDims.size() == 0 || k.dims[1] > pastKey.expansionDims[1]))
                || (pastKey.dims.size() > 0 && pastKey.dims[1] + k.dims[1] > pastKey.expansionDims[1])) {
                std::vector<int> newDims;
                if (pastKey.Count(0) == 0 || pastKey.dims.size() == 0) {
                    newDims = std::vector<int>{k.dims[0], ((k.dims[1] - 1) / unitLen + 1) * unitLen, k.dims[2]};
                } else {
                    newDims = pastKey.dims;
                    newDims[1] += ((k.dims[1] - 1) / unitLen + 1) * unitLen;
                }
                pastKey.Expansion(newDims);
            }
            while ((pastValue.dims.size() == 0 && (pastValue.expansionDims.size() == 0 || v.dims[1] > pastValue.expansionDims[1]))
                || (pastValue.dims.size() > 0 && pastValue.dims[1] + v.dims[1] > pastValue.expansionDims[1])) {
                std::vector<int> newDims;
                if (pastValue.Count(0) == 0 || pastValue.dims.size() == 0) {
                    newDims = std::vector<int>{v.dims[0], ((v.dims[1] - 1) / unitLen + 1) * unitLen, v.dims[2]};
                } else {
                    newDims = pastValue.dims;
                    newDims[1] += ((v.dims[1] - 1) / unitLen + 1) * unitLen;
                }
                pastValue.Expansion(newDims);
            }
            CatDirect(pastKey, k, 1);
            CatDirect(pastValue, v, 1);
            float attentionScale = 1.0f / sqrtf((float) head_dim);
            bool usedSlidingPrefill = false;
            if (isSliding && MuseSlidingPrefillEnabled() &&
                bsz == 1 && seqlen > 1 &&
                q.dataDevice == DataDevice::CUDA &&
                this->dataType == DataType::FLOAT16 &&
                attentionMask.dims.empty() &&
                (int) positionValues.size() >= seqlen) {
                int firstQueryAbs = (int) std::lround(positionValues[0]);
                int lastQueryAbs = (int) std::lround(positionValues[seqlen - 1]);
                bool contiguous = true;
                for (int t = 0; t < seqlen; t++) {
                    if ((int) std::lround(positionValues[t]) != firstQueryAbs + t) {
                        contiguous = false;
                        break;
                    }
                }
                if (contiguous) {
                    int keySlotOffset = lastQueryAbs - (pastLen + seqlen - 1);
                    FastllmCudaSetDevice(device);
                    usedSlidingPrefill = FastllmCudaMuseSlidingAttentionPrefill(
                        q, pastKey, pastValue, firstQueryAbs, keySlotOffset,
                        sliding_window, attentionScale, qkv);
                }
            }
            if (!usedSlidingPrefill) {
                Data *maskPtr = &localAttentionMask;
                bool verificationMode = options != nullptr && options->verificationMode;
                if (isSliding && (pastLen + seqlen > sliding_window || verificationMode)) {
                    if (verificationMode || !slidingMaskBuilt || slidingMaskPastLen != pastLen) {
                        BuildSlidingMask(localAttentionMask, localPositionIds, positionValues,
                                         bsz, seqlen, pastLen + seqlen, pastLen, slidingMask);
                        slidingMaskPastLen = pastLen;
                        slidingMaskBuilt = true;
                    }
                    maskPtr = &slidingMask;
                } else if (verificationMode && bsz == 1 && seqlen > 1 &&
                           localAttentionMask.dims.empty()) {
                    BuildAttentionMask(localAttentionMask, localPositionIds, positionValues,
                                       bsz, seqlen, pastLen + seqlen, pastLen,
                                       0, fullMask);
                    maskPtr = &fullMask;
                }
                Attention(q, pastKey, pastValue, *maskPtr, qkv,
                          localQHeads / localKVHeads, attentionScale, 1);
            }
            int retainedTokens = GetKVCacheRetainedTokens(i);
            if (retainedTokens >= 0 && pastKey.dims.size() > 1 &&
                !(options != nullptr && options->skipLocalCompact)) {
                MuseCompactLocalCachePair(pastKey, pastValue, retainedTokens, 128);
            }
            PermuteSelf(qkv, {1, 0, 2});
            qkv.Reshape({seqlen, bsz, -1});
            PermuteSelf(qkv, {1, 0, 2});
            SigmoidMulTo(qkv, gate);
            Data &oW = *GetMuseWeightForDevice(pre + ".self_attn.o_proj.weight", device);
            Linear(qkv, oW, emptyBias, attenOutput);
            if (devices.size() > 1) {
                FastllmCudaSetDevice(device);
                FastllmNcclAllReduce(attenOutput.cudaData, attenOutput.cudaData,
                                     (int) attenOutput.Count(0), (int) attenOutput.dataType,
                                     device);
            }
            Data &postAttnNorm = *GetMuseWeightForDevice(pre + ".post_attention_layernorm.weight", device);
            RMSNorm(attenOutput, postAttnNorm, post_norm_eps, attenOutput);
            AddTo(hiddenStates, attenOutput);

            Data &preFFNorm = *GetMuseWeightForDevice(pre + ".pre_feedforward_layernorm.weight", device);
            RMSNorm(hiddenStates, preFFNorm, rms_norm_eps, attenInput);
            Data &gateUpWG = *GetMuseWeightForDevice(pre + ".mlp.gate_proj.weight", device);
            Data &gateUpWU = *GetMuseWeightForDevice(pre + ".mlp.up_proj.weight", device);
            Data &downW = *GetMuseWeightForDevice(pre + ".mlp.down_proj.weight", device);
            bool fusedMlpGateUp = false;
#ifdef USE_CUDA
            {
                const Data *weights[2] = { &gateUpWG, &gateUpWU };
                Data *outputs[2] = { &w1, &w3 };
                fusedMlpGateUp = FastllmCudaInt4GroupG256W8A8MultiLinear(
                    attenInput, weights, outputs, 2);
            }
#endif
            if (!fusedMlpGateUp) {
                Linear(attenInput, gateUpWG, emptyBias, w1);
                Silu(w1, w1);
                Linear(attenInput, gateUpWU, emptyBias, w3);
            } else {
                Silu(w1, w1);
            }
            MulTo(w1, w3);
            Linear(w1, downW, emptyBias, w2);
            if (devices.size() > 1) {
                FastllmCudaSetDevice(device);
                FastllmNcclAllReduce(w2.cudaData, w2.cudaData,
                                     (int) w2.Count(0), (int) w2.dataType, device);
            }
            Data &postFFNorm = *GetMuseWeightForDevice(pre + ".post_feedforward_layernorm.weight", device);
            RMSNorm(w2, postFFNorm, post_norm_eps, w2);
            AddTo(hiddenStates, w2);
            if (rank == 0 && options != nullptr && options->capture && result != nullptr &&
                i < (int) layerToCapture.size() && layerToCapture[i] >= 0) {
                int maxRows = options->captureMaxRows > 0 ? options->captureMaxRows : seqlen;
                int start = std::max(0, seqlen - maxRows);
                int captureRows = seqlen - start;
                if (captureRows > 0) {
                    Data captured;
                    Split(hiddenStates, 1, start, seqlen, captured);
                    result->captured[layerToCapture[i]].CopyFrom(captured);
                    if (result->capturedRows == 0) {
                        result->capturedRows = captureRows;
                        if (bsz == 1) {
                            result->capturedPositions.assign(
                                positionValues.begin() + start,
                                positionValues.begin() + seqlen);
                        }
                    }
                }
            }
        }
#endif
    }

    std::vector<int> MuseGlimmerModel::RunForwardTp(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *retLogits,
            DFlashForwardOptions *options,
            DFlashForwardResult *result) {
#ifdef USE_CUDA
        std::vector<int> devices;
        std::map<int, int> ratios;
        AssertInFastLLM(MuseGetTpDevices(devices, ratios),
                        "Muse TP device configuration changed.");
        {
            std::lock_guard<std::mutex> lock(museTpPrepareMutex);
            if (!museTpPrepared) {
                museTpDevices = devices;
                museTpRatios = ratios;
                PrepareMuseTp();
            }
        }
        AssertInFastLLM(museTpDevices == devices,
                        "Muse TP device configuration changed after preparation.");
        AssertInFastLLM(pastKeyValues.size() == (size_t) block_cnt,
                        "Muse TP currently supports batch size 1.");
        AssertInFastLLM(this->dataType == DataType::FLOAT16,
                        "Muse TP requires FLOAT16 activations.");
        std::string layerPrefix = "model.language_model.layers.";
        if (weight.weight.find(layerPrefix + "0.input_layernorm.weight") == weight.weight.end()) {
            layerPrefix = "model.layers.";
        }
        std::string normName = "model.language_model.norm.weight";
        if (weight.weight.find(normName) == weight.weight.end()) {
            normName = "model.norm.weight";
        }
        Data posCpu(positionIds);
        posCpu.ToDevice(DataDevice::CPU);
        if (posCpu.dataType != DataType::FLOAT32) {
            ToDataType(posCpu, DataType::FLOAT32);
            posCpu.ToDevice(DataDevice::CPU);
        }
        std::vector<float> positionValues;
        {
            const float *ptr = (const float *) posCpu.cpuData;
            positionValues.assign(ptr, ptr + posCpu.Count(0));
        }
        EnsureRopeTables(posCpu);
        EnsureMuseTpRopeTables(devices);
        const int tpSize = (int) devices.size();
        const int localKVHeads = num_key_value_heads / tpSize;
        AssertInFastLLM(localKVHeads > 0 && num_attention_heads % tpSize == 0 &&
                        num_key_value_heads % tpSize == 0,
                        "Muse TP cannot shard attention heads evenly.");
        std::vector<std::vector<std::pair<Data*, Data*> > > localKV(tpSize);
        for (int r = 0; r < tpSize; r++) {
            localKV[r].resize(block_cnt);
            for (int i = 0; i < block_cnt; i++) {
                localKV[r][i].first = MuseEnsureTpLocalCache(
                    *pastKeyValues[i].first, devices[r], DataType::FLOAT16);
                localKV[r][i].second = MuseEnsureTpLocalCache(
                    *pastKeyValues[i].second, devices[r], DataType::FLOAT16);
            }
        }
        std::vector<Data> rankHidden(devices.size());
        std::vector<std::exception_ptr> errors(devices.size());
        museTpWorkerGroup.Run(devices, [&](int r) {
            RunMuseTpRank(r, devices, inputIds, attentionMask, positionIds,
                          positionValues, localKV[r], rankHidden[r], options, result);
            FastllmCudaSetDevice(devices[r]);
            ForceDeviceSync();
        }, errors);
        for (auto &error : errors) {
            if (error) std::rethrow_exception(error);
        }
        for (int i = 0; i < block_cnt; i++) {
            MuseSyncTpRootCache(*pastKeyValues[i].first, devices,
                                num_key_value_heads, head_dim);
            MuseSyncTpRootCache(*pastKeyValues[i].second, devices,
                                num_key_value_heads, head_dim);
        }
        ApplyDeviceMap(std::map<std::string, int>{{"cuda:" + std::to_string(devices[0]), 1}}, 1, 1);
        int seqlen = rankHidden[0].dims[1];
        return FinishForward(rankHidden[0], seqlen, normName,
                             generationConfig, lastTokens, retLogits,
                             options, result, &rankHidden);
#else
        (void) inputIds; (void) attentionMask; (void) positionIds;
        (void) pastKeyValues; (void) generationConfig; (void) lastTokens;
        (void) retLogits; (void) options; (void) result;
        ErrorInFastLLM("Muse-Glimmer TP requires CUDA.");
        return {};
#endif
    }

    std::vector<int> MuseGlimmerModel::RunForward(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *retLogits,
            DFlashForwardOptions *options,
            DFlashForwardResult *result) {
        if (!prepared) {
            Prepare();
            prepared = true;
        }
        {
            std::vector<int> tpDevices;
            std::map<int, int> tpRatios;
            if (MuseGetTpDevices(tpDevices, tpRatios)) {
                return RunForwardTp(inputIds, attentionMask, positionIds,
                                    pastKeyValues, generationConfig, lastTokens,
                                    retLogits, options, result);
            }
        }

        std::string embName = "model.language_model.embed_tokens.weight";
        if (weight.weight.find(embName) == weight.weight.end()) {
            embName = "model.embed_tokens.weight";
        }
        std::string layerPrefix = "model.language_model.layers.";
        if (weight.weight.find(layerPrefix + "0.input_layernorm.weight") == weight.weight.end()) {
            layerPrefix = "model.layers.";
        }
        std::string normName = "model.language_model.norm.weight";
        if (weight.weight.find(normName) == weight.weight.end()) {
            normName = "model.norm.weight";
        }

        Data hiddenStates;
        Embedding(inputIds, this->weight[embName], hiddenStates);
        ToDataType(hiddenStates, this->dataType);
        {
            Data embedNormed;
            RMSNorm(hiddenStates, this->weight["__muse_embed_norm.weight"], rms_norm_eps, embedNormed);
            hiddenStates.CopyFrom(embedNormed);
        }

        int bsz = hiddenStates.dims[0];
        int seqlen = hiddenStates.dims[1];

        // Position ids are kept on CPU as float32 for mask construction and
        // rotary table sizing.
        Data posCpu(positionIds);
        posCpu.ToDevice(DataDevice::CPU);
        if (posCpu.dataType != DataType::FLOAT32) {
            ToDataType(posCpu, DataType::FLOAT32);
            posCpu.ToDevice(DataDevice::CPU);
        }
        std::vector<float> positionValues;
        {
            const float *posPtr = (const float*) posCpu.cpuData;
            positionValues.assign(posPtr, posPtr + posCpu.Count(0));
        }
        EnsureRopeTables(posCpu);

        std::vector<int> layerToCapture;
        if (options != nullptr && options->capture && result != nullptr) {
            layerToCapture.assign(block_cnt, -1);
            result->captured.clear();
            result->captured.resize(dflashTargetLayerIds.size());
            result->capturedRows = 0;
            result->capturedPositions.clear();
            result->rows = seqlen;
            for (int idx = 0; idx < (int) dflashTargetLayerIds.size(); idx++) {
                int layer = dflashTargetLayerIds[idx];
                if (layer >= 0 && layer < block_cnt) {
                    layerToCapture[layer] = idx;
                }
            }
        }

        Data attenInput, q, k, v, gate, qkv, attenOutput, w1, w2, w3;
        Data slidingMask, fullMask;
        int slidingMaskPastLen = -1;
        bool slidingMaskBuilt = false;

        for (int i = 0; i < block_cnt; i++) {
            ApplyDeviceMap(this->deviceMap, i + 1, block_cnt);

            bool isSliding = (layer_types[i] == 0);
            bool useRope = layer_rope_theta[i] > 0.0f;
            float theta = layer_rope_theta[i];
            std::string pre = layerPrefix + std::to_string(i);

            RMSNorm(hiddenStates, this->weight[pre + ".input_layernorm.weight"],
                    rms_norm_eps, attenInput);

            bsz = attenInput.dims[0];
            seqlen = attenInput.dims[1];

            bool fusedQkvGate = false;
#ifdef USE_CUDA
            {
                const Data *weights[4] = {
                    &this->weight[pre + ".self_attn.q_proj.weight"],
                    &this->weight[pre + ".self_attn.k_proj.weight"],
                    &this->weight[pre + ".self_attn.v_proj.weight"],
                    &this->weight[pre + ".self_attn.gate_proj.weight"]
                };
                Data *outputs[4] = { &q, &k, &v, &gate };
                fusedQkvGate = FastllmCudaInt4GroupG256W4A8MultiLinear(
                    attenInput, weights, outputs, 4);
                if (!fusedQkvGate) {
                    fusedQkvGate =
                        FastllmCudaInt4GroupG256W8A8MultiLinear(
                            attenInput, weights, outputs, 4);
                }
            }
#endif
            if (!fusedQkvGate) {
                Linear(attenInput, this->weight[pre + ".self_attn.q_proj.weight"], *GetEmptyData(), q);
                Linear(attenInput, this->weight[pre + ".self_attn.k_proj.weight"], *GetEmptyData(), k);
                Linear(attenInput, this->weight[pre + ".self_attn.v_proj.weight"], *GetEmptyData(), v);
                Linear(attenInput, this->weight[pre + ".self_attn.gate_proj.weight"], *GetEmptyData(), gate);
            }

            q.Reshape({bsz, seqlen, num_attention_heads, head_dim});
            k.Reshape({bsz, seqlen, num_key_value_heads, head_dim});
            v.Reshape({bsz, seqlen, num_key_value_heads, head_dim});

            {
                Data qNormed, kNormed;
                RMSNorm(q, this->weight["__muse_qk_norm.weight"], rms_norm_eps, qNormed);
                RMSNorm(k, this->weight["__muse_qk_norm.weight"], rms_norm_eps, kNormed);
                Mul(qNormed, qk_scale_factor, q);
                k.CopyFrom(kNormed);
            }

            if (useRope) {
                Data &sinData = GetRopeSinData(theta);
                Data &cosData = GetRopeCosData(theta);
                fastllm::LlamaRotatePosition2D(q, positionIds, sinData, cosData, head_dim);
                fastllm::LlamaRotatePosition2D(k, positionIds, sinData, cosData, head_dim);
            }

            PermuteSelf(q, {0, 2, 1, 3});
            PermuteSelf(k, {0, 2, 1, 3});
            PermuteSelf(v, {0, 2, 1, 3});

            std::vector<int> qkvSize = {-1, seqlen, head_dim};
            q.Reshape(qkvSize);
            k.Reshape(qkvSize);
            v.Reshape(qkvSize);

            Data &pastKey = *pastKeyValues[i].first;
            Data &pastValue = *pastKeyValues[i].second;
            if (GetKVCacheInCPU()) {
                pastKey.lockInCPU = true;
                pastValue.lockInCPU = true;
            } else {
                pastKey.ToDevice(k.dataDevice);
                pastValue.ToDevice(k.dataDevice);
            }

            int pastLen = (pastKey.dims.size() >= 2) ? pastKey.dims[1] : 0;

            int unitLen = 64;
#ifdef USE_CUDA
            unitLen = 128;
#endif
            while ((pastKey.dims.size() == 0 && (pastKey.expansionDims.size() == 0 || k.dims[1] > pastKey.expansionDims[1]))
                || (pastKey.dims.size() > 0 && pastKey.dims[1] + k.dims[1] > pastKey.expansionDims[1])) {
                std::vector<int> newDims;
                if (pastKey.Count(0) == 0 || pastKey.dims.size() == 0) {
                    newDims = std::vector<int>{k.dims[0], ((k.dims[1] - 1) / unitLen + 1) * unitLen, k.dims[2]};
                } else {
                    newDims = pastKey.dims;
                    newDims[1] += ((k.dims[1] - 1) / unitLen + 1) * unitLen;
                }
                pastKey.Expansion(newDims);
            }
            while ((pastValue.dims.size() == 0 && (pastValue.expansionDims.size() == 0 || v.dims[1] > pastValue.expansionDims[1]))
                || (pastValue.dims.size() > 0 && pastValue.dims[1] + v.dims[1] > pastValue.expansionDims[1])) {
                std::vector<int> newDims;
                if (pastValue.Count(0) == 0 || pastValue.dims.size() == 0) {
                    newDims = std::vector<int>{v.dims[0], ((v.dims[1] - 1) / unitLen + 1) * unitLen, v.dims[2]};
                } else {
                    newDims = pastValue.dims;
                    newDims[1] += ((v.dims[1] - 1) / unitLen + 1) * unitLen;
                }
                pastValue.Expansion(newDims);
            }
            CatDirect(pastKey, k, 1);
            CatDirect(pastValue, v, 1);

            float attentionScale = 1.0f / sqrtf((float) head_dim);
            bool usedSlidingPrefill = false;
#ifdef USE_CUDA
            if (isSliding && MuseSlidingPrefillEnabled() &&
                !(options != nullptr && options->verificationMode) &&
                bsz == 1 && seqlen > 1 &&
                q.dataDevice == DataDevice::CUDA &&
                this->dataType == DataType::FLOAT16 &&
                attentionMask.dims.empty() &&
                (int) positionValues.size() >= seqlen) {
                int firstQueryAbs = (int) std::lround(positionValues[0]);
                int lastQueryAbs = (int) std::lround(positionValues[seqlen - 1]);
                bool contiguous = true;
                for (int t = 0; t < seqlen; t++) {
                    if ((int) std::lround(positionValues[t]) != firstQueryAbs + t) {
                        contiguous = false;
                        break;
                    }
                }
                if (contiguous) {
                    int keySlotOffset = lastQueryAbs - (pastLen + seqlen - 1);
                    usedSlidingPrefill = FastllmCudaMuseSlidingAttentionPrefill(
                        q, pastKey, pastValue, firstQueryAbs, keySlotOffset,
                        sliding_window, attentionScale, qkv);
                }
            }
#endif

            if (!usedSlidingPrefill) {
                Data *maskPtr = (Data*) &attentionMask;
                bool verificationMode = options != nullptr && options->verificationMode;
                if (isSliding && (pastLen + seqlen > sliding_window || verificationMode)) {
                    if (verificationMode || !slidingMaskBuilt || slidingMaskPastLen != pastLen) {
                        BuildSlidingMask(attentionMask, positionIds, positionValues,
                                         bsz, seqlen, pastLen + seqlen, pastLen, slidingMask);
                        slidingMaskPastLen = pastLen;
                        slidingMaskBuilt = true;
                    }
                    maskPtr = &slidingMask;
                } else if (verificationMode && bsz == 1 && seqlen > 1 &&
                           attentionMask.dims.empty()) {
                    BuildAttentionMask(attentionMask, positionIds, positionValues,
                                       bsz, seqlen, pastLen + seqlen, pastLen,
                                       0, fullMask);
                    maskPtr = &fullMask;
                }

                Attention(q, pastKey, pastValue, *maskPtr, qkv,
                          num_attention_heads / num_key_value_heads,
                          attentionScale, 1);
            }

            // Local layers only need the most recent sliding_window - 1
            // cached tokens for future steps. Compact periodically instead of
            // every step to keep the copy amortized.
            int retainedTokens = GetKVCacheRetainedTokens(i);
            if (retainedTokens >= 0 && pastKey.dims.size() > 1 &&
                !(options != nullptr && options->skipLocalCompact)) {
                int unitLen = 64;
#ifdef USE_CUDA
                unitLen = 128;
#endif
                int compactThreshold = retainedTokens + unitLen;
                int cachedTokens = pastKey.dims[1];
                if (cachedTokens > compactThreshold) {
                    int start = cachedTokens - retainedTokens;
                    Data compactKey, compactValue;
                    Split(pastKey, 1, start, cachedTokens, compactKey);
                    Split(pastValue, 1, start, cachedTokens, compactValue);
                    pastKey.CopyFrom(compactKey);
                    pastValue.CopyFrom(compactValue);
                    std::vector<int> keyCapacity = pastKey.dims;
                    std::vector<int> valueCapacity = pastValue.dims;
                    keyCapacity[1] = retainedTokens + unitLen;
                    valueCapacity[1] = retainedTokens + unitLen;
                    pastKey.Expansion(keyCapacity);
                    pastValue.Expansion(valueCapacity);
                    pastKey.SetKVCache();
                    pastValue.SetKVCache();
                }
            }

            PermuteSelf(qkv, {1, 0, 2});
            qkv.Reshape({seqlen, bsz, -1});
            PermuteSelf(qkv, {1, 0, 2});

            SigmoidMulTo(qkv, gate);
            Linear(qkv, this->weight[pre + ".self_attn.o_proj.weight"], *GetEmptyData(), attenOutput);
            RMSNorm(attenOutput, this->weight[pre + ".post_attention_layernorm.weight"],
                    post_norm_eps, attenOutput);
            AddTo(hiddenStates, attenOutput);

            RMSNorm(hiddenStates, this->weight[pre + ".pre_feedforward_layernorm.weight"],
                    rms_norm_eps, attenInput);
            bool fusedMlpGateUp = false;
#ifdef USE_CUDA
            {
                const Data *weights[2] = {
                    &this->weight[pre + ".mlp.gate_proj.weight"],
                    &this->weight[pre + ".mlp.up_proj.weight"]
                };
                Data *outputs[2] = { &w1, &w3 };
                fusedMlpGateUp = FastllmCudaInt4GroupG256W4A8MultiLinear(
                    attenInput, weights, outputs, 2);
                if (!fusedMlpGateUp) {
                    fusedMlpGateUp =
                        FastllmCudaInt4GroupG256W8A8MultiLinear(
                            attenInput, weights, outputs, 2);
                }
            }
#endif
            if (!fusedMlpGateUp) {
                Linear(attenInput, this->weight[pre + ".mlp.gate_proj.weight"], *GetEmptyData(), w1);
                Silu(w1, w1);
                Linear(attenInput, this->weight[pre + ".mlp.up_proj.weight"], *GetEmptyData(), w3);
            } else {
                Silu(w1, w1);
            }
            MulTo(w1, w3);
            Linear(w1, this->weight[pre + ".mlp.down_proj.weight"], *GetEmptyData(), w2);
            RMSNorm(w2, this->weight[pre + ".post_feedforward_layernorm.weight"],
                    post_norm_eps, w2);
            AddTo(hiddenStates, w2);

            if (options != nullptr && options->capture && result != nullptr &&
                i < (int) layerToCapture.size() && layerToCapture[i] >= 0) {
                int maxRows = options->captureMaxRows > 0 ? options->captureMaxRows : seqlen;
                int start = std::max(0, seqlen - maxRows);
                int captureRows = seqlen - start;
                if (captureRows > 0) {
                    Data captured;
                    Split(hiddenStates, 1, start, seqlen, captured);
                    result->captured[layerToCapture[i]].CopyFrom(captured);
                    if (result->capturedRows == 0) {
                        result->capturedRows = captureRows;
                        if (bsz == 1) {
                            result->capturedPositions.assign(
                                positionValues.begin() + start,
                                positionValues.begin() + seqlen);
                        }
                    }
                }
            }
        }

        return FinishForward(hiddenStates, seqlen, normName,
                             generationConfig, lastTokens, retLogits,
                             options, result);
    }

    bool MuseGlimmerModel::ComputeTpLmHeadLogits(
            const std::vector<Data> &rankHidden, int inputSeqLen,
            int startRow, int rows, const std::string &normName,
            Data &fullLogits) {
#ifdef USE_CUDA
        if (!museTpPrepared || museTpDevices.size() != 2 ||
            rankHidden.size() != museTpDevices.size() ||
            startRow < 0 || rows <= 0 || startRow + rows > inputSeqLen) {
            return false;
        }
        Data &lmRoot = weight["lm_head.weight"];
        if (!lmRoot.multiDeviceData) return false;
        const std::vector<int> &devices = museTpDevices;
        const int tpSize = (int) devices.size();
        int localVocab = lmRoot.multiDeviceDatas.at(devices[0])->dims[0];
        for (int r = 1; r < tpSize; r++) {
            int shardVocab = lmRoot.multiDeviceDatas.at(devices[r])->dims[0];
            if (shardVocab != localVocab) return false;
        }
        std::vector<Data> gathered(tpSize);
        std::vector<std::exception_ptr> errors(tpSize);
        museTpWorkerGroup.Run(devices, [&](int r) {
            const int dev = devices[r];
            MuseScopedThreadExecutor scopedExecutor(dev);
            FastllmCudaSetDevice(dev);
            Data selected;
            Split(rankHidden[r], 1, startRow, startRow + rows, selected);
            Data normed;
            RMSNorm(selected,
                    *GetMuseWeightForDevice(normName, dev),
                    rms_norm_eps, normed);
            Data emptyBias;
            Data local;
            Linear(normed,
                   *GetMuseWeightForDevice("lm_head.weight", dev),
                   emptyBias, local);
            ToDataType(local, DataType::FLOAT32);
            gathered[r].dataType = DataType::FLOAT32;
            gathered[r].UpdateUnitSize();
            gathered[r].Resize({tpSize, rows, localVocab});
            gathered[r].ToDevice(DataDevice::CUDA, {dev}, false);
            gathered[r].Allocate(false);
            AssertInFastLLM(
                FastllmNcclAllGather(
                    local.cudaData, gathered[r].cudaData,
                    rows * localVocab, (int) DataType::FLOAT32, dev),
                "Muse TP lm_head vocab gather failed.");
            FastllmCudaSetDevice(dev);
            ForceDeviceSync();
        }, errors);
        for (auto &error : errors) {
            if (error) std::rethrow_exception(error);
        }
        FastllmCudaSetDevice(devices[0]);
        fullLogits.CopyFrom(gathered[0]);
        PermuteSelf(fullLogits, {1, 0, 2});
        fullLogits.Reshape({rows, tpSize * localVocab});
        return true;
#else
        (void) rankHidden; (void) inputSeqLen; (void) startRow;
        (void) rows; (void) normName; (void) fullLogits;
        return false;
#endif
    }

    std::vector<int> MuseGlimmerModel::FinishForward(
            Data &hiddenStates, int seqlen, const std::string &normName,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *retLogits,
            DFlashForwardOptions *options,
            DFlashForwardResult *result,
            const std::vector<Data> *tpHiddenStates) {
        int targetDevice = hiddenStates.dataDevice == DataDevice::CUDA &&
                           !hiddenStates.dataDeviceIds.empty()
                               ? hiddenStates.dataDeviceIds[0] : 0;
        if (museTpPrepared && !museTpDevices.empty()) {
            targetDevice = museTpDevices[0];
        }
        const bool useTpLmHead =
            tpHiddenStates != nullptr && museTpPrepared &&
            museTpDevices.size() == 2 &&
            weight.weight["lm_head.weight"].multiDeviceData;
        Data &normWeight = *GetMuseWeightForDevice(normName, targetDevice);
        Data &lmHeadWeight = *GetMuseWeightForDevice("lm_head.weight", targetDevice);
        if (options != nullptr && options->allRowsLogits && result != nullptr) {
            if (useTpLmHead) {
                AssertInFastLLM(
                    ComputeTpLmHeadLogits(*tpHiddenStates, seqlen, 0, seqlen,
                                          normName, result->logits),
                    "Muse TP all-rows lm_head failed.");
            } else {
                Data normedAll;
                RMSNorm(hiddenStates, normWeight, rms_norm_eps, normedAll);
                Linear(normedAll, lmHeadWeight, *GetEmptyData(), result->logits);
                ToDataType(result->logits, DataType::FLOAT32);
            }
            bool transformedOnGpu = false;
#ifdef USE_CUDA
            if (result->logits.dataDevice == DataDevice::CUDA) {
                transformedOnGpu = FastllmCudaMuseApplyLogitTransform(
                    result->logits, output_multiplier, final_logit_softcapping);
            }
#endif
            if (!transformedOnGpu) {
                if (result->logits.dataDevice != DataDevice::CPU) {
                    result->logits.ToDevice(DataDevice::CPU);
                }
                float *values = (float *) result->logits.cpuData;
                int total = result->logits.Count(0);
                if (final_logit_softcapping > 0.0f) {
                    float factor = output_multiplier / final_logit_softcapping;
                    for (int j = 0; j < total; j++) {
                        values[j] = tanhf(values[j] * factor) * final_logit_softcapping;
                    }
                } else {
                    for (int j = 0; j < total; j++) {
                        values[j] *= output_multiplier;
                    }
                }
            }
            result->rows = seqlen;
            if (result->capturedRows == 0) {
                result->capturedRows = seqlen;
            }
            return {};
        }

        Data logits;
        if (useTpLmHead) {
            AssertInFastLLM(
                ComputeTpLmHeadLogits(*tpHiddenStates, seqlen, seqlen - 1, 1,
                                      normName, logits),
                "Muse TP lm_head failed.");
        } else {
            Data lastHidden;
            Split(hiddenStates, 1, seqlen - 1, seqlen, lastHidden);
            Data normed;
            RMSNorm(lastHidden, normWeight, rms_norm_eps, normed);
            Linear(normed, lmHeadWeight, *GetEmptyData(), logits);
            ToDataType(logits, DataType::FLOAT32);
        }

        bool transformedOnGpu = false;
#ifdef USE_CUDA
        if (logits.dataDevice == DataDevice::CUDA) {
            transformedOnGpu = FastllmCudaMuseApplyLogitTransform(
                logits, output_multiplier, final_logit_softcapping);
        }
#endif

        const bool needCpuLogits =
            generationConfig.output_logits && retLogits != nullptr;
        if (needCpuLogits && logits.dataDevice != DataDevice::CPU) {
            logits.ToDevice(DataDevice::CPU);
        }
        float *logitsData = logits.dataDevice == DataDevice::CPU
                                ? (float *) logits.cpuData : nullptr;
        int total = logits.Count(0);
        if (!transformedOnGpu) {
            if (logitsData == nullptr) {
                logits.ToDevice(DataDevice::CPU);
                logitsData = (float *) logits.cpuData;
            }
            if (final_logit_softcapping > 0.0f) {
                float factor = output_multiplier / final_logit_softcapping;
                for (int j = 0; j < total; j++) {
                    logitsData[j] = tanhf(logitsData[j] * factor) * final_logit_softcapping;
                }
            } else {
                for (int j = 0; j < total; j++) {
                    logitsData[j] *= output_multiplier;
                }
            }
        }

        int vocab = logits.dims.back();
        int rowCount = (int) (logits.Count(0) / std::max(1, vocab));
        if (needCpuLogits) {
            if (logitsData == nullptr) {
                logits.ToDevice(DataDevice::CPU);
                logitsData = (float *) logits.cpuData;
            }
            for (int b = 0; b < rowCount && b < (int) retLogits->size(); b++) {
                if ((*retLogits)[b] == nullptr) {
                    continue;
                }
                (*retLogits)[b]->resize(vocab);
                memcpy((void*) (*retLogits)[b]->data(), logitsData + (size_t) b * vocab,
                       (size_t) vocab * sizeof(float));
            }
        }

        std::vector<int> lastRet;
        lastRet.reserve(rowCount);
        for (int b = 0; b < rowCount; b++) {
            LastTokensUnit unit;
            if (b < (int) lastTokens.units.size()) {
                unit = lastTokens.units[b];
            }
            lastRet.push_back(LLMSampling(logits, b, generationConfig, unit));
        }
        return lastRet;
    }

    void MuseGlimmerModel::MaybeCompactLocalKVCache(
            std::vector<std::pair<Data*, Data*> > &pastKeyValues) {
        if (museTpPrepared && !museTpDevices.empty() &&
            pastKeyValues.size() >= (size_t) block_cnt &&
            pastKeyValues[0].first->multiDeviceData) {
            const int tpSize = (int) museTpDevices.size();
            std::vector<std::vector<std::pair<Data*, Data*> > > localKV(tpSize);
            for (int r = 0; r < tpSize; r++) {
                localKV[r].resize(block_cnt);
                for (int i = 0; i < block_cnt; i++) {
                    auto kit = pastKeyValues[i].first->multiDeviceDatas.find(museTpDevices[r]);
                    auto vit = pastKeyValues[i].second->multiDeviceDatas.find(museTpDevices[r]);
                    AssertInFastLLM(kit != pastKeyValues[i].first->multiDeviceDatas.end() &&
                                    kit->second != nullptr &&
                                    vit != pastKeyValues[i].second->multiDeviceDatas.end() &&
                                    vit->second != nullptr,
                                    "Muse TP KV cache replica is missing.");
                    localKV[r][i] = {kit->second, vit->second};
                }
            }
            std::vector<std::exception_ptr> errors(tpSize);
            museTpWorkerGroup.Run(museTpDevices, [&](int r) {
                const int device = museTpDevices[r];
                MuseScopedThreadExecutor scopedExecutor(device);
                FastllmCudaSetDevice(device);
                for (int i = 0; i < block_cnt; i++) {
                    int retainedTokens = GetKVCacheRetainedTokens(i);
                    if (retainedTokens < 0) continue;
                    MuseCompactLocalCachePair(*localKV[r][i].first,
                                              *localKV[r][i].second,
                                              retainedTokens, 128);
                }
                ForceDeviceSync();
            }, errors);
            for (auto &error : errors) {
                if (error) std::rethrow_exception(error);
            }
            for (int i = 0; i < block_cnt; i++) {
                MuseSyncTpRootCache(*pastKeyValues[i].first, museTpDevices,
                                    num_key_value_heads, head_dim);
                MuseSyncTpRootCache(*pastKeyValues[i].second, museTpDevices,
                                    num_key_value_heads, head_dim);
            }
            return;
        }
        for (int i = 0; i < block_cnt; i++) {
            int retainedTokens = GetKVCacheRetainedTokens(i);
            if (retainedTokens < 0 || i >= (int) pastKeyValues.size()) continue;
            int unitLen = 64;
#ifdef USE_CUDA
            unitLen = 128;
#endif
            MuseCompactLocalCachePair(*pastKeyValues[i].first,
                                      *pastKeyValues[i].second,
                                      retainedTokens, unitLen);
        }
    }

    std::vector<int> MuseGlimmerModel::RunForwardWithDFlash(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *retLogits,
            const void *kvKey) {
        if (!dflashEnabled || inputIds.dims.size() != 2 || inputIds.dims[0] != 1 ||
            pastKeyValues.size() < (size_t) block_cnt) {
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        const int sequenceLength = inputIds.dims[1];
        int syncLayer = -1;
        for (int i = 0; i < block_cnt; i++) {
            if (GetKVCacheRetainedTokens(i) < 0) {
                syncLayer = i;
                break;
            }
        }
        if (syncLayer < 0) syncLayer = 0;
        Data *syncCache = pastKeyValues[syncLayer].first;
        int targetTotalLen = syncCache->dims.size() >= 2 ? syncCache->dims[1] : 0;
        const void *key = kvKey != nullptr ? kvKey : (const void *) pastKeyValues[0].first;
        DFlashSession &session = GetDFlashSession(key);
        if (!session.pendingOutputs.empty() && sequenceLength == 1 &&
            session.committedTokens == targetTotalLen) {
            int token = session.pendingOutputs.front();
            session.pendingOutputs.pop_front();
            return {token};
        }
        if (!DFlashGenerationSupported(generationConfig)) {
            session.pendingOutputs.clear();
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        if (sequenceLength > 1 && targetTotalLen == 0) {
            ResetDFlashSession(session);
            session.initialized = true;
            session.disabled = false;
            session.committedTokens = 0;
        }
        if (!session.initialized) {
            session.initialized = true;
            session.disabled = targetTotalLen != 0;
            session.committedTokens = targetTotalLen;
        }
        if (session.committedTokens != targetTotalLen) {
            ResetDFlashSession(session);
            session.initialized = true;
            session.disabled = targetTotalLen != 0;
            session.committedTokens = targetTotalLen;
        }
        if (session.disabled) {
            session.pendingOutputs.clear();
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        const bool dflashDebug = []() {
            const char *v = std::getenv("FASTLLM_MUSE_DFLASH_DEBUG");
            return v != nullptr && v[0] != '\0' && std::string(v) != "0";
        }();

        auto resolveDevice = [&](const DFlashForwardResult *result) {
            if (result != nullptr && !result->captured.empty() &&
                result->captured[0].dataDevice == DataDevice::CUDA &&
                !result->captured[0].dataDeviceIds.empty()) {
                return result->captured[0].dataDeviceIds[0];
            }
            if (syncCache->dataDevice == DataDevice::CUDA && !syncCache->dataDeviceIds.empty()) {
                return syncCache->dataDeviceIds[0];
            }
            return -1;
        };

        bool allCachesOnCuda = true;
        for (int i = 0; i < block_cnt; i++) {
            const Data &cache = *pastKeyValues[i].first;
            bool cacheOk = !cache.isPagedKVCache && cache.dataType == DataType::FLOAT16 &&
                           cache.dims.size() == 3 && cache.dims[2] == head_dim;
            if (cacheOk && cache.multiDeviceData) {
                for (const auto &entry : cache.multiDeviceDatas) {
                    if (entry.second == nullptr ||
                        entry.second->dataDevice != DataDevice::CUDA ||
                        entry.second->cudaData == nullptr ||
                        entry.second->dataType != DataType::FLOAT16) {
                        cacheOk = false;
                        break;
                    }
                }
            } else if (cacheOk) {
                cacheOk = cache.dataDevice == DataDevice::CUDA &&
                          cache.cudaData != nullptr;
            }
            if (!cacheOk) {
                allCachesOnCuda = false;
                break;
            }
        }
        const bool canSpeculate =
            sequenceLength == 1 && targetTotalLen > 0 &&
            session.committedTokens == targetTotalLen &&
            dflashRuntimeBlockSize >= 2 &&
            allCachesOnCuda &&
            targetTotalLen + dflashCheckpointBlockSize <= max_positions &&
            (int) session.draftKeyValues.size() == dflashLayers &&
            !session.draftKeyValues.empty() &&
            session.draftKeyValues[0].first.dims.size() == 3 &&
            session.draftKeyValues[0].first.dims[1] > 0;

        if (!canSpeculate) {
            DFlashForwardOptions options;
            options.capture = true;
            options.captureMaxRows = std::max(1, dflashSlidingWindow - 1);
            options.allRowsLogits = false;
            options.skipLocalCompact = false;
            options.verificationMode = false;
            DFlashForwardResult result;
            std::vector<int> tokens = RunForward(
                inputIds, attentionMask, positionIds, pastKeyValues,
                generationConfig, lastTokens, retLogits, &options, &result);
            int device = resolveDevice(&result);
            if (device >= 0 && result.capturedRows > 0 &&
                (int) result.captured.size() == dflashLayers &&
                !result.capturedPositions.empty()) {
                if (sequenceLength > result.capturedRows) {
                    session.ClearDraftKeyValues();
                }
                PrepareDFlash(device);
                if (!AppendDFlashContext(device, session, result.captured,
                                         result.capturedPositions,
                                         result.capturedRows)) {
                    session.disabled = true;
                    session.ClearDraftKeyValues();
                } else {
                    session.committedTokens =
                        (int) std::lround(result.capturedPositions.back()) + 1;
                }
            } else if (device < 0 || result.capturedRows <= 0) {
                session.disabled = true;
            }
            return tokens;
        }

        int device = resolveDevice(nullptr);
        if (device < 0) {
            session.disabled = true;
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        std::vector<int> inputValues;
        if (!MuseDataToCpuInts(inputIds, inputValues) || inputValues.empty()) {
            session.disabled = true;
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        const int anchorToken = inputValues[0];
        std::vector<int> draftTokens, candidateIds;
        std::vector<float> candidateProbs;
        bool draftOk = DraftDFlash(device, session, anchorToken, generationConfig,
                                   draftTokens, candidateIds, candidateProbs);
        if (!draftOk || draftTokens.empty() ||
            draftTokens.size() > (size_t) (dflashRuntimeBlockSize - 1) ||
            candidateIds.size() != draftTokens.size() * (size_t) dflashSelectorTopK ||
            candidateProbs.size() != candidateIds.size()) {
            session.disabled = true;
            session.ClearDraftKeyValues();
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        const int draftCount = (int) draftTokens.size();
        const int rowCount = draftCount + 1;
        std::vector<int> oldKeyLens(block_cnt, 0), oldValueLens(block_cnt, 0);
        for (int i = 0; i < block_cnt; i++) {
            Data &keyCache = *pastKeyValues[i].first;
            Data &valueCache = *pastKeyValues[i].second;
            oldKeyLens[i] = keyCache.dims.size() >= 2 ? keyCache.dims[1] : 0;
            oldValueLens[i] = valueCache.dims.size() >= 2 ? valueCache.dims[1] : 0;
        }
        std::vector<int> candidateTokens;
        candidateTokens.reserve(rowCount);
        candidateTokens.push_back(anchorToken);
        candidateTokens.insert(candidateTokens.end(), draftTokens.begin(), draftTokens.end());
        std::vector<float> candidateTokenValues(candidateTokens.begin(), candidateTokens.end());
        std::vector<float> candidatePositionValues(rowCount);
        for (int i = 0; i < rowCount; i++) {
            candidatePositionValues[i] = (float) (session.committedTokens + i);
        }
        Data candidateInputIds(DataType::FLOAT32, {1, rowCount}, candidateTokenValues);
        Data candidatePositionIds(DataType::FLOAT32, {1, rowCount}, candidatePositionValues);
        Data emptyMask;
        DFlashForwardOptions verifyOptions;
        verifyOptions.capture = true;
        verifyOptions.captureMaxRows = std::max(1, dflashSlidingWindow - 1);
        verifyOptions.allRowsLogits = true;
        verifyOptions.skipLocalCompact = true;
        verifyOptions.verificationMode = true;
        DFlashForwardResult verifyResult;
        ApplyDeviceMap(std::map<std::string, int>{{"cuda:" + std::to_string(device), 1}}, 1, 1);
        RunForward(candidateInputIds, emptyMask, candidatePositionIds, pastKeyValues,
                   generationConfig, lastTokens, nullptr, &verifyOptions, &verifyResult);
        if (verifyResult.rows != rowCount || verifyResult.logits.dataType != DataType::FLOAT32 ||
            verifyResult.logits.Count(0) < (uint64_t) rowCount * vocab_size) {
            for (int i = 0; i < block_cnt; i++) {
                MuseResizeTpCache(*pastKeyValues[i].first, oldKeyLens[i]);
                MuseResizeTpCache(*pastKeyValues[i].second, oldValueLens[i]);
            }
            session.disabled = true;
            session.ClearDraftKeyValues();
            return RunForward(inputIds, attentionMask, positionIds, pastKeyValues,
                              generationConfig, lastTokens, retLogits);
        }
        std::vector<int> verifiedOutputs;
        int acceptedLength = 0;
        if (generationConfig.IsSimpleGreedy()) {
            std::vector<int> argmaxRows;
            bool ok = false;
#ifdef USE_CUDA
            if (verifyResult.logits.dataDevice == DataDevice::CUDA) {
                ok = FastllmCudaMuseLogitsArgmaxRows(
                    verifyResult.logits, rowCount, vocab_size, argmaxRows);
            }
#endif
            if (!ok) {
                Data cpuLogits = verifyResult.logits;
                cpuLogits.ToDevice(DataDevice::CPU);
                const float *values = (const float *) cpuLogits.cpuData;
                argmaxRows.resize(rowCount);
                for (int r = 0; r < rowCount; r++) {
                    int bestId = 0;
                    float best = -std::numeric_limits<float>::infinity();
                    for (int v = 0; v < vocab_size; v++) {
                        float value = values[(size_t) r * vocab_size + v];
                        if (value > best) {
                            best = value;
                            bestId = v;
                        }
                    }
                    argmaxRows[r] = bestId;
                }
            }
            acceptedLength = 0;
            while (acceptedLength < draftCount &&
                   argmaxRows[acceptedLength] == draftTokens[acceptedLength]) {
                acceptedLength++;
            }
            verifiedOutputs.assign(draftTokens.begin(),
                                   draftTokens.begin() + acceptedLength);
            verifiedOutputs.push_back(argmaxRows[acceptedLength]);
        } else {
#ifdef USE_CUDA
            AssertInFastLLM(
                verifyResult.logits.dataDevice == DataDevice::CUDA &&
                verifyResult.logits.cudaData != nullptr,
                "Muse DFlash sampling verification requires CUDA logits.");
            std::vector<float> temperatures(rowCount, std::max(generationConfig.temperature, 1.0e-5f));
            std::vector<int> topKs(rowCount, std::max(1, std::min(vocab_size, generationConfig.top_k)));
            std::vector<float> topPs(rowCount, generationConfig.top_p);
            std::vector<int> outTokens(rowCount, -1);
            int accepted = 0;
            AssertInFastLLM(
                FastllmCudaDFlashRejectionSampling(
                    (float *) verifyResult.logits.cudaData,
                    temperatures.data(), topKs.data(), topPs.data(),
                    draftTokens.data(), candidateIds.data(), candidateProbs.data(),
                    outTokens.data(), &accepted, 1, draftCount,
                    dflashSelectorTopK, vocab_size) &&
                accepted >= 0 && accepted <= draftCount,
                "Muse DFlash rejection sampling failed.");
            acceptedLength = accepted;
            verifiedOutputs.assign(draftTokens.begin(),
                                   draftTokens.begin() + acceptedLength);
            AssertInFastLLM(outTokens[acceptedLength] >= 0,
                            "Muse DFlash rejection sampling returned an invalid token.");
            verifiedOutputs.push_back(outTokens[acceptedLength]);
#else
            ErrorInFastLLM("Muse DFlash sampling verification requires CUDA.");
#endif
        }
        const int committedInputs = (int) verifiedOutputs.size();
        for (int i = 0; i < block_cnt; i++) {
            Data &keyCache = *pastKeyValues[i].first;
            Data &valueCache = *pastKeyValues[i].second;
            MuseResizeTpCache(keyCache, oldKeyLens[i] + committedInputs);
            MuseResizeTpCache(valueCache, oldValueLens[i] + committedInputs);
        }
        if (verifyResult.capturedRows > 0 &&
            (int) verifyResult.captured.size() == dflashLayers &&
            (int) verifyResult.capturedPositions.size() >= committedInputs) {
            if (!AppendDFlashContext(device, session, verifyResult.captured,
                                     verifyResult.capturedPositions,
                                     committedInputs)) {
                session.disabled = true;
                session.ClearDraftKeyValues();
            }
        } else {
            session.disabled = true;
            session.ClearDraftKeyValues();
        }
        session.committedTokens += committedInputs;
        MaybeCompactLocalKVCache(pastKeyValues);
        if (dflashDebug) {
            dflashProposed += draftCount;
            dflashAccepted += acceptedLength;
            static int debugCounter = 0;
            if ((++debugCounter % 16) == 0) {
                fprintf(stderr,
                        "[Muse DFlash] rounds=%d proposed=%lld accepted=%lld\n",
                        debugCounter, dflashProposed, dflashAccepted);
            }
        }
        session.pendingOutputs.clear();
        for (size_t i = 1; i < verifiedOutputs.size(); i++) {
            session.pendingOutputs.push_back(verifiedOutputs[i]);
        }
        return {verifiedOutputs[0]};
    }

    int MuseGlimmerModel::Forward(
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data> > &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<float> *logits) {
        std::vector<std::vector<float>*> batchLogits;
        batchLogits.push_back(logits);
        std::vector<std::pair<Data*, Data*> > kvPtrs;
        kvPtrs.reserve(pastKeyValues.size());
        for (auto &kv : pastKeyValues) {
            kvPtrs.push_back({&kv.first, &kv.second});
        }
        const void *kvKey = pastKeyValues.empty() ? nullptr : &pastKeyValues[0].first;
        std::vector<int> ret = RunForwardWithDFlash(
            inputIds, attentionMask, positionIds, kvPtrs, generationConfig,
            lastTokens, &batchLogits, kvKey);
        return ret.empty() ? 0 : ret[0];
    }

    std::vector<int> MuseGlimmerModel::ForwardBatch(
            int batch,
            const Data &inputIds,
            const Data &attentionMask,
            const Data &positionIds,
            std::vector<std::pair<Data, Data> > &pastKeyValues,
            const GenerationConfig &generationConfig,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *logits) {
        (void) batch;
        std::vector<std::pair<Data*, Data*> > kvPtrs;
        kvPtrs.reserve(pastKeyValues.size());
        for (auto &kv : pastKeyValues) {
            kvPtrs.push_back({&kv.first, &kv.second});
        }
        const void *kvKey = pastKeyValues.empty() ? nullptr : &pastKeyValues[0].first;
        return RunForwardWithDFlash(inputIds, attentionMask, positionIds,
                                    kvPtrs, generationConfig, lastTokens,
                                    logits, kvKey);
    }

    std::vector<int> MuseGlimmerModel::ForwardBatch(
            int batch,
            const Data &inputIds,
            const std::vector<Data*> &attentionMask,
            const std::vector<Data*> &positionIds,
            const std::vector<int> &seqLens,
            std::vector<std::pair<Data*, Data*> > &pastKeyValues,
            const std::vector<GenerationConfig> &generationConfigs,
            const LastTokensManager &lastTokens,
            std::vector<std::vector<float>*> *logits) {
        std::vector<int> ret;
        int offset = 0;
        for (int i = 0; i < batch; i++) {
            int len = (i < (int) seqLens.size()) ? seqLens[i] : 1;
            Data curInput;
            Split(inputIds, 1, offset, offset + len, curInput);
            offset += len;

            std::vector<std::pair<Data*, Data*> > rowKV;
            rowKV.reserve(block_cnt);
            for (int j = 0; j < block_cnt; j++) {
                rowKV.push_back(pastKeyValues[i * block_cnt + j]);
            }
            LastTokensManager rowTokens;
            if (i < (int) lastTokens.units.size()) {
                rowTokens.units.push_back(lastTokens.units[i]);
            }
            std::vector<std::vector<float>*> rowLogits;
            if (logits != nullptr && i < (int) logits->size()) {
                rowLogits.push_back((*logits)[i]);
            }
            Data emptyMask, emptyPositions;
            const Data &maskRef = i < (int) attentionMask.size() && attentionMask[i] != nullptr
                                      ? *attentionMask[i] : emptyMask;
            const Data &posRef = i < (int) positionIds.size() && positionIds[i] != nullptr
                                     ? *positionIds[i] : emptyPositions;
            const GenerationConfig &config =
                i < (int) generationConfigs.size() ? generationConfigs[i] : GenerationConfig();
            const void *kvKey = rowKV.empty() ? nullptr : rowKV[0].first;
            std::vector<int> rowRet = RunForwardWithDFlash(
                curInput, maskRef, posRef, rowKV, config, rowTokens,
                logits != nullptr ? &rowLogits : nullptr, kvKey);
            ret.push_back(rowRet.empty() ? 0 : rowRet[0]);
        }
        return ret;
    }

    void MuseGlimmerModel::Prepare() {
        std::string embName = "model.language_model.embed_tokens.weight";
        if (weight.weight.find(embName) == weight.weight.end()) {
            embName = "model.embed_tokens.weight";
        }
        AssertInFastLLM(weight.weight.find(embName) != weight.weight.end(),
                        "Muse-Glimmer embedding weight is missing.");
        AssertInFastLLM(weight.weight.find("lm_head.weight") != weight.weight.end(),
                        "Muse-Glimmer lm_head weight is missing.");
    }

    void MuseGlimmerModel::WarmUp() {
        Prepare();
        Data inputIds = Data(DataType::FLOAT32, {1, 1}, {1});
        Data attentionMask = Data(DataType::FLOAT32, {1, 1}, {0});
        Data positionIds = Data(DataType::FLOAT32, {1, 1}, {0});

        std::vector<std::pair<Data, Data> > pastKeyValues;
        for (int i = 0; i < block_cnt; i++) {
            pastKeyValues.push_back(std::make_pair(Data(this->dataType), Data(this->dataType)));
        }
        Forward(inputIds, attentionMask, positionIds, pastKeyValues);
        elementsInKVCachePerToken = 0;
        for (int i = 0; i < block_cnt; i++) {
            elementsInKVCachePerToken +=
                pastKeyValues[i].first.dims[0] * pastKeyValues[i].first.dims[2] +
                pastKeyValues[i].second.dims[0] * pastKeyValues[i].second.dims[2];
        }
    }

    std::string MuseGlimmerModel::MakeInput(const std::string &history, int round, const std::string &input) {
        if (round == 0) {
            return pre_prompt + user_role + input + bot_role;
        }
        return history + user_role + input + bot_role;
    }

    std::string MuseGlimmerModel::MakeHistory(const std::string &history, int round,
                                             const std::string &input, const std::string &output) {
        if (round == 0) {
            return pre_prompt + user_role + input + bot_role + output + history_sep;
        }
        return history + user_role + input + bot_role + output + history_sep;
    }
}
