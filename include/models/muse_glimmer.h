//
// Muse-Glimmer 1.5 text model support in fastllm.
//

#ifndef FASTLLM_MUSE_GLIMMER_H
#define FASTLLM_MUSE_GLIMMER_H

#include "basellm.h"
#include "utils/persistent_worker_group.h"
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

namespace fastllm {
    class MuseGlimmerModel : public basellm {
    public:
        MuseGlimmerModel();

        void InitParams() override;

        void OnModelWeightsLoaded() override;

        void OnResponseContextCreated(ResponseContext *context) override;

        void OnResponseContextRemoved(ResponseContext *context) override;

        std::map<std::string, std::vector<std::pair<std::string, DataType>>>
                GetTensorMap(const std::vector<std::string> &tensorNames) override;

        bool NeedAttentionMask(int qlen, int klen) override;

        int GetKVCacheRetainedTokens(int layer) const override;

        int Forward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<float> *logits = nullptr) override;

        std::vector<int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data, Data> > &pastKeyValues,
                const GenerationConfig &generationConfig = GenerationConfig(),
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<std::vector<float>*> *logits = nullptr) override;

        std::vector<int> ForwardBatch(
                int batch,
                const Data &inputIds,
                const std::vector<Data*> &attentionMask,
                const std::vector<Data*> &positionIds,
                const std::vector<int> &seqLens,
                std::vector<std::pair<Data*, Data*> > &pastKeyValues,
                const std::vector<GenerationConfig> &generationConfigs,
                const LastTokensManager &lastTokens = LastTokensManager(),
                std::vector<std::vector<float>*> *logits = nullptr) override;

        void Prepare();

        void WarmUp();

        std::string MakeInput(const std::string &history, int round, const std::string &input);

        std::string MakeHistory(const std::string &history, int round, const std::string &input,
                                const std::string &output);

    protected:
        struct DFlashForwardOptions;
        struct DFlashForwardResult;

        static int FloatBitsKey(float value);

        void EnsureRopeTables(const Data &positionIds);

        void BuildSlidingMask(const Data &attentionMask,
                              const Data &positionIds,
                              const std::vector<float> &positionValues,
                              int bsz, int qLen, int kLen, int pastLen,
                              Data &outMask);

        Data &GetRopeSinData(float theta);

        Data &GetRopeCosData(float theta);

        std::vector<int> RunForward(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data*, Data*> > &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                DFlashForwardOptions *options = nullptr,
                DFlashForwardResult *result = nullptr);

        DataType ModelDataType() const;

        struct DFlashForwardOptions {
            bool capture = false;
            int captureMaxRows = 0;
            bool allRowsLogits = false;
            bool skipLocalCompact = false;
            bool verificationMode = false;
        };

        struct DFlashForwardResult {
            std::vector<Data> captured;
            std::vector<float> capturedPositions;
            int capturedRows = 0;
            Data logits;
            int rows = 0;
        };

        struct DFlashSession {
            bool initialized = false;
            bool disabled = false;
            int committedTokens = 0;
            std::vector<std::pair<Data, Data> > draftKeyValues;
            std::vector<std::pair<Data, Data> > draftKeyValuesRank1;
            std::deque<int> pendingOutputs;

            std::vector<std::pair<Data, Data> > &DraftKeyValues(int rank) {
                return rank == 0 ? draftKeyValues : draftKeyValuesRank1;
            }

            void ClearDraftKeyValues() {
                draftKeyValues.clear();
                draftKeyValuesRank1.clear();
            }

            void EnsureDraftKeyValues(int layers, int ranks) {
                if ((int) draftKeyValues.size() != layers) {
                    draftKeyValues.clear();
                    draftKeyValues.resize(layers);
                }
                if (ranks > 1 && (int) draftKeyValuesRank1.size() != layers) {
                    draftKeyValuesRank1.clear();
                    draftKeyValuesRank1.resize(layers);
                } else if (ranks <= 1) {
                    draftKeyValuesRank1.clear();
                }
            }
        };

        void ConfigureDFlash();

        bool DFlashGenerationSupported(const GenerationConfig &generationConfig) const;

        DFlashSession &GetDFlashSession(const void *key);

        void ResetDFlashSession(DFlashSession &session);

        void EraseDFlashSession(const void *key);

        void PrepareDFlash(int device);

        Data &DFlashWeight(const std::string &name);

        bool AppendDFlashContext(int device, DFlashSession &session,
                                 const std::vector<Data> &features,
                                 const std::vector<float> &positions,
                                 int rows);

        void CompactDFlashContext(DFlashSession &session);

        bool DraftDFlash(int device, DFlashSession &session, int anchorToken,
                         const GenerationConfig &generationConfig,
                         std::vector<int> &draftTokens,
                         std::vector<int> &candidateIds,
                         std::vector<float> &candidateProbs);

        std::vector<int> RunForwardWithDFlash(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data*, Data*> > &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                const void *kvKey);

        void BuildAttentionMask(const Data &attentionMask,
                                const Data &positionIds,
                                const std::vector<float> &positionValues,
                                int bsz, int qLen, int kLen, int pastLen,
                                int windowSize, Data &outMask);

        void MaybeCompactLocalKVCache(std::vector<std::pair<Data*, Data*> > &pastKeyValues);

        bool ComputeTpLmHeadLogits(
                const std::vector<Data> &rankHidden, int inputSeqLen,
                int startRow, int rows, const std::string &normName,
                Data &fullLogits);

        std::vector<int> FinishForward(
                Data &hiddenStates, int seqlen, const std::string &normName,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                DFlashForwardOptions *options,
                DFlashForwardResult *result,
                const std::vector<Data> *tpHiddenStates = nullptr);

        bool MuseGetTpDevices(std::vector<int> &devices,
                              std::map<int, int> &ratios) const;

        void PrepareMuseTp();

        Data *GetMuseWeightForDevice(const std::string &name, int device);

        void ReplicateMuseWeight(Data &data, const std::vector<int> &devices);

        void EnsureMuseTpRopeTables(const std::vector<int> &devices);

        std::vector<int> RunForwardTp(
                const Data &inputIds,
                const Data &attentionMask,
                const Data &positionIds,
                std::vector<std::pair<Data*, Data*> > &pastKeyValues,
                const GenerationConfig &generationConfig,
                const LastTokensManager &lastTokens,
                std::vector<std::vector<float>*> *retLogits,
                DFlashForwardOptions *options,
                DFlashForwardResult *result);

        void RunMuseTpRank(
                int rank, const std::vector<int> &devices,
                const Data &inputIds, const Data &attentionMask,
                const Data &positionIds,
                const std::vector<float> &positionValues,
                std::vector<std::pair<Data*, Data*> > &localPastKeyValues,
                Data &hiddenStates,
                DFlashForwardOptions *options,
                DFlashForwardResult *result);

    protected:
        int hidden_size = 6656;
        int intermediate_size = 19968;
        int num_attention_heads = 32;
        int num_key_value_heads = 2;
        int head_dim = 128;
        int vocab_size = 202048;
        int sliding_window = 2048;
        float rms_norm_eps = 1e-5f;
        float post_norm_eps = 1e-8f;
        float qk_scale_factor = 3.87f;
        float output_multiplier = 0.19611613513818404f;
        float final_logit_softcapping = 20.0f;
        float rope_theta = 500000.0f;

        // 0 = sliding attention, 1 = full attention.
        std::vector<int> layer_types;
        std::vector<float> layer_rope_theta;

        std::map<int, std::pair<Data, Data> > ropeTables;
        bool prepared = false;

        bool dflashEnabled = false;
        bool dflashDraftPrepared = false;
        bool dflashTpPrepared = false;
        int dflashPreparedDevice = -1;
        int dflashCheckpointBlockSize = 16;
        int dflashRuntimeBlockSize = 16;
        int dflashLayers = 5;
        int dflashHeads = 32;
        int dflashKvHeads = 8;
        int dflashHeadDim = 128;
        int dflashIntermediateSize = 19968;
        int dflashMaskTokenId = 201818;
        int dflashConvGroupSize = 16;
        int dflashConvKernelSize = 2;
        int dflashSelectorRank = 256;
        int dflashSelectorTopK = 16;
        int dflashSlidingWindow = 2048;
        float dflashRmsNormEps = 1e-5f;
        float dflashRopeTheta = 500000.0f;
        std::vector<int> dflashTargetLayerIds;
        Data dflashRopeInvFreq;
        std::mutex dflashSessionMutex;
        std::map<const void*, std::unique_ptr<DFlashSession> > dflashSessions;
        long long dflashProposed = 0;
        long long dflashAccepted = 0;

        bool museTpPrepared = false;
        std::vector<int> museTpDevices;
        std::map<int, int> museTpRatios;
        std::mutex museTpPrepareMutex;
        PersistentWorkerGroup museTpWorkerGroup;
    };
}

#endif //FASTLLM_MUSE_GLIMMER_H
