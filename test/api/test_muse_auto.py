"""Muse-Glimmer metadata-only auto planning and packed Q4 inventory."""
import io
import os
from contextlib import redirect_stdout
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from fastllm_pytools import auto_config as auto, hybrid_auto as memory
from fastllm_pytools.util import make_normal_parser
from fastllm_pytools.weight_formats import Tensor, normalize_checkpoint

GiB = 1 << 30


class MuseAutoTest(unittest.TestCase):
    def test_fractional_q4_inventory_keeps_packed_bytes_and_drops_vision(self):
        metadata = {
            "model_type": "muse_glimmer",
            "text_config": {"model_type": "muse_glimmer_text"},
            "quantization_config": {"quant_method": "fractional_q4"},
        }
        tensors = [
            Tensor("model.language_model.layers.0.mlp.down_proj.weight_packed",
                   (64, 32), 2048, "U8"),
            Tensor("model.language_model.layers.0.mlp.down_proj.weight_scale",
                   (64, 2), 256, "F16"),
            Tensor("model.language_model.layers.0.mlp.down_proj.weight_offset",
                   (64, 2), 256, "F16"),
            Tensor("model.language_model.norm.weight", (64,), 128, "BF16"),
            Tensor("model.vision_tower.layers.0.attn.q_proj.weight_packed",
                   (64, 32), 2048, "U8"),
        ]
        result = normalize_checkpoint(metadata, tensors)
        names = {t.name: t for t in result}
        self.assertEqual(set(names),
                         {"model.language_model.layers.0.mlp.down_proj.weight",
                          "model.language_model.norm.weight"})
        packed = names["model.language_model.layers.0.mlp.down_proj.weight"]
        self.assertEqual((packed.kind, packed.shape, packed.bytes),
                         ("INT4_GROUP", (64, 64), 2560))
        self.assertTrue(packed.preserve_source)

    def test_geometry_counts_local_state_and_global_kv(self):
        metadata = {
            "model_type": "muse_glimmer",
            "text_config": {
                "model_type": "muse_glimmer_text",
                "num_hidden_layers": 4,
                "hidden_size": 256,
                "intermediate_size": 512,
                "num_attention_heads": 8,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "sliding_window": 128,
                "max_position_embeddings": 65536,
                "vocab_size": 512,
                "layer_types": ["sliding_attention", "sliding_attention",
                                "sliding_attention", "full_attention"],
            },
        }
        model = memory.geometry(metadata, "float16", 0)
        self.assertEqual((model.family, model.layers, model.tp_kv_heads), ("muse", 4, 2))
        self.assertEqual(model.kv[:3], [0, 0, 0])
        self.assertGreater(model.kv[3], 0)
        self.assertGreater(model.state[0], 0)
        self.assertEqual(model.state[3], 0)

    def test_dense_muse_auto_prefers_two_card_tp(self):
        args = make_normal_parser("test").parse_args(["model", "--auto"])
        args.path = "model"
        args.auto = True
        args._auto_explicit = set()
        args.dtype = "int4g256"
        args.device, args.moe_device, args.tokens, args.max_batch = "", "", -1, -1
        args.chunked_prefill_size = "auto"
        args.moe_cuda_cache = "auto"
        args.moe_cpu_cache = "auto"
        args.moe_device_layers = "auto"
        args.ngram_device = "cpu"
        args.atype = "float16"
        args.kv_cache_dtype = "float16"
        model = memory.Geometry(
            "muse", 4, 65536, 256, 1, 1, 512,
            [1024, 1024, 1024, 1024], [1 << 20] * 4, 1, 2048, 4096,
            tp_kv_heads=2)
        costs = ([0] * 4, [GiB] * 4, 64 << 20, 64 << 20, 256 << 20, False)
        gpu = {d: {"total": 8 * GiB, "free": 8 * GiB} for d in (0, 1)}
        info = {d: {"sm": 40, "clock_khz": 1500000, "memory_bandwidth": 400e9,
                    "link_bandwidth": 12e9, "capability": 75} for d in (0, 1)}
        hardware = info, {(a, b): True for a in info for b in info}
        ram = {"total": 32 * GiB, "available": 32 * GiB}
        with patch.object(memory, "model_inputs", return_value=({}, [], model)), \
                patch.object(memory, "geometry", return_value=model), \
                patch.object(memory, "weight_costs", return_value=costs), \
                patch.object(auto, "cpu_threads", return_value=4), \
                patch("fastllm_pytools.util._cuda_device_count", return_value=2), \
                patch.dict(os.environ, {}, clear=True), redirect_stdout(io.StringIO()):
            result = auto.resolve(args, gpu.__getitem__, hardware=hardware, ram=ram)
        self.assertEqual((result["mode"], args.device, args.tp, args.max_batch),
                         ("tp", "cuda:0,1", "cuda:0,1", 1))
        self.assertEqual((args.atype, args.kv_cache_dtype, args.chunked_prefill_size),
                         ("float16", "float16", 4096))


if __name__ == "__main__":
    unittest.main()
