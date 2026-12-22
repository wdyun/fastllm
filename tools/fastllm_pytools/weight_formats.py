"""Checkpoint storage descriptions shared by inventory and capacity planning.

Encoding-specific normalization and capabilities belong here. Planners operate
on logical tensors and must not infer storage support from the model name.
"""
from dataclasses import dataclass
import re

@dataclass(frozen=True)
class Tensor:
    name: str
    shape: tuple
    bytes: int
    kind: str

    @property
    def preserve_source(self):
        """Already packed weights retain their encoded bytes on load."""
        return (self.kind == "EXL3" or self.kind == "INT4_GROUP" or
                self.kind.startswith("gguf:"))

    @property
    def supports_disk(self):
        # Disk linear currently requires a directly addressable source tensor.
        return self.kind != "EXL3"

    @property
    def calibration_override(self):
        """Optional GEMV probe for encodings not covered by the GGUF probes."""
        if self.kind == "EXL3" and len(self.shape) == 2:
            n, k = self.shape
            return -((self.bytes - 2 * (n + k)) * 16 // (n * k))
        return None


def _exl3_inventory(tensors):
    """Budget logical matrices with their original trellises and rotation scales."""
    by_name = {t.name: t for t in tensors}
    removed, logical, groups = set(), [], {}
    for tensor in tensors:
        if not tensor.name.endswith(".trellis"):
            continue
        prefix = tensor.name[:-8]
        su, sv, marker = (by_name.get(prefix + suffix) for suffix in (".suh", ".svh", ".mul1"))
        if tensor.kind != "I16" or len(tensor.shape) != 3 or not all((su, sv, marker)):
            raise ValueError("EXL3: incomplete matrix or unsupported codebook: " + prefix)
        k, n, words = tensor.shape[0] * 16, tensor.shape[1] * 16, tensor.shape[2]
        if (not k or not n or k % 128 or n % 128 or words not in (16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128) or
                su.kind != "F16" or sv.kind != "F16" or su.shape != (k,) or sv.shape != (n,) or
                su.bytes != k * 2 or sv.bytes != n * 2 or marker.kind != "I32" or marker.bytes != 4 or
                tensor.bytes != k * n * words // 128):
            raise ValueError("EXL3: invalid dimensions or bitrate: " + prefix)
        removed.update(prefix + suffix for suffix in (".trellis", ".suh", ".svh", ".mul1", ".scale", ".weight_scale", ".weight"))
        match = re.fullmatch(r"(.*\.wo_a)\.slice\.(\d+)", prefix)
        if match:
            groups.setdefault(match[1] + ".weight", []).append((int(match[2]), n, k, words, tensor.bytes + su.bytes + sv.bytes))
        else:
            logical.append(Tensor(prefix + ".weight", (n, k), tensor.bytes + su.bytes + sv.bytes, "EXL3"))
    if not logical:
        raise ValueError("EXL3 checkpoint contains no supported matrices")
    for name, slices in groups.items():
        slices.sort()
        _, n, k, words, size = slices[0]
        if [(i, ni, ki) for i, ni, ki, _, _ in slices] != [(i, n, k) for i in range(len(slices))]:
            raise ValueError("EXL3: inconsistent grouped projection: " + name)
        removed.add(name)
        same_bits = all(w == words for _, _, _, w, _ in slices)
        logical.append(Tensor(name, (len(slices), n, k), len(slices) * size if same_bits else len(slices) * n * k * 2, "EXL3" if same_bits else "BF16"))
    return [t for t in tensors if t.name not in removed] + logical


def _fractional_q4_inventory(metadata, tensors):
    """Fold Muse fractional Q4 packed rows and their affine metadata.

    The loader keeps these matrices packed as INT4_GROUP and never expands
    them during load, so the planner budgets the packed bytes plus scales and
    offsets instead of the dequantized matrix.
    """
    by_name = {t.name: t for t in tensors}
    removed, logical = set(), []
    for tensor in tensors:
        if not tensor.name.endswith(".weight_packed"):
            continue
        prefix = tensor.name[:-len(".weight_packed")]
        scale = by_name.get(prefix + ".weight_scale")
        offset = by_name.get(prefix + ".weight_offset")
        if scale is not None and offset is not None:
            shape = tensor.shape
            if (len(shape) != 2 or tensor.kind != "U8" or
                    scale.shape != offset.shape or
                    len(scale.shape) != 2 or scale.shape[0] != shape[0] or
                    scale.kind not in ("F16", "F32") or
                    offset.kind not in ("F16", "F32") or
                    not scale.bytes or not offset.bytes):
                raise ValueError("fractional_q4: invalid packed matrix " + prefix)
            logical.append(Tensor(prefix + ".weight",
                                  (shape[0], shape[1] * 2),
                                  tensor.bytes + scale.bytes + offset.bytes,
                                  "INT4_GROUP"))
            removed.update((tensor.name, scale.name, offset.name))
    return [tensor for tensor in tensors if tensor.name not in removed] + logical


def normalize_checkpoint(metadata, tensors):
    method = (metadata.get("quantization_config") or {}).get("quant_method")
    if method == "fractional_q4":
        tensors = _fractional_q4_inventory(metadata, tensors)
        if metadata.get("model_type") in ("muse_glimmer", "muse_glimmer_text"):
            # The native model currently loads only the text decoder and head.
            tensors = [t for t in tensors
                       if t.name.startswith("model.language_model.") or
                       t.name == "lm_head.weight" or t.name.startswith("lm_head.")]
        return tensors
    normalizer = {"exl3": lambda items: _exl3_inventory(items)}.get(method)
    return normalizer(tensors) if normalizer else tensors
