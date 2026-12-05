"""
csc_vlm.m3  --  Matryoshka Multimodal Models (M3) support (pipeline v3.3)
=========================================================================

Why this exists (strategic review, 2026-11-13)
----------------------------------------------
Inference-time token dropping on a FROZEN model cannot create superposition
pressure: the maps are fixed, removing inputs removes evidence. The only regime in
which "fewer carriers -> more features per carrier" can be true is a model that
was TRAINED at the reduced budget. Matryoshka Multimodal Models (Cai, Yang, Gao,
Lee; ICLR 2025; arXiv 2405.17430) fine-tune LLaVA-1.5-7B so that the SAME weights
work at 576 / 144 / 36 / 9 / 1 visual tokens, with the loss averaged over the
scales. M3's operator is exactly our ``pool``:

    image_features = mm_projector(vision_tower(images))          # [576, 4096]
    F.avg_pool2d(features.view(24, 24, C), kernel=stride=24/sqrt(scale))

i.e. 2-D average pooling of the LM-input visual embeddings AFTER the projector
(``pool_groups_2d(24, 24, keep)`` builds the same kernel=stride groups for keep in
{1, 1/4, 1/16, 1/64, 1/576}). The pooled features are spliced into the sequence
and position ids run 0..T'-1 (contiguous), so M3 must be run with
``VLMHandle(positions="contiguous")``.

Checkpoint format
-----------------
``mucai/llava-v1.5-7b-m3`` is in the ORIGINAL LLaVA format (architectures
["LlavaLlamaForCausalLM"], 3 safetensors shards, 686 tensors, vocab 32000, the
CLIP tower included because M3 unfreezes it, mm_projector_type mlp2x_gelu), not the
HF ``LlavaForConditionalGeneration`` layout. The architecture is identical to
LLaVA-1.5-7B, so we load the HF skeleton of ``llava-hf/llava-1.5-7b-hf`` and copy
every M3 tensor into it under a strictly verified key map:

    original LLaVA                                   HF (transformers 4.x and 5.x)
    model.embed_tokens / layers.N / norm         ->  [model.]language_model[.model].*
    lm_head.weight                               ->  lm_head.weight | language_model.lm_head.weight
    model.mm_projector.{0,2}.*                   ->  [model.]multi_modal_projector.linear_{1,2}.*
    model.vision_tower.vision_tower.vision_model.*->  [model.]vision_tower[.vision_model].*

Both sides are reduced to a canonical name, so the map is version independent.
The loader refuses to proceed if any M3 tensor is unmapped, any HF parameter is
not covered, or a shape differs (the only allowed difference: the HF vocab is
padded to 32064 rows, M3 has 32000; the first 32000 rows are copied and the HF
padding rows -- <image> / <pad>, never read by the LM -- are kept).

Image preprocessing
-------------------
LLaVA-1.5 and M3 were trained and evaluated with ``image_aspect_ratio = "pad"``:
the image is padded to a square with the processor's mean colour (expand2square),
then resized to 336. The HF processor resizes the short edge and CENTRE-CROPS,
which cuts off the sides of wide images. ``pad_square_transform(processor)``
restores the training-time behaviour; use it for BOTH models in the contrast.
"""
from __future__ import annotations

import json
import os
import time
from typing import Callable, Dict, List, Optional, Tuple

import torch

__all__ = ["canonical_hf_key", "canonical_m3_key", "build_key_map", "load_m3_weights_into",
           "load_m3_llava", "expand2square", "pad_square_transform", "M3_SCALES"]

M3_SCALES = (576, 144, 36, 9, 1)          # LLaVA-1.5-M3 (24x24 CLIP grid)


# --------------------------------------------------------------------------- #
# canonical names
# --------------------------------------------------------------------------- #
def canonical_hf_key(k: str) -> Optional[str]:
    """HF LlavaForConditionalGeneration parameter name -> canonical name.
    Handles transformers 4.x (language_model.model.*, vision_tower.vision_model.*)
    and 5.x (model.language_model.*, model.vision_tower.*). None if not a weight we
    know how to place."""
    s = k
    if s.startswith("model."):
        s = s[len("model."):]
    if s.startswith("language_model."):
        s = s[len("language_model."):]
        if s.startswith("model."):
            s = s[len("model."):]
        if s.startswith("lm_head."):
            return "llm.lm_head." + s[len("lm_head."):]
        return "llm." + s
    if s.startswith("lm_head."):
        return "llm.lm_head." + s[len("lm_head."):]
    if s.startswith("multi_modal_projector."):
        s = s[len("multi_modal_projector."):]
        s = s.replace("linear_1.", "0.").replace("linear_2.", "2.")
        return "proj." + s
    if s.startswith("vision_tower."):
        s = s[len("vision_tower."):]
        if s.startswith("vision_model."):
            s = s[len("vision_model."):]
        return "vt." + s
    return None


def canonical_m3_key(k: str) -> Optional[str]:
    """Original-LLaVA (LlavaLlamaForCausalLM) tensor name -> canonical name."""
    if k == "lm_head.weight" or k.startswith("lm_head."):
        return "llm." + k
    if k.startswith("model.mm_projector."):
        return "proj." + k[len("model.mm_projector."):]
    if k.startswith("model.vision_tower."):
        s = k[len("model.vision_tower."):]
        while s.startswith("vision_tower."):
            s = s[len("vision_tower."):]
        if s.startswith("vision_model."):
            s = s[len("vision_model."):]
        return "vt." + s
    if k.startswith("model."):
        return "llm." + k[len("model."):]
    return None


def build_key_map(hf_keys: List[str], m3_keys: List[str]) -> Tuple[Dict[str, str], List[str], List[str]]:
    """Returns (m3_key -> hf_key, unmapped_m3_keys, uncovered_hf_keys)."""
    hf_by_canon: Dict[str, str] = {}
    for k in hf_keys:
        c = canonical_hf_key(k)
        if c is None:
            continue
        if c in hf_by_canon:
            raise RuntimeError(f"two HF parameters reduce to the same canonical name {c!r}: "
                               f"{hf_by_canon[c]!r} and {k!r}")
        hf_by_canon[c] = k
    mapping: Dict[str, str] = {}
    unmapped = []
    for k in m3_keys:
        c = canonical_m3_key(k)
        if c is None or c not in hf_by_canon:
            unmapped.append(k)
        else:
            mapping[k] = hf_by_canon[c]
    covered = set(mapping.values())
    uncovered = [k for k in hf_keys if k not in covered]
    return mapping, unmapped, uncovered


# --------------------------------------------------------------------------- #
# loading
# --------------------------------------------------------------------------- #
_VOCAB_ROWS = ("llm.embed_tokens.weight", "llm.lm_head.weight")


def _resolve_m3_dir(m3_id: str) -> str:
    """Local directory with the M3 shards, downloading (safetensors + json) if needed."""
    if os.path.isdir(m3_id):
        return m3_id
    from huggingface_hub import snapshot_download
    return snapshot_download(m3_id, allow_patterns=["*.safetensors", "*.json"])


def _shard_files(m3_dir: str) -> List[str]:
    idx = os.path.join(m3_dir, "model.safetensors.index.json")
    if os.path.exists(idx):
        with open(idx, encoding="utf-8") as f:
            wm = json.load(f)["weight_map"]
        files = sorted(set(wm.values()))
    else:
        files = sorted(fn for fn in os.listdir(m3_dir) if fn.endswith(".safetensors"))
    if not files:
        raise FileNotFoundError(f"no safetensors shards under {m3_dir}")
    return [os.path.join(m3_dir, fn) for fn in files]


@torch.no_grad()
def load_m3_weights_into(model, m3_id_or_dir: str, *, strict: bool = True, verbose: bool = True) -> Dict:
    """Copy every tensor of an original-format LLaVA/M3 checkpoint into an HF
    LlavaForConditionalGeneration ``model`` (already built from the matching base, e.g.
    llava-hf/llava-1.5-7b-hf). Verifies the key map and every shape. Returns a report."""
    from safetensors import safe_open
    t0 = time.time()
    m3_dir = _resolve_m3_dir(m3_id_or_dir)
    files = _shard_files(m3_dir)
    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    targets = {**buffers, **params}
    m3_keys: List[str] = []
    for fn in files:
        with safe_open(fn, framework="pt") as f:
            m3_keys.extend(list(f.keys()))
    mapping, unmapped, uncovered = build_key_map(list(targets.keys()), m3_keys)
    # buffers that are not weights (e.g. rotary inv_freq, position_ids) are legitimately absent
    uncovered_params = [k for k in uncovered if k in params]
    report = {"m3_source": m3_id_or_dir, "m3_dir": m3_dir, "n_m3_tensors": len(m3_keys),
              "n_mapped": len(mapping), "unmapped_m3_keys": unmapped,
              "uncovered_hf_params": uncovered_params, "vocab_rows_copied": {}, "max_abs_change": {}}
    if strict and (unmapped or uncovered_params):
        raise RuntimeError("M3 -> HF key map is not a bijection on the weights:\n"
                           f"  unmapped M3 tensors ({len(unmapped)}): {unmapped[:8]}{' ...' if len(unmapped) > 8 else ''}\n"
                           f"  uncovered HF params ({len(uncovered_params)}): {uncovered_params[:8]}"
                           f"{' ...' if len(uncovered_params) > 8 else ''}")
    watch = {"proj.0.weight", "llm.layers.0.self_attn.q_proj.weight", "vt.encoder.layers.0.mlp.fc1.weight"}
    n_copied = 0
    for fn in files:
        with safe_open(fn, framework="pt") as f:
            for k in f.keys():
                if k not in mapping:
                    continue
                dst = targets[mapping[k]]
                if dst.is_meta:
                    raise RuntimeError(f"OFFLOADED: target parameter {mapping[k]} is on the meta device "
                                       "(model partly offloaded by device_map='auto'); load on one GPU or "
                                       "use --multi-gpu")
                src = f.get_tensor(k)
                canon = canonical_m3_key(k)
                if tuple(src.shape) != tuple(dst.shape):
                    if canon in _VOCAB_ROWS and src.dim() == 2 and dst.dim() == 2 \
                            and src.shape[1] == dst.shape[1] and src.shape[0] < dst.shape[0]:
                        n = int(src.shape[0])
                        before = dst[:n].float().abs().mean().item()
                        dst[:n].copy_(src.to(dst.dtype))
                        report["vocab_rows_copied"][mapping[k]] = {"copied": n, "kept_padding_rows": int(dst.shape[0] - n),
                                                                   "mean_abs_before": before,
                                                                   "mean_abs_after": dst[:n].float().abs().mean().item()}
                        n_copied += 1
                        continue
                    raise RuntimeError(f"shape mismatch for {k} -> {mapping[k]}: {tuple(src.shape)} vs {tuple(dst.shape)}")
                if canon in watch:
                    report["max_abs_change"][mapping[k]] = float((dst.float().cpu() - src.float().cpu()).abs().max())
                dst.copy_(src.to(dst.dtype))
                n_copied += 1
    report["n_copied"] = n_copied
    report["seconds"] = time.time() - t0
    if n_copied != len(mapping):
        raise RuntimeError(f"copied {n_copied} tensors but mapped {len(mapping)}")
    if verbose:
        print(f"[m3] loaded {n_copied}/{len(m3_keys)} tensors from {m3_dir} in {report['seconds']:.0f}s; "
              f"unmapped={len(unmapped)} uncovered={len(uncovered_params)}; "
              f"max|change| vs base: " + ", ".join(f"{k.split('.')[-3]}={v:.3g}" for k, v in report["max_abs_change"].items()))
    return report


def load_m3_llava(m3_id: str = "mucai/llava-v1.5-7b-m3", base_id: str = "llava-hf/llava-1.5-7b-hf",
                  dtype: torch.dtype = torch.float32, verbose: bool = True, **from_pretrained_kw):
    """Build the HF LLaVA-1.5-7B skeleton (+ processor) and load the M3 weights into it.
    Returns (model, processor, report). ``from_pretrained_kw`` (device_map, attn_implementation,
    trust_remote_code) go to the skeleton's from_pretrained."""
    from transformers import AutoProcessor, LlavaForConditionalGeneration
    processor = AutoProcessor.from_pretrained(base_id, trust_remote_code=True)
    kw = dict(from_pretrained_kw)
    try:
        model = LlavaForConditionalGeneration.from_pretrained(base_id, dtype=dtype, **kw)
    except TypeError:
        model = LlavaForConditionalGeneration.from_pretrained(base_id, torch_dtype=dtype, **kw)
    if kw.get("device_map") is not None:
        from .vlm import assert_on_gpus
        assert_on_gpus(model, f"{base_id} (skeleton for {m3_id})")   # before copying into meta tensors
    report = load_m3_weights_into(model, m3_id, strict=True, verbose=verbose)
    report["base_id"] = base_id
    model.eval()
    return model, processor, report


# --------------------------------------------------------------------------- #
# LLaVA-1.5 image padding
# --------------------------------------------------------------------------- #
def expand2square(pil_img, background_color):
    """LLaVA-1.5 ``expand2square`` (llava/mm_utils.py): pad to a square with the mean
    colour, centred. Returns the image unchanged if it is already square."""
    from PIL import Image
    width, height = pil_img.size
    if width == height:
        return pil_img
    if width > height:
        result = Image.new(pil_img.mode, (width, width), background_color)
        result.paste(pil_img, (0, (width - height) // 2))
        return result
    result = Image.new(pil_img.mode, (height, height), background_color)
    result.paste(pil_img, ((height - width) // 2, 0))
    return result


def pad_square_transform(processor) -> Callable:
    """expand2square with the processor's image_mean as fill (what LLaVA-1.5 does when
    image_aspect_ratio == "pad")."""
    ip = getattr(processor, "image_processor", processor)
    mean = getattr(ip, "image_mean", None) or (0.48145466, 0.4578275, 0.40821073)   # CLIP defaults
    fill = tuple(int(255 * float(x)) for x in mean)

    def pad_square(image):
        if not hasattr(image, "size"):          # ndarray / tensor inputs: leave to the processor
            return image
        img = image.convert("RGB") if image.mode != "RGB" else image
        return expand2square(img, fill)
    pad_square.__name__ = "pad_square"
    return pad_square
