---
license: apache-2.0
base_model: sand-ai/MAGI-2-preview
base_model_revision: 2dea51b64db47ee5b4402d36fd90829a0c58913b
tags:
  - video-generation
  - audio-video-generation
  - step-distillation
  - lora-adapter
  - experimental
---

# MAGI-2-Preview 8-NFE No-CFG Distilled LoRA Adapter (v2, Experimental)

> **Important**: `lora_v2_8nfe.pt` is a **LoRA delta / adapter weight file ONLY — NOT a standalone merged base model**. It cannot run by itself and has **NOT been verified for generic HuggingFace PEFT or Diffusers direct loading**. Users must obtain the exact upstream base model weights and apply the D2-v4 in-place merge procedure from `feifeibear/MAGI-2-Preview-Distill`.

## Exact Artifact & Base Model Binding

| Field | Value |
|---|---|
| Adapter file | `lora_v2_8nfe.pt` |
| Exact file size | `197,150,877` bytes (~188.0 MiB) |
| Full SHA256 | `65e25c351713937f58d981e1a896ff8ebf6126b1f110046c0ffdc03a82d807cd` |
| Structure | 448 tensors across 224 target linear layers (`rank=32`, `alpha=32`, 49.25M params, including `CustomGroupedLinear` per-group targets) |
| Required base weights | `sand-ai/MAGI-2-preview` revision `2dea51b64db47ee5b4402d36fd90829a0c58913b` (Apache-2.0) |
| Required upstream code | `SandAI-org/MAGI-2-preview` commit `f68a0f9b` (Apache-2.0) |
| Merge & schedule tooling | `feifeibear/MAGI-2-Preview-Distill` (`magi2_distill/merge_lora.py` D2-v4 SHA `048ba0ecf15d293afea8c73560a71806205a3166979e359c3d6baf7c9fe4207c`) |

## Usage: Exact 8-NFE Schedule & D2-v4 In-Place Merge

```python
from magi2_distill import get_8nfe_sigmas
from magi2_distill.merge_lora import (
    assert_merged_fingerprint,
    merge_lora_into_base_model,
    merge_lora_into_state_dict,
)

# Exact 9-node knots_8_sigmas (shift=7.0, No-CFG single branch)
sigmas = get_8nfe_sigmas(7.0)
# [0.9998570084571838, 0.9807354211807251, 0.9543717503547668, 0.922400951385498,
#  0.87478107213974, 0.8107281923294067, 0.6997198462486267, 0.5109485983848572, 0.0]

checkpoint_path = "lora_v2_8nfe.pt"  # LoRA delta/adapter file (rank=32, alpha=32)

# Choose ONE entry point (live model OR offline state_dict — NEVER merge twice into the same base):
# Option A: Mutates preview_model in-place and returns a metadata dict (NOT legacy int!)
meta = merge_lora_into_base_model(
    preview_model,
    checkpoint_path,
    verify=True,
    manifest_path="/path/to/shared_merge_manifest.json",
)
assert meta["merged_layers"] == 224
assert_merged_fingerprint(preview_model, expected_fp=meta["post_fp"])

# Option B (alternative to Option A): Offline state_dict merge
# meta = merge_lora_into_state_dict(
#     state_dict,
#     checkpoint_path,
#     verify=True,
#     manifest_path="/path/to/shared_merge_manifest.json",
# )
```

## Verification Scope, Metric Caveats & Known Limitations

1. **Independently verified file/code & engineering scope**:
   - Adapter SHA256, 448-tensor / 224-layer structure, exact 9-node `knots_8_sigmas` alignment, and D2-v4 engineering regression (preflight validation, 224-layer canonical byte fingerprint, real `OffloadUtils.offload()/load()` 3-tuple backup refresh, and cross-process sidecar manifest guard when callers explicitly pass the same `manifest_path`).
2. **Author 4×~72 GiB GPU experimental scope (NOT final quality/real-time acceptance)**:
   - Trained at **448×256, 10s** on 36 offline 100-step CFG teacher trajectories with Self-Forcing rollout;
   - On 12 held-out 6-bucket stress prompts (448×256, 10s), author evaluation reports 12/12 improvement over v1 on proxy metrics (MSE `0.9680→0.8096`, Cos `0.6918→0.7415`, 16 kHz mono STFT Cos `0.6352→0.7046`, flash ratio `1.61%→0.67%`, 0% black frames).
3. **Metric Caveats**:
   - Reported SSIM is a per-frame **global luminance mean/variance SSIM proxy** (not standard local sliding-window SSIM) over `min(len(ref), len(pred))` frames/audio; STFT uses 16 kHz mono audio; legacy extraction failure zero-padding can conflate decode failure with real silence. These metrics do **not** constitute perceptual quality, lip-sync, or full-spec acceptance.
4. **Known Limitations & Open Gates**:
   - **Not equivalent to 100-step CFG teacher** and **not a final 15s real-time release**;
   - Small English text rendering (e.g., neon signage `OPEN 24H`) and dark/close-up fine edges remain softer than the 100-step teacher; fast-motion prompts can retain ~1% residual flash frames;
   - Multi-duration (5s/15s, native `12.5 fps`, `15s=185f/14.80s`), higher-resolution (640×384 / 896×512; 3 teacher baselines skipped in script via `run_teacher=False` per prior record), and synthetic 0.5s-frame single-image I2V runs are historical smoke checks only;
   - Multi-GPU BF16 run-to-run repeatability (Gate G2), joint distillation+quantization evaluation (Gate Q3), and blind human GSB evaluation remain open.

## License & Upstream Attribution

This LoRA adapter contribution (`lora_v2_8nfe.pt`) and accompanying documentation are released under the **Apache License, Version 2.0** (full text included in `LICENSE` and attribution in `NOTICE`), consistent with the upstream `sand-ai/MAGI-2-preview` (`2dea51b64db47ee5b4402d36fd90829a0c58913b`) Apache-2.0 license.
