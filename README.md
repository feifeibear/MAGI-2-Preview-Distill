# MAGI-2-Preview-Distill (Experimental)

**8-NFE No-CFG Step Distillation & Zero-Overhead LoRA In-Place Merge Tooling for `SandAI-org/MAGI-2-preview`**

> **Scope Notice**: This repository contains **distillation-only** training modules, sampling schedule, D2-v4 LoRA in-place merge & guard tooling, and evaluation scripts. Weight quantization (`MAGI-2-Preview-Quant`) and SM120 runtime acceleration (`MAGI-2-Preview-SM120`) are maintained in separate repositories.

## Three-Tier Verification Status

| Component | Current Repo HEAD Status | Historical 4×~72 GiB GPU (Author Report) | Open / Not Yet Accepted |
|---|---|---|---|
| `magi2_distill/sigmas.py` & `configs/stress_12_prompts.json` | **CPU-tested** (`unittest`: 6/6 pure-Python contract & internal-import checks) | Exact 9-node `knots_8_sigmas` snapped from 100-step `FlowUniPCMultistepScheduler(shift=7.0)` | — |
| `magi2_distill/merge_lora.py` (D2-v4) | **Frozen D2-v4 code** (SHA `048ba0ec...4207c`); requires PyTorch for runtime execution | **Engineering Gate PASSED** on 4×~72 GiB GPUs (author report): 224-layer in-place merge, preflight validation, canonical byte fingerprint, real `OffloadUtils.offload()/load()` 3-tuple backup refresh, cross-process sidecar manifest guard (explicit `manifest_path`) | **Numerical repeatability (Gate G2) OPEN**: `k=0` identical-input 1-NFE velocity self-difference ~2.1% amplifies to `0.305–0.357` at step 8; root cause & extra merge rounding not yet isolated |
| `magi2_distill/distill_modules.py`, `engine_v1.py`, `engine_v2.py` | **Internal imports resolved & AST-verified** (requires upstream `SandAI-org/MAGI-2-preview@f68a0f9b` + PyTorch) | Author 4×~72 GiB GPU v2 run (36 trajectories, Self-Forcing rollout, rank-32 LoRA, 49.25M params): 12/12 held-out stress prompts improved over v1 on proxy metrics (MSE `0.9680→0.8096`, Cos `0.6918→0.7415`, 16 kHz mono STFT Cos `0.6352→0.7046`, flash ratio `1.61%→0.67%`, 0% black frames); 448×256 10s Preview-only denoising ~`8.0 s` (**not** resident→MP4 E2E) | Joint distillation + quantization quality gate (**Q3**), blind human GSB, and 15s E2E real-time gate |
| `magi2_distill/eval_matrix.py` | **Internal imports resolved & AST-verified** | Historical 10-case smoke (5s/15s, 448×256–896×512, synthetic 0.5s-frame single-image I2V; native `12.5 fps`, `15s=185f/14.80s`, AAC `44.1 kHz`; 3 teacher runs skipped in script via `run_teacher=False` per prior record); generated with legacy `engine_v2` merge (not D2-v4 build) | Real-world uploaded I2V domain, full high-res teacher baselines, known badcases (small text `OPEN 24H`, dark/close-up edge softness, `i2v_448_10s_face` mild regression, residual ~1% flash on fast motion) |

## Exact 8-NFE Sampling Schedule & D2-v4 Merge API Usage

```python
from magi2_distill import get_8nfe_sigmas
from magi2_distill.merge_lora import (
    assert_merged_fingerprint,
    merge_lora_into_base_model,
    merge_lora_into_state_dict,
)

# 1. Exact 9-node knots_8_sigmas (shift=7.0, No-CFG single branch)
sigmas = get_8nfe_sigmas(7.0)
checkpoint_path = "lora_v2_8nfe.pt"  # LoRA delta/adapter checkpoint (rank=32, alpha=32)

# 2. Choose ONE merge entry point (either live model OR offline state_dict — NEVER merge twice into the same base):
# Option A: In-place merge on a loaded MAGI-2 Preview model (returns metadata dict, NOT int!)
meta = merge_lora_into_base_model(
    preview_model,
    checkpoint_path,
    verify=True,
    manifest_path="/path/to/shared_merge_manifest.json",  # explicit path required for cross-process guard
)
assert meta["merged_layers"] == 224
assert_merged_fingerprint(preview_model, expected_fp=meta["post_fp"])

# Option B (alternative to Option A): Offline state_dict merge (mutates state_dict in-place, returns metadata dict)
# meta = merge_lora_into_state_dict(
#     state_dict,
#     checkpoint_path,
#     verify=True,
#     manifest_path="/path/to/shared_merge_manifest.json",
# )
```

> **API Warning**: Do **not** confuse `magi2_distill.merge_lora` (D2-v4, returns metadata `dict` with `merged_layers`, `pre_fp`, `post_fp`, and refreshes `OffloadUtils` 3-tuple backups) with the legacy `engine_v2.merge_lora_into_base_model` helper (which returned `int`).

## Metric Caveats & Evaluation Boundaries

- **Global-luma SSIM proxy**: `compute_video_metrics` computes per-frame global luminance mean/variance SSIM approximation, **not** standard local sliding-window SSIM, and truncates to `min(len(ref), len(pred))` frames/audio samples.
- **Audio STFT & silence**: `compute_video_auto_judge` downmixes to 16 kHz mono for STFT cosine similarity; on extraction failure `load_frames_and_audio` zero-pads audio, which can conflate extraction failure with true silence (production gates must separate decode failure from real silence).
- **Not perceptual/real-time acceptance**: These proxy metrics do not establish perceptual equivalence, lip-sync quality, or full 15s end-to-end real-time acceptance.

## Running Self-Contained Pure-Python CPU Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

This runs **7 pure-Python contract, internal-import & doc-signature tests** with zero GPU or PyTorch dependency (it does not run training or PyTorch merge numerical tests). Note: `[project.optional-dependencies].runtime` lists minimal core libraries (`torch`, `numpy`, `einops`, `imageio`) and is **not** a standalone full inference environment — full execution also requires upstream `SandAI-org/MAGI-2-preview` requirements.

## Upstream Dependencies, License & Attribution

- **Code License**: Full **Apache License, Version 2.0** (see `LICENSE` and `NOTICE`).
- **Upstream Base Model**: `sand-ai/MAGI-2-preview` revision `2dea51b64db47ee5b4402d36fd90829a0c58913b` (Apache-2.0 per upstream HuggingFace Model Card).
- **Upstream Runtime Code**: `SandAI-org/MAGI-2-preview` commit `f68a0f9b` (provides `inference.common.offload_utils.OffloadUtils`, `inference.common.module_state_backup.ModuleStateBackup`, `inference.model.magi2_preview`, and `FlowUniPCMultistepScheduler`).
- **Historical Script Paths**: `engine_v1.py`, `engine_v2.py`, and `eval_matrix.py` retain container-default `/work` and `/models` CLI defaults for historical traceability; override via CLI flags or container mounts as needed.
