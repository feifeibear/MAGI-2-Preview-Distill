# MAGI-2-Preview-Distill (Experimental)

**8-NFE No-CFG Step Distillation & Zero-Overhead LoRA In-Place Merge Tooling for `SandAI-org/MAGI-2-preview`**

> **Scope Notice**: This repository contains **distillation-only** training modules, sampling schedule, in-place LoRA merge & OffloadUtils backup-refresh tooling, and evaluation scripts. Weight quantization (`MAGI-2-Preview-Quant`) and SM120 runtime acceleration (`MAGI-2-Preview-SM120`) are maintained in separate repositories.


## Pretrained Weights (HuggingFace)

- **LoRA Adapter Repository**: [https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA](https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA) (`revision`: `ade73b85d77057a6911169579f0d3195ee3e2a8d`)
- **Artifact**: `lora_v2_8nfe.pt` (`197,150,877` bytes, SHA256 `65e25c351713937f58d981e1a896ff8ebf6126b1f110046c0ffdc03a82d807cd`, Apache-2.0) — LoRA delta/adapter only; merge into `sand-ai/MAGI-2-preview@2dea51b64db47ee5b4402d36fd90829a0c58913b` using `magi2_distill.merge_lora`.

## Distillation Results: 100-Step CFG Teacher vs Undistilled 8-NFE vs v2 8-NFE Distilled

> All GPU numbers below are **author experimental results on 4×~72 GiB GPUs (CP=EP=4, BF16 Preview-only denoising time, NOT resident→MP4 E2E)**. Reported SSIM is the script global-luminance SSIM proxy, and STFT uses 16 kHz mono audio (see *Metric Caveats* below).

### 1. 12-Prompt 6-Bucket Held-Out T2V Stress Benchmark (448×256, 10s)

Across all **12/12** unseen prompts spanning 6 buckets (`face_hand`, `text_render`, `fast_motion`, `camera_move`, `lighting_vfx`, `low_light`), v2 8-NFE (Self-Forcing rollout + zero-overhead 224-layer merge) monotonically improves over both undistilled 8-NFE and v1:

| Configuration | Preview Denoise Time (448×256, 10s) | Speedup vs Teacher | Latent MSE ↓ | Latent Cos ↑ | Global SSIM Proxy ↑ | 16 kHz STFT Cos ↑ | Flash Ratio ↓ | Black Frames |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **100-Step CFG Teacher (200 NFE)** | ~194.7 s | 1.0× | 0 (ref) | 1.0000 | 1.0000 | 1.0000 | — | 0% |
| **v1 8-NFE Distilled (No CFG)** | ~8.47 s | ~22.7× | 0.9680 | 0.6918 | 0.4747 | 0.6352 | 1.61% | 0% |
| **v2 8-NFE Distilled Merged (No CFG)** | **~8.00 s** | **~24.1×** | **0.8096 (-16.4%)** | **0.7415** | **0.4856** | **0.7046** | **0.67% (-58.4%)** | **0%** |

### 2. Multi-Duration (5s/15s) × Multi-Resolution (448×256, 640×384, 896×512) × Single-Image I2V Matrix

Generated from `magi2_distill/eval_matrix.py` (historical smoke matrix; native `12.5 fps`, `5s=61f/4.88s`, `10s=125f/10.00s`, `15s=185f/14.80s`, AAC `44.1 kHz`; 4 I2V cases use synthetic 0.5s frames from held-out teacher videos; 3 high-res teacher baselines skipped via `run_teacher=False`):

| Case ID | Spec / Task | 100-Step CFG Teacher | v2 8-NFE Denoise | Speedup | Latent Cos (u8 → v2) | Global SSIM Proxy (u8 → v2) | 16 kHz STFT Cos (u8 → v2) | Flash Ratio (u8 → v2) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dur_5s_sailboat` | 448×256, 5s T2V | 109.23s | 4.46s | 24.5× | 0.6290 → **0.7917** | 0.4469 → **0.4602** | 0.8144 → **0.9405** | 0.00% → **0.00%** |
| `dur_15s_sailboat` | 448×256, 15s T2V | 335.76s | 13.60s | 24.7× | 0.6352 → **0.8824** | 0.7490 → **0.8711** | 0.7148 → **0.9271** | 0.00% → **0.00%** |
| `dur_15s_frisbee` | 448×256, 15s T2V | 335.83s | 13.64s | 24.6× | 0.6211 → **0.7380** | 0.3190 → **0.6668** | 0.8470 → **0.8759** | 3.26% → **1.09%** |
| `res_640x384_5s_craftsman` | 640×384, 5s T2V | 234.72s | 9.44s | 24.9× | 0.4991 → **0.7288** | 0.4384 → **0.6396** | N/A (silent teacher) | 0.00% → **0.00%** |
| `res_640x384_10s_dancer` | 640×384, 10s T2V | N/A (script skip) | 20.89s | N/A | N/A | N/A | N/A | 0.00% → **0.00%** |
| `res_896x512_5s_sailboat` | 896×512, 5s T2V | N/A (script skip) | 19.20s | N/A | N/A | N/A | N/A | 1.67% → **0.00%** |
| `i2v_448_10s_face` | 448×256, 10s I2V | 228.40s | 9.28s | 24.6× | 0.7211 → **0.7113** | 0.5240 → **0.5127** | 0.5002 → **0.8359** | 1.61% → **0.00%** |
| `i2v_448_10s_motion` | 448×256, 10s I2V | 228.46s | 9.28s | 24.6× | 0.6613 → **0.7925** | 0.3697 → **0.5328** | 0.7510 → **0.8938** | 11.29% → **0.81%** |
| `i2v_448_10s_lowlight` | 448×256, 10s I2V | 228.50s | 9.25s | 24.7× | 0.9242 → **0.9699** | 0.9633 → **0.9802** | 0.6278 → **0.9277** | 0.00% → **0.00%** |
| `i2v_896x512_5s_car` | 896×512, 5s I2V | N/A (script skip) | 20.66s | N/A | N/A | N/A | N/A | 0.00% → **0.00%** |

### 3. Visual Side-by-Side Keyframe Comparisons

#### T2V — 448×256, 15s (Left → Right: 100-Step CFG Teacher | Undistilled 8-NFE | v2 8-NFE Distilled)
![T2V 448x256 15s Sailboat](assets/t2v_448x256_15s_sailboat_compare.jpg)

#### T2V — 640×384, 5s (Left → Right: 100-Step CFG Teacher | Undistilled 8-NFE | v2 8-NFE Distilled)
![T2V 640x384 5s Craftsman](assets/t2v_640x384_5s_craftsman_compare.jpg)

#### T2V — 896×512, 5s (Left → Right: Undistilled 8-NFE | v2 8-NFE Distilled; teacher skipped via `run_teacher=False`)
![T2V 896x512 5s Sailboat](assets/t2v_896x512_5s_sailboat_compare.jpg)

#### Single-Image I2V — 448×256, 10s Fast Motion (Left → Right: 100-Step CFG Teacher | Undistilled 8-NFE | v2 8-NFE Distilled; flash reduced 11.29% → 0.81%)
![I2V 448x256 10s Motion](assets/i2v_448x256_10s_motion_compare.jpg)

#### Single-Image I2V — 896×512, 5s (Left → Right: Undistilled 8-NFE | v2 8-NFE Distilled; teacher skipped via `run_teacher=False`)
![I2V 896x512 5s Car](assets/i2v_896x512_5s_car_compare.jpg)

## Three-Tier Verification Status

| Component | Current Repo HEAD Status | Historical 4×~72 GiB GPU (Author Report) | Open / Not Yet Accepted |
|---|---|---|---|
| `magi2_distill/sigmas.py` & `configs/stress_12_prompts.json` | **CPU-tested** (`unittest`: 6/6 pure-Python contract & internal-import checks) | Exact 9-node `knots_8_sigmas` snapped from 100-step `FlowUniPCMultistepScheduler(shift=7.0)` | — |
| `magi2_distill/merge_lora.py` | **Frozen merge helper** (SHA `048ba0ec...4207c`); requires PyTorch for runtime execution | **Lifecycle & offload regression verified** on 4×~72 GiB GPUs (author report): 224-layer in-place merge, preflight validation, canonical byte fingerprint, real `OffloadUtils.offload()/load()` 3-tuple backup refresh, cross-process sidecar manifest guard (explicit `manifest_path`) | **Multi-GPU numerical repeatability open**: `k=0` identical-input 1-NFE velocity self-difference ~2.1% amplifies to `0.305–0.357` at step 8; root cause & extra merge rounding not yet isolated |
| `magi2_distill/distill_modules.py`, `engine_v1.py`, `engine_v2.py` | **Internal imports resolved & AST-verified** (requires upstream `SandAI-org/MAGI-2-preview@f68a0f9b` + PyTorch) | Author 4×~72 GiB GPU v2 run (36 trajectories, Self-Forcing rollout, rank-32 LoRA, 49.25M params): 12/12 held-out stress prompts improved over v1 on proxy metrics (MSE `0.9680→0.8096`, Cos `0.6918→0.7415`, 16 kHz mono STFT Cos `0.6352→0.7046`, flash ratio `1.61%→0.67%`, 0% black frames); 448×256 10s Preview-only denoising ~`8.0 s` (**not** resident→MP4 E2E) | Joint distillation + quantization evaluation, blind human GSB, and 15s E2E real-time gate |
| `magi2_distill/eval_matrix.py` | **Internal imports resolved & AST-verified** | Historical 10-case smoke (5s/15s, 448×256–896×512, synthetic 0.5s-frame single-image I2V; native `12.5 fps`, `15s=185f/14.80s`, AAC `44.1 kHz`; 3 teacher runs skipped in script via `run_teacher=False` per prior record); generated with legacy `engine_v2` merge (not the newer merge helper build) | Real-world uploaded I2V domain, full high-res teacher baselines, known badcases (small text `OPEN 24H`, dark/close-up edge softness, `i2v_448_10s_face` mild regression, residual ~1% flash on fast motion) |

## Exact 8-NFE Sampling Schedule & In-Place LoRA Merge API Usage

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

> **API Warning**: Do **not** confuse `magi2_distill.merge_lora` (returns metadata `dict` with `merged_layers`, `pre_fp`, `post_fp`, and refreshes `OffloadUtils` 3-tuple backups) with the legacy `engine_v2.merge_lora_into_base_model` helper (which returned `int`).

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
