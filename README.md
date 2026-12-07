# MAGI-2-Preview-Distill (Experimental)

**8-NFE No-CFG Step Distillation & Zero-Overhead LoRA In-Place Merge Tooling for `SandAI-org/MAGI-2-preview`**

> **Scope Notice**: This repository contains **distillation-only** training modules, sampling schedule, in-place LoRA merge & OffloadUtils backup-refresh tooling, and evaluation scripts. Weight quantization (`MAGI-2-Preview-Quant`) and SM120 runtime acceleration (`MAGI-2-Preview-SM120`) are maintained in separate repositories.


## Pretrained Weights (HuggingFace)

- **LoRA Adapter Repository**: [https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA](https://huggingface.co/feifeibear/MAGI-2-Preview-Distill-LoRA) (`revision`: `e77d6a3b3cc3426ddce2b820b276314430cb5533`)
- **Artifact**: `lora_v2_8nfe.pt` (`197,150,877` bytes, SHA256 `65e25c351713937f58d981e1a896ff8ebf6126b1f110046c0ffdc03a82d807cd`, Apache-2.0) — LoRA delta/adapter only; merge into `sand-ai/MAGI-2-preview@2dea51b64db47ee5b4402d36fd90829a0c58913b` using `magi2_distill.merge_lora`.

## 1080p/10s End-to-End Latency Comparison: Pre-Distillation vs. Post-Distillation (8× RTX PRO 6000 Blackwell)

Unified task: **1080p / 10 s T2V with audio** (`1920×1088`, 249 frames @ 25 fps, AAC 44.1 kHz, fixed public prompt `assets/sample_000.txt`, `seed=42`, Preview `896×512` → Refiner `1920×1088` 5-step CFG) measured on **8× NVIDIA RTX PRO 6000 Blackwell Server Edition (SM120)**. Pre-distillation baselines are from [`MAGI-2-Preview-SM120`](https://github.com/feifeibear/MAGI-2-Preview-SM120) (warm ready-to-MP4 request); post-distillation is measured under the same prompt/seed/resolution with `lora_v2_8nfe.pt` merged in-place (224 layers) + 8-NFE single-branch No-CFG Preview + native 5-step CFG Refiner (warm steady-state run #2; cold run #1 = `240.35 s`).

| Configuration | Preview Steps / NFE | Pre-Preview | Preview Denoise | Refiner (5-step CFG) | VAE Decode (+ Mux) | **End-to-End (Ready → MP4)** | **Speedup vs. Baseline** | **Speedup vs. Fastest Pre-Distill** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Pre-Distill `baseline`** (BF16, CP8/EP8, FA2) | 100 steps CFG (200 NFE) | 104.11 s | 434.34 s | 89.59 s | 523.70 s | **1,158.25 s** | 1.00× | 0.28× |
| **Pre-Distill `usp-ep4-bf16`** (FA2 + FP8 MoE + U4×R2 + EP4 + Chunked VAE + GPU Qwen) | 100 steps CFG (200 NFE) | 15.57 s | 266.24 s | 85.67 s | 24.60 s | **397.19 s** | 2.92× | 0.83× |
| **Pre-Distill `balanced`** (Fastest Pre-Distill: Sage2 + FP8 MoE/Dense + U4×R2 + EP4) | 100 steps CFG (200 NFE) | 8.08 s | 206.15 s | 85.70 s | 25.00 s | **329.87 s** | 3.51× | 1.00× |
| **Post-Distill `8-NFE + SM120`** (Merged `lora_v2_8nfe.pt` + FA2 + FP8 MoE + U8 + EP4 + Chunked VAE + GPU Qwen) | **8 steps No-CFG (8 NFE)** | **5.37 s** | **11.14 s** *(39.0× vs. baseline)* | **84.62 s** *(64.7% of total)* | **24.73 s** *(+ 3.47 s mux)* | **130.87 s** *(incl. 1.54 s switch)* | **8.85×** | **2.52×** *(3.03× vs. `usp-ep4-bf16`)* |

> **Key Takeaways & Scope**:
> - **Preview is no longer the bottleneck**: 8-NFE distillation reduces 1080p Preview denoising from `434.34 s` (`baseline`) / `266.24 s` (`usp-ep4-bf16`) / `206.15 s` (`balanced`) down to **`11.14 s`** (`39.0×` / `23.9×` / `18.5×` faster).
> - **End-to-end 1080p/10s drops to `130.87 s`** (`8.85×` faster than `baseline`, `2.52×` faster than pre-distillation `balanced`; peak GPU memory `36.93 GiB` alloc / `55.81 GiB` reserved per rank; output verified via `ffprobe`: `1920×1088`, 249 frames @ 25 fps, AAC 44.1 kHz stereo, `10.00 s`).
> - **Remaining bottleneck**: The un-distilled 5-step CFG Refiner accounts for **`84.62 s` (64.7%)** and VAE decode + mux for **`28.20 s` (21.5%)**. Further 1080p acceleration requires Refiner step distillation (e.g., 2–3 NFE single-branch), Refiner quantization, and VAE optimization. Human visual/audio blind evaluation on 1080p outputs is still pending.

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

### 3. Visual Side-by-Side Keyframe Comparisons (Historical Author Results, Legacy Engine)

> **Scope & Provenance**: All keyframes below are extracted from historical single-stream / side-by-side MP4s generated by the legacy `engine_v2` merge build on 4×~72 GiB GPUs (author report; **not** re-run on this split repository HEAD). Timings are **Preview-only denoising wall times** (not end-to-end resident→MP4). All single-stream MP4s use native `12.5 fps` (`5s=61f/4.88s`, `10s=125f/10.00s`, `15s=185f/14.80s`) with `44.1 kHz` AAC audio (zero fps retiming). Cases without a same-spec teacher baseline are explicitly marked `N/A (run_teacher=False)`.

#### Case 1: T2V — 448×256, nominal 15s (`185f @ 12.5 fps = 14.80s`, AAC 44.1 kHz)
- **Prompt** (`seed=8102`): *"A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples."*
- **Preview Denoise Time**: Teacher 100-step CFG `335.76s` | Undistilled 8-NFE `14.28s` | v2 8-NFE `13.60s` (`24.7×`)
- **Source Single-Stream MP4 SHA256**: Teacher `c04f2375...a7450` | u8 `516a987b...8a0b6c` | v2 `d2c942c6...85e6199`
- **Left → Right**: 100-Step CFG Teacher | Undistilled 8-NFE | v2 8-NFE Distilled

![T2V 448x256 15s Sailboat](assets/t2v_448x256_15s_sailboat_compare.jpg)

#### Case 2: T2V — 640×384, nominal 5s (`61f @ 12.5 fps = 4.88s`, AAC 44.1 kHz; teacher audio silent → STFT N/A)
- **Prompt** (`seed=8201`): *"Close-up portrait of an elderly craftsman's weathered hands carefully carving a small wooden bird with a chisel, warm workshop light."*
- **Preview Denoise Time**: Teacher 100-step CFG `234.72s` | Undistilled 8-NFE `9.44s` | v2 8-NFE `9.44s` (`24.9×`)
- **Source Single-Stream MP4 SHA256**: Teacher `6d012427...6c37b` | u8 `24723392...3f141` | v2 `32ee6733...5506`
- **Left → Right**: 100-Step CFG Teacher | Undistilled 8-NFE | v2 8-NFE Distilled

![T2V 640x384 5s Craftsman](assets/t2v_640x384_5s_craftsman_compare.jpg)

#### Case 3: T2V — 896×512, nominal 5s (`61f @ 12.5 fps = 4.88s`, AAC 44.1 kHz; teacher N/A — skipped via `run_teacher=False`)
- **Prompt** (`seed=8203`): *"A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples."*
- **Preview Denoise Time**: Teacher `N/A` | Undistilled 8-NFE `19.18s` | v2 8-NFE `19.20s`
- **Source Single-Stream MP4 SHA256**: u8 `440fdc23...524e1` | v2 `bc4a3419...06c36`
- **Left → Right**: Undistilled 8-NFE | v2 8-NFE Distilled

![T2V 896x512 5s Sailboat](assets/t2v_896x512_5s_sailboat_compare.jpg)

#### Case 4: Single-Image I2V — 448×256, 10s Fast Motion (`125f @ 12.5 fps = 10.00s`, AAC 44.1 kHz; synthetic 0.5s ref frame)
- **Prompt** (`seed=8302`): *"<Figure 1> The golden retriever leaps forward energetically across the sunlit green lawn to catch the red frisbee as water droplets spray."*
- **Preview Denoise Time**: Teacher 100-step CFG `228.46s` | Undistilled 8-NFE `9.27s` | v2 8-NFE `9.28s` (`24.6×`; flash reduced `11.29% → 0.81%`)
- **Reference PNG SHA256**: `2339a4f7b0531604418cab5faee3282952adaaf08aa03e01f7cf1a2d51ca51e2`
- **Source Single-Stream MP4 SHA256**: Teacher `7b33e78d...630e4e` | u8 `b4cba1c9...503ae3` | v2 `675f7edf...9eafa35`

| Synthetic I2V Reference Frame | Side-by-Side (Teacher, Undistilled 8-NFE, v2 8-NFE) |
|---|---|
| ![I2V Motion Ref](assets/i2v_448x256_10s_motion_ref.png) | ![I2V 448x256 10s Motion](assets/i2v_448x256_10s_motion_compare.jpg) |

#### Case 5: Single-Image I2V — 896×512, nominal 5s (`61f @ 12.5 fps = 4.88s`, AAC 44.1 kHz; synthetic 0.5s ref frame; teacher N/A)
- **Prompt** (`seed=8304`): *"<Figure 1> Smooth cinematic camera orbits slowly around the vintage red sports car on the coastal cliff road as ocean waves crash below at sunset."*
- **Preview Denoise Time**: Teacher `N/A (run_teacher=False)` | Undistilled 8-NFE `20.67s` | v2 8-NFE `20.66s`
- **Reference PNG SHA256**: `6b2ce9b040e567cffa81deda478ec8f353eaf4a904b9f2bfee44261298dff9e7`
- **Source Single-Stream MP4 SHA256**: u8 `ecfd2cc4...ce1e66` | v2 `0da3c924...053007`

| Synthetic I2V Reference Frame | Side-by-Side (Undistilled 8-NFE, v2 8-NFE) |
|---|---|
| ![I2V Car Ref](assets/i2v_896x512_5s_car_ref.png) | ![I2V 896x512 5s Car](assets/i2v_896x512_5s_car_compare.jpg) |

### 4. Known Badcases & Limitations (Preserved Transparently)
- **Small English text rendering** (e.g., neon signage `OPEN 24H` in the 12-prompt stress suite): character edges remain softer than the 100-step CFG teacher.
- **Dark / close-up fine textures**: high-contrast edges can appear slightly softer at 8 NFE.
- **Single-image I2V face/hand mild regression** (`i2v_448_10s_face`): latent Cos `0.7211 → 0.7113`, global SSIM proxy `0.5240 → 0.5127` (v2 was trained on T2V trajectories only; training background noted without claiming sole root cause).
- **Residual fast-motion flash frames**: `dur_15s_frisbee` retains `1.09%` and `i2v_448_10s_motion` retains `0.81%` flash frames.
- **Scope of "effective"**: evaluated cases and metrics show few-step (8-NFE) improvement over undistilled 8-NFE and ~24× Preview denoising speedup — **not** per-case uniform gains, lossless equivalence to 100-step CFG, full-spec coverage, or end-to-end 15s real-time acceptance.

## Three-Tier Verification Status

| Component | Current Repo HEAD Status | Historical 4×~72 GiB GPU (Author Report) | Open / Not Yet Accepted |
|---|---|---|---|
| `magi2_distill/sigmas.py` & `configs/stress_12_prompts.json` | **CPU-tested** (`unittest`: 7/7 pure-Python contract, internal-import & doc-signature checks) | Exact 9-node `knots_8_sigmas` snapped from 100-step `FlowUniPCMultistepScheduler(shift=7.0)` | — |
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

## Experimental CPU Contracts & Evaluation Tooling

In addition to the 8-NFE Preview distillation pipeline and `merge_lora` helper above, this repository includes two self-contained, CPU-verified specification/tooling modules (zero GPU or PyTorch dependency):

- **`magi2_distill.refiner_contract`**: Canonical 120-target specification for the 30-layer MAGI-2 Refiner (`block.layers.{i}.attention.{linear_qkv,linear_proj}.weight` and `block.layers.{i}.mlp.{up_gate_proj,down_proj}.weight`, distinguishing `NativeMoELinear` `[3, out, in]` / flattened `[3*out, in]` on `mm_layers=[0,1,28,29]` from `BaseLinear` on layers `2..27`; `57,008,640` shared-2D residual params vs `72,210,944` native 3D per-modality params at `rank=32`), merge-admission identity comparator (`merge_admission` vs `schema_only`), and callback-level `conditional_only` vs `native_cfg` forward-count contract. **Scope note**: Pure-Python CPU contract specification only; does not yet include trained Refiner LoRA weights, PyTorch `model.forward` hooks, or GPU backward/merge execution.
- **`magi2_distill.blind_eval_kit`**: Deterministic 24-pair blind evaluation schedule builder (decoupling public playback order from CSPRNG-keyed HMAC-SHA256 Left/Right assignment) and `N=3` pairwise GSB screening aggregator with strict `"OK"|"FAILED"` per-arm health enums, 3-seat `rater_id` roster checks, separated per-arm failure outcomes (`BAD_CAND_ONLY_FAIL`, `NON_EVALUABLE_BOTH_ARMS_FAIL`, `NON_EVALUABLE_REF_ONLY_FAIL`), and non-swallowing vote preservation. **Scope note**: Screening-only tooling; does not represent a completed human evaluation or quality gate.

## Running Self-Contained Pure-Python CPU Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

This runs **43 pure-Python unit tests** (7 core sigma/merge/doc-signature tests + 22 Refiner canonical-120 & forward-count contract tests + 14 blind-evaluation kit tests) with zero GPU or PyTorch dependency (it does not run training or PyTorch merge numerical tests). Note: `[project.optional-dependencies].runtime` lists minimal core libraries (`torch`, `numpy`, `einops`, `imageio`) and is **not** a standalone full inference environment — full execution also requires upstream `SandAI-org/MAGI-2-preview` requirements.

## Upstream Dependencies, License & Attribution

- **Code License**: Full **Apache License, Version 2.0** (see `LICENSE` and `NOTICE`).
- **Upstream Base Model**: `sand-ai/MAGI-2-preview` revision `2dea51b64db47ee5b4402d36fd90829a0c58913b` (Apache-2.0 per upstream HuggingFace Model Card).
- **Upstream Runtime Code**: `SandAI-org/MAGI-2-preview` commit `f68a0f9b` (provides `inference.common.offload_utils.OffloadUtils`, `inference.common.module_state_backup.ModuleStateBackup`, `inference.model.magi2_preview`, and `FlowUniPCMultistepScheduler`).
- **Historical Script Paths**: `engine_v1.py`, `engine_v2.py`, and `eval_matrix.py` retain container-default `/work` and `/models` CLI defaults for historical traceability; override via CLI flags or container mounts as needed.
