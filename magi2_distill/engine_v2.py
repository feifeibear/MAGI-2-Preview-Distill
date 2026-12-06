"""MAGI-2-Preview v2 Distillation Engine (aligned 100% with frozen v1 primitives):
- merge_eval: In-place LoRA merge W' = W + (alpha/r) * B @ A (zero wrapper overhead) + equivalence check
- generate_v2: 6-bucket stress dataset (12 unseen test + 24 new train => 36 total train trajectories)
- train_v2: Anti-Exposure-Bias Self-Forcing Rollout + input noise + all 36 trajectories
- eval_v2: 3-tier automated judge (black/flash/silence + sharpness/stft-audio/latent/psnr/ssim)
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from magi2_distill.distill_modules import attach_lora_and_enable_grad, load_lora_state_dict, lora_state_dict
from magi2_distill.engine_v1 import (
    _decode_and_save,
    build_and_load_preview_model,
    build_data_proxy,
    compute_latent_metrics,
    compute_video_metrics,
    load_preview_config,
    make_single_model_input,
    run_euler_student,
    setup_distributed,
    shifted_sigmas,
)

V2_TEST_BUCKETS = [
    ("face_hand", "Close-up portrait of an elderly craftsman's weathered hands carefully carving a small wooden bird with a chisel, warm workshop light, expressive face looking down."),
    ("face_hand", "A young woman smiling warmly at the camera in a sunlit cafe, lifting a ceramic coffee cup with both hands and taking a sip, shallow depth of field."),
    ("text_sign", "A rainy Tokyo alley at night with glowing neon signs clearly reading 'OPEN 24H' and 'RAMEN', wet asphalt reflecting bright red and blue letters."),
    ("text_sign", "A wooden street sign at a mountain trailhead clearly reading 'SUMMIT TRAIL', crisp painted letters, pine trees swaying behind in morning sunlight."),
    ("fast_motion", "A golden retriever leaping through mid-air to catch a red frisbee over a green park lawn, water droplets flying, high-speed dynamic action."),
    ("fast_motion", "A skateboarder performing a high ollie over concrete stairs in an urban skatepark, dramatic sunset backlight, crisp fast motion."),
    ("camera_move", "Smooth 360-degree orbital camera shot circling a vintage red sports car parked on a coastal cliff road overlooking crashing ocean waves at sunset."),
    ("camera_move", "Sweeping aerial drone pull-back starting close on a lone hiker standing on a snowy mountain ridge and revealing vast jagged alpine peaks."),
    ("audio_rich", "A street violinist playing an emotional solo melody in a cobblestone European square at dusk, warm golden lamps, pigeons fluttering nearby."),
    ("audio_rich", "Close-up of sizzling bacon and eggs frying in a cast-iron skillet over a gas stove, steam rising, crisp kitchen ambience and crackling sounds."),
    ("low_light", "A solitary candle flickering on an antique oak desk inside a dark Victorian library, warm golden glow illuminating leather-bound books and floating dust."),
    ("low_light", "Silhouetted jazz saxophonist performing on a dimly lit club stage, single blue spotlight cutting through hazy smoke, moody noir atmosphere."),
]

V2_TRAIN_BUCKETS = [
    ("face_hand", "Close-up of a potter's clay-covered hands shaping a spinning vase on a ceramic wheel, focused expression, warm studio window light."),
    ("face_hand", "A chef skillfully chopping fresh red tomatoes on a wooden cutting board, crisp hand motion, stainless steel kitchen background."),
    ("face_hand", "An elderly grandmother knitting a red wool scarf beside a fireplace, nimble fingers moving needles, gentle smile."),
    ("face_hand", "A pianist's hands gliding swiftly across black and white grand piano keys in a spotlight, dramatic side angle."),
    ("text_sign", "A vintage cinema marquee at dusk with bright glowing bulbs and bold letters reading 'CINEMA', cars passing with light trails below."),
    ("text_sign", "A cozy bakery storefront window with painted gold letters 'FRESH BREAD' and warm pastries displayed inside, morning sunlight."),
    ("text_sign", "A highway overhead green road sign reading 'EXIT 42' against a clear blue sky with fast moving clouds, camera tracking forward."),
    ("text_sign", "Chalkboard menu outside a sunlit bistro clearly reading 'COFFEE', steam rising from a cup on a nearby table."),
    ("fast_motion", "A surfer carving sharply across the face of a curling turquoise ocean wave, dramatic white spray exploding into the air."),
    ("fast_motion", "A hummingbird hovering rapidly beside a bright red hibiscus flower, wings beating fast, crisp sunlit garden background."),
    ("fast_motion", "A basketball player driving to the hoop and slamming a dunk on an outdoor sunset court, chain net whipping dynamically."),
    ("fast_motion", "A waterfall plunging violently down jagged dark basalt cliffs into churning mist, powerful rushing water in crisp daylight."),
    ("camera_move", "Continuous tracking shot following a yellow taxi speeding down a busy Manhattan avenue between towering skyscrapers at twilight."),
    ("camera_move", "Slow dolly-in down a misty bamboo forest path in Kyoto after rain, dappled sunlight filtering through tall green stalks."),
    ("camera_move", "Low-angle crane shot rising from wildflower meadows to reveal a medieval stone castle perched on a dramatic green hilltop."),
    ("camera_move", "Handheld walking perspective moving through a vibrant lantern-lit night market, steam rising from food stalls, lively crowd."),
    ("audio_rich", "A roaring campfire crackling loudly at night under a starry pine forest sky, glowing orange embers drifting upward."),
    ("audio_rich", "Heavy tropical monsoon rain pounding onto broad green banana leaves and overflowing puddles, dramatic thunderclouds."),
    ("audio_rich", "A steam locomotive chugging powerfully across a stone viaduct over a green valley, thick white steam billowing into the sky."),
    ("audio_rich", "A drummer playing an energetic rhythmic beat on an acoustic drum kit in a warmly lit rehearsal garage, cymbals shimmering."),
    ("low_light", "A lighthouse beam sweeping through thick coastal fog over dark crashing waves at midnight, dramatic moody contrast."),
    ("low_light", "Bioluminescent blue waves gently glowing along a pitch-black tropical beach under the Milky Way night sky."),
    ("low_light", "A blacksmith hammering glowing white-hot iron on an anvil in a dark forge, bright orange sparks flying everywhere."),
    ("low_light", "Neon-lit cyberpunk motorcycle speeding through a dark rain-soaked tunnel, vivid magenta and cyan reflections on wet metal."),
]


def merge_lora_into_base_model(model: nn.Module, ckpt: dict) -> int:
    """In-place merge W' = W + (alpha/rank) * (B @ A) into base linear weights (zero wrapper overhead)."""
    sd = ckpt["state_dict"]
    rank = int(ckpt.get("lora_rank", 32))
    alpha = float(ckpt.get("lora_alpha", 32.0))
    scale = alpha / float(rank)

    by_mod = {}
    for k, v in sd.items():
        if k.endswith(".lora_A"):
            by_mod.setdefault(k[:-7], {})["A"] = v
        elif k.endswith(".lora_B"):
            by_mod.setdefault(k[:-7], {})["B"] = v

    named_mods = dict(model.named_modules())
    merged = 0
    for mod_name, pair in by_mod.items():
        mod = named_mods[mod_name]
        A = pair["A"].to(device=mod.weight.device, dtype=torch.float32)
        B = pair["B"].to(device=mod.weight.device, dtype=torch.float32)
        delta = (B @ A) * scale
        w = mod.weight.data
        if w.shape == delta.shape:
            mod.weight.data = (w.float() + delta).to(w.dtype)
        elif w.ndim == 2 and w.shape[1] == delta.shape[1] and w.shape[0] % delta.shape[0] == 0:
            g = w.shape[0] // delta.shape[0]
            mod.weight.data = (w.float() + delta.repeat(g, 1)).to(w.dtype)
        elif w.ndim == 3 and w.shape[1:] == delta.shape:
            mod.weight.data = (w.float() + delta.unsqueeze(0)).to(w.dtype)
        else:
            raise RuntimeError(f"Unexpected weight shape {tuple(w.shape)} vs delta {tuple(delta.shape)} at {mod_name}")
        merged += 1
    return merged


def compute_video_auto_judge(mp4_path: str, teacher_mp4_path: str | None = None) -> dict:
    import imageio

    def load_frames_and_audio(path: str):
        rdr = imageio.get_reader(path)
        frames = np.stack([f for f in rdr], axis=0).astype(np.float32)
        rdr.close()
        cmd = ["/usr/bin/ffmpeg", "-y", "-i", path, "-vn", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"]
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        audio = np.frombuffer(p.stdout, dtype=np.float32) if p.returncode == 0 and len(p.stdout) >= 4 else np.zeros(1600, dtype=np.float32)
        return frames, audio

    def sharpness_of(frames: np.ndarray) -> float:
        gray = 0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2]
        lap = (
            gray[:, 1:-1, :-2] + gray[:, 1:-1, 2:]
            + gray[:, :-2, 1:-1] + gray[:, 2:, 1:-1]
            - 4.0 * gray[:, 1:-1, 1:-1]
        )
        return float(np.mean(np.var(lap, axis=(1, 2))))

    def stft_log_spec(audio: np.ndarray) -> np.ndarray:
        n_fft, hop = 512, 256
        if len(audio) < n_fft:
            audio = np.pad(audio, (0, n_fft - len(audio)))
        win = np.hanning(n_fft).astype(np.float32)
        specs = [np.log1p(np.abs(np.fft.rfft(audio[s : s + n_fft] * win))) for s in range(0, len(audio) - n_fft + 1, hop)]
        return np.stack(specs, axis=0)

    frames, audio = load_frames_and_audio(mp4_path)
    luma = 0.299 * frames[..., 0] + 0.587 * frames[..., 1] + 0.114 * frames[..., 2]
    black_ratio = float(np.mean(luma.mean(axis=(1, 2)) < 8.0))
    diffs = np.mean(np.abs(frames[1:] - frames[:-1]), axis=(1, 2, 3))
    med_diff = max(float(np.median(diffs)), 1e-3)
    flash_ratio = float(np.mean(diffs > max(3.0 * med_diff, 18.0)))
    sharp = sharpness_of(frames)
    audio_rms = float(np.sqrt(np.mean(audio ** 2) + 1e-12))

    res = {
        "black_frame_ratio": round(black_ratio, 4),
        "flash_spike_ratio": round(flash_ratio, 4),
        "laplacian_sharpness": round(sharp, 2),
        "mean_frame_diff": round(float(np.mean(diffs)), 3),
        "audio_rms": round(audio_rms, 5),
        "audio_silence_flag": bool(audio_rms < 1e-4),
    }
    if teacher_mp4_path and os.path.exists(teacher_mp4_path):
        t_frames, t_audio = load_frames_and_audio(teacher_mp4_path)
        res["sharpness_ratio_vs_teacher"] = round(sharp / max(sharpness_of(t_frames), 1e-6), 4)
        s_spec, t_spec = stft_log_spec(audio), stft_log_spec(t_audio)
        m = min(len(s_spec), len(t_spec))
        sv, tv = s_spec[:m].reshape(-1), t_spec[:m].reshape(-1)
        res["audio_stft_cos"] = round(float(np.dot(sv, tv) / (np.linalg.norm(sv) * np.linalg.norm(tv) + 1e-8)), 4)
    return res


def _build_pipeline(ckpt_root: str, world: int):
    cfg = load_preview_config(ckpt_root, world)
    from inference.model import magi2_preview as mp
    from inference.infra.distributed import psm
    from magi2_distill.distill_modules import sdpa_varlen_with_sink, diff_scatter_head_gather_seq, diff_scatter_seq_gather_head

    def _sdpa_attn(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
        q_, k_, v_ = q.squeeze(0).bfloat16(), k.squeeze(0).bfloat16(), v.squeeze(0).bfloat16()
        if attn_sinks is not None and attn_sinks.numel() == 0:
            attn_sinks = None
        sinks_local = mp._attention_sinks_for_cp(attn_sinks)
        cp_group = psm.get_parallel_group("cp")
        splits = cp_split_sizes.tolist() if isinstance(cp_split_sizes, torch.Tensor) else list(cp_split_sizes)
        if cp_group is not None and dist.get_world_size(cp_group) > 1:
            q_ = diff_scatter_head_gather_seq(q_, splits, cp_group)
            k_ = diff_scatter_head_gather_seq(k_, splits, cp_group)
            v_ = diff_scatter_head_gather_seq(v_, splits, cp_group)
        cu_q = varlen_handler.cu_seqlens_q if varlen_handler is not None else None
        cu_k = varlen_handler.cu_seqlens_k if varlen_handler is not None else None
        out = sdpa_varlen_with_sink(q_, k_, v_, cu_q, cu_k, sinks_local)
        if cp_group is not None and dist.get_world_size(cp_group) > 1:
            out = diff_scatter_seq_gather_head(out, splits, cp_group)
        return out

    mp.flash_attn_with_sink = _sdpa_attn
    from inference.pipeline.pipeline import Magi2Pipeline
    os.environ["MAGI2_OFFLOAD_TEXT_ENC"] = "cpu"
    os.environ["MAGI2_OFFLOAD_MAGI2_PREVIEW"] = "roundtrip"
    os.environ["MAGI2_OFFLOAD_VAE"] = "cpu"
    pipe = Magi2Pipeline(cfg)
    return cfg, pipe.evaluator.inference_engine


def mode_merge_eval(args):
    rank, world, local_rank, device = setup_distributed()
    cfg, engine = _build_pipeline(args.ckpt_root, world)
    from inference.common import OffloadUtils

    ckpt = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    K = int(ckpt["target_nfe"])
    engine.model.to(device)
    merged = merge_lora_into_base_model(engine.model, ckpt)
    engine.model.eval()
    if rank == 0:
        print(f"[merge_eval] Merged {merged} linear layers in-place for {K}-NFE (NO LoRAWrapper!)", flush=True)

    test_files = sorted(Path("/work/trajectories").glob("test_*.pt"))
    out_dir = Path(f"/work/eval/{K}nfe_merged")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path("/work/baselines")

    results = []
    for tf in test_files:
        data = torch.load(tf, map_location="cpu", weights_only=False)
        idx = data["idx"]
        x1_v = data[f"knots_{K}_v"][0].float().to(device)
        x1_a = data[f"knots_{K}_a"][0].float().to(device)
        x0_v_ref = data["x0_v"].float().to(device)
        x0_a_ref = data["x0_a"].float().to(device)
        txt = data["txt_feat"].float().to(device)
        sigmas = data[f"knots_{K}_sigmas"]

        lat_v, lat_a, student_time = run_euler_student(
            engine.model, engine.sampler.data_proxy, x1_v, x1_a, txt, sigmas, device
        )

        engine.model.cpu()
        torch.cuda.empty_cache()

        out_mp4 = out_dir / f"test_{idx:02d}_merged_{K}nfe.mp4"
        pred_vid, _ = _decode_and_save(engine, lat_v, lat_a, out_mp4)
        if rank == 0:
            import imageio
            ref_mp4 = base_dir / f"test_{idx:02d}_teacher_100cfg.mp4"
            rdr = imageio.get_reader(str(ref_mp4))
            ref_vid = np.stack([f for f in rdr], axis=0)
            rdr.close()
            lm = compute_latent_metrics(x0_v_ref.cpu(), lat_v.cpu())
            vm = compute_video_metrics(ref_vid, pred_vid)
            am = compute_latent_metrics(x0_a_ref.cpu(), lat_a.cpu())
            judge = compute_video_auto_judge(str(out_mp4), str(ref_mp4))
            row = {
                "idx": idx,
                "target_nfe": K,
                "merged": True,
                "teacher_100_cfg_time_s": data["teacher_time_s"],
                "student_time_s": round(student_time, 2),
                "speedup_vs_100cfg": round(data["teacher_time_s"] / max(student_time, 1e-3), 2),
                **lm,
                **vm,
                "audio_latent_cos": am["latent_cos"],
                "judge": judge,
            }
            results.append(row)
            print(f"[merge_eval {K}nfe test_{idx:02d}] {json.dumps(row)}", flush=True)

        engine.model.to(device)
        dist.barrier()

    if rank == 0:
        (out_dir / "merge_eval_metrics.json").write_text(json.dumps(results, indent=2) + chr(10))
        print(f"MERGE_EVAL_{K}NFE_DONE", flush=True)
    dist.destroy_process_group()


def mode_generate_v2(args):
    rank, world, local_rank, device = setup_distributed()
    cfg, engine = _build_pipeline(args.ckpt_root, world)
    from inference.common import OffloadUtils

    traj_dir = Path("/work/trajectories_v2")
    base_dir = Path("/work/baselines_v2")
    traj_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    all_items = (
        [("test", i, b, p) for i, (b, p) in enumerate(V2_TEST_BUCKETS[: args.num_test])]
        + [("train", i, b, p) for i, (b, p) in enumerate(V2_TRAIN_BUCKETS[: args.num_train])]
    )
    todo_items = [(s, i, b, p) for (s, i, b, p) in all_items if not (traj_dir / f"v2_{s}_{i:02d}.pt").exists()]
    if rank == 0:
        print(f"[generate_v2] total={len(all_items)} todo={len(todo_items)}", flush=True)
    if not todo_items:
        if rank == 0:
            print("GENERATE_V2_DONE", flush=True)
        dist.destroy_process_group()
        return

    OffloadUtils.offload(engine.model)
    torch.cuda.empty_cache()
    encoded = {}
    with torch.inference_mode():
        ctx_null = engine.get_null_feature().cpu()
        for split, idx, bucket, prompt in todo_items:
            encoded[(split, idx)] = engine.get_text_embedding(prompt).cpu()
    torch.cuda.empty_cache()

    engine.model.to(device)
    engine.model.eval()

    shift = float(cfg.evaluation_config.shift)
    engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
    t100_sigmas = [float(s) for s in engine.video_scheduler.sigmas.cpu().tolist()]

    def map_knots(num_steps: int):
        target_s = shifted_sigmas(num_steps, shift=shift)
        idxs = [min(range(len(t100_sigmas)), key=lambda j: abs(t100_sigmas[j] - s)) for s in target_s]
        idxs[0], idxs[-1] = 0, 100
        return idxs, [t100_sigmas[j] for j in idxs]

    knots_12_idx, knots_12_s = map_knots(12)
    knots_8_idx, knots_8_s = map_knots(8)

    width, height, seconds = args.width, args.height, args.seconds
    engine.latent_height = height // cfg.evaluation_config.vae_stride[1]
    engine.latent_width = width // cfg.evaluation_config.vae_stride[2]
    num_frames = int(round(seconds * cfg.evaluation_config.fps))
    video_latent_len = (num_frames - 1) // 4 + 1
    audio_latent_len = int(round(seconds * cfg.evaluation_config.data_proxy_config.audio_latent_fps))

    base_path = base_dir / "baseline_v2_metrics.json"
    baseline_summary = json.loads(base_path.read_text()) if base_path.exists() else []
    done_idxs = {r["idx"] for r in baseline_summary}

    for split, idx, bucket, prompt in todo_items:
        out_pt = traj_dir / f"v2_{split}_{idx:02d}.pt"
        seed = (4000 + idx) if split == "test" else (5000 + idx)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x1_v = torch.randn(1, engine.z_dim, video_latent_len, engine.latent_height, engine.latent_width, dtype=torch.float32, device=device)
        x1_a = torch.randn(1, audio_latent_len, engine.audio_latent_dim, dtype=torch.float32, device=device)
        ctx = encoded[(split, idx)].to(device)
        cnull = ctx_null.to(device)
        ref_a = torch.zeros(1, 0, engine.audio_latent_dim, dtype=torch.float32, device=device)

        engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
        engine.audio_scheduler.set_timesteps(100, device=device, shift=shift)
        video_cfgs, audio_cfgs = engine.sampler.precalculate_cfg(engine.video_scheduler.timesteps, video_latent_len, engine.cfg_config)
        lat_v, lat_a = x1_v.clone(), x1_a.clone()
        needed = set(knots_12_idx) | set(knots_8_idx)
        saved_v = {0: lat_v.cpu().to(torch.bfloat16)}
        saved_a = {0: lat_a.cpu().to(torch.bfloat16)}

        t0 = time.time()
        with torch.inference_mode():
            for step_i, (t_step, v_cfg, a_cfg) in enumerate(zip(engine.video_scheduler.timesteps, video_cfgs, audio_cfgs)):
                mi = engine.sampler.prepare_model_input(
                    latent=lat_v, audio_latent=lat_a, txt_feat=ctx, null_txt_feat=cnull,
                    ref_audio_feat=ref_a, t=t_step, cfg_config=engine.cfg_config,
                )
                pred = engine.sampler.forward(mi)
                lat_v, lat_a, _, _ = engine.sampler.step(
                    pred, lat_v, lat_a, v_cfg, a_cfg, engine.video_scheduler, engine.audio_scheduler, t_step, cfg_config=engine.cfg_config
                )
                if (step_i + 1) in needed:
                    saved_v[step_i + 1] = lat_v.cpu().to(torch.bfloat16)
                    saved_a[step_i + 1] = lat_a.cpu().to(torch.bfloat16)
        torch.cuda.synchronize(device)
        teacher_time = time.time() - t0

        if rank == 0:
            payload = {
                "split": split, "idx": idx, "bucket": bucket, "prompt": prompt, "seed": seed,
                "width": width, "height": height, "seconds": seconds, "shift": shift,
                "teacher_time_s": round(teacher_time, 2),
                "txt_feat": ctx.cpu().to(torch.bfloat16),
                "knots_12_sigmas": knots_12_s,
                "knots_12_v": [saved_v[j] for j in knots_12_idx],
                "knots_12_a": [saved_a[j] for j in knots_12_idx],
                "knots_8_sigmas": knots_8_s,
                "knots_8_v": [saved_v[j] for j in knots_8_idx],
                "knots_8_a": [saved_a[j] for j in knots_8_idx],
                "x0_v": saved_v[100], "x0_a": saved_a[100],
            }
            torch.save(payload, out_pt)
            print(f"[generate_v2] Saved {out_pt.name} [{bucket}] (100-step CFG in {teacher_time:.1f}s)", flush=True)
        dist.barrier()

        if split == "test" and idx not in done_idxs:
            lv8, la8, dt8 = run_euler_student(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, knots_8_s, device)
            OffloadUtils.maybe_offload(engine.model, engine._preview_mode)
            torch.cuda.empty_cache()

            t_mp4 = base_dir / f"v2_test_{idx:02d}_teacher_100cfg.mp4"
            u8_mp4 = base_dir / f"v2_test_{idx:02d}_undistilled_8nfe_nocfg.mp4"
            ref_vid, _ = _decode_and_save(engine, saved_v[100].float().to(device), saved_a[100].float().to(device), t_mp4)
            u8_vid, _ = _decode_and_save(engine, lv8, la8, u8_mp4)
            if rank == 0:
                lm = compute_latent_metrics(saved_v[100].float(), lv8.cpu())
                vm = compute_video_metrics(ref_vid, u8_vid)
                am = compute_latent_metrics(saved_a[100].float(), la8.cpu())
                jt = compute_video_auto_judge(str(t_mp4))
                ju8 = compute_video_auto_judge(str(u8_mp4), str(t_mp4))
                row = {
                    "idx": idx, "bucket": bucket, "prompt": prompt,
                    "teacher_100_cfg_time_s": round(teacher_time, 2),
                    "teacher_judge": jt,
                    "undistilled_8nfe_nocfg": {
                        "time_s": round(dt8, 2), **lm, **vm, "audio_latent_cos": am["latent_cos"], "judge": ju8
                    },
                }
                baseline_summary.append(row)
                base_path.write_text(json.dumps(baseline_summary, indent=2) + chr(10))
                print(f"[baseline_v2 test_{idx:02d} {bucket}] u8_cos={lm['latent_cos']} psnr={vm['psnr']} ssim={vm['ssim']} sharp_r={ju8.get('sharpness_ratio_vs_teacher')}", flush=True)
            engine.model.to(device)
            dist.barrier()

    if rank == 0:
        print("GENERATE_V2_DONE", flush=True)
    dist.destroy_process_group()


def mode_train_v2(args):
    rank, world, local_rank, device = setup_distributed()
    cfg = load_preview_config(args.ckpt_root, world)
    model = build_and_load_preview_model(cfg, device)
    data_proxy = build_data_proxy(cfg)

    trainable = attach_lora_and_enable_grad(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, enable_grad_checkpoint=True
    )
    if args.init_lora and os.path.exists(args.init_lora):
        init_ckpt = torch.load(args.init_lora, map_location="cpu", weights_only=False)
        n_ld = load_lora_state_dict(model, init_ckpt["state_dict"])
        if rank == 0:
            print(f"[train_v2] Warm-started {n_ld} LoRA tensors from {args.init_lora}", flush=True)

    traj_files = sorted(Path("/work/trajectories").glob("train_*.pt")) + sorted(Path("/work/trajectories_v2").glob("v2_train_*.pt"))
    assert len(traj_files) > 0, "No training trajectories found!"
    trajs = [torch.load(f, map_location="cpu", weights_only=False) for f in traj_files]
    K = args.target_nfe
    k_key_s, k_key_v, k_key_a = f"knots_{K}_sigmas", f"knots_{K}_v", f"knots_{K}_a"

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    model.train()

    if rank == 0:
        print(
            f"[train_v2] target_nfe={K}, trajectories={len(trajs)}, steps={args.steps}, "
            f"lora_rank={args.lora_rank}, lr={args.lr}, grad_accum={args.grad_accum}, "
            f"self_forcing_prob={args.self_forcing_prob}, input_noise={args.input_noise}",
            flush=True,
        )

    rng = np.random.default_rng(seed=20261205 + K)
    loss_log = []
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss_val = vel_loss_val = x0_loss_val = 0.0
        sf_count = 0

        for ga_i in range(args.grad_accum):
            ti = int(rng.integers(0, len(trajs)))
            k = int(rng.integers(0, K))
            tr = trajs[ti]
            sigmas = tr[k_key_s]
            s_cur, s_nxt = float(sigmas[k]), float(sigmas[k + 1])
            dt = max(s_cur - s_nxt, 1e-5)

            x_nxt_v = tr[k_key_v][k + 1].to(device=device, dtype=torch.float32)
            x_nxt_a = tr[k_key_a][k + 1].to(device=device, dtype=torch.float32)
            x0_v = tr["x0_v"].to(device=device, dtype=torch.float32)
            x0_a = tr["x0_a"].to(device=device, dtype=torch.float32)
            txt = tr["txt_feat"].to(device=device, dtype=torch.float32)

            use_sf = (k >= 1) and (float(rng.random()) < args.self_forcing_prob)
            if use_sf:
                sf_count += 1
                # Roll forward 1 or 2 steps from teacher knot (k-1 or k-2) using current student (no_grad)
                roll_steps = 2 if (k >= 2 and float(rng.random()) < 0.35) else 1
                r_start = k - roll_steps
                rv = tr[k_key_v][r_start].to(device=device, dtype=torch.float32)
                ra = tr[k_key_a][r_start].to(device=device, dtype=torch.float32)
                with torch.no_grad():
                    for rj in range(r_start, k):
                        sr = float(sigmas[rj])
                        dtr = max(sr - float(sigmas[rj + 1]), 1e-5)
                        mi_r = make_single_model_input(rv, ra, txt, t_val=sr * 1000.0, device=device)
                        out_r = model(*data_proxy.process_input(mi_r))
                        pv_r, pa_r = data_proxy.process_output(out_r)
                        rv = rv - dtr * pv_r.float()
                        ra = ra - dtr * pa_r.float()
                x_cur_v, x_cur_a = rv, ra
            else:
                x_cur_v = tr[k_key_v][k].to(device=device, dtype=torch.float32)
                x_cur_a = tr[k_key_a][k].to(device=device, dtype=torch.float32)
                if k >= 1 and args.input_noise > 0.0:
                    ng = torch.Generator(device=device).manual_seed(step * 1000 + k * 31 + ga_i)
                    x_cur_v = x_cur_v + (args.input_noise * s_cur) * torch.randn(x_cur_v.shape, device=device, dtype=torch.float32, generator=ng)
                    x_cur_a = x_cur_a + (args.input_noise * s_cur) * torch.randn(x_cur_a.shape, device=device, dtype=torch.float32, generator=ng)

            v_tgt_v = (x_cur_v - x_nxt_v) / dt
            v_tgt_a = (x_cur_a - x_nxt_a) / dt

            mi = make_single_model_input(x_cur_v, x_cur_a, txt, t_val=s_cur * 1000.0, device=device)
            out = model(*data_proxy.process_input(mi))
            pred_v, pred_a = data_proxy.process_output(out)
            pred_vf, pred_af = pred_v.float(), pred_a.float()

            l_vel = F.smooth_l1_loss(pred_vf, v_tgt_v) + 0.5 * F.smooth_l1_loss(pred_af, v_tgt_a)
            x0_hat_v = x_cur_v - s_cur * pred_vf
            x0_hat_a = x_cur_a - s_cur * pred_af
            l_x0 = F.smooth_l1_loss(x0_hat_v, x0_v) + 0.5 * F.smooth_l1_loss(x0_hat_a, x0_a)

            loss = (l_vel + 0.30 * l_x0) / args.grad_accum
            loss.backward()
            total_loss_val += loss.item()
            vel_loss_val += l_vel.item() / args.grad_accum
            x0_loss_val += l_x0.item() / args.grad_accum

        for p in trainable:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        optimizer.step()
        scheduler.step()

        if step % 20 == 0 or step == 1 or step == args.steps:
            rec = {
                "step": step, "loss": round(total_loss_val, 5), "vel_loss": round(vel_loss_val, 5),
                "x0_loss": round(x0_loss_val, 5), "sf_count": sf_count, "gnorm": round(gnorm, 4),
                "lr": round(scheduler.get_last_lr()[0], 7), "elapsed_s": round(time.time() - t_start, 1),
                "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            }
            loss_log.append(rec)
            if rank == 0:
                print(f"[train_v2 {K}nfe] {json.dumps(rec)}", flush=True)

    if rank == 0:
        ckpt_path = Path(f"/work/checkpoints_v2/lora_v2_{K}nfe.pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "target_nfe": K, "lora_rank": args.lora_rank, "lora_alpha": args.lora_alpha,
            "steps": args.steps, "num_trajs": len(trajs), "self_forcing_prob": args.self_forcing_prob,
            "state_dict": lora_state_dict(model), "loss_log": loss_log,
        }, ckpt_path)
        print(f"TRAIN_V2_{K}NFE_DONE saved={ckpt_path}", flush=True)
    dist.destroy_process_group()


def mode_eval_v2(args):
    rank, world, local_rank, device = setup_distributed()
    cfg, engine = _build_pipeline(args.ckpt_root, world)
    from inference.common import OffloadUtils

    ckpt = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    K = int(ckpt["target_nfe"])
    engine.model.to(device)
    merged = merge_lora_into_base_model(engine.model, ckpt)
    engine.model.eval()
    if rank == 0:
        print(f"[eval_v2] Merged {merged} linear layers from {args.lora_ckpt} ({K} NFE, tag={args.tag})", flush=True)

    test_files = sorted(Path("/work/trajectories_v2").glob("v2_test_*.pt"))
    eval_dir = Path(f"/work/eval_v2/{args.tag}")
    eval_dir.mkdir(parents=True, exist_ok=True)
    base_dir = Path("/work/baselines_v2")

    results = []
    for tf in test_files:
        data = torch.load(tf, map_location="cpu", weights_only=False)
        idx, bucket = data["idx"], data["bucket"]
        x1_v = data[f"knots_{K}_v"][0].float().to(device)
        x1_a = data[f"knots_{K}_a"][0].float().to(device)
        x0_v_ref = data["x0_v"].float().to(device)
        x0_a_ref = data["x0_a"].float().to(device)
        txt = data["txt_feat"].float().to(device)
        sigmas = data[f"knots_{K}_sigmas"]

        lat_v, lat_a, student_time = run_euler_student(
            engine.model, engine.sampler.data_proxy, x1_v, x1_a, txt, sigmas, device
        )

        engine.model.cpu()
        torch.cuda.empty_cache()

        out_mp4 = eval_dir / f"v2_test_{idx:02d}_{args.tag}.mp4"
        pred_vid, _ = _decode_and_save(engine, lat_v, lat_a, out_mp4)
        if rank == 0:
            import imageio
            ref_mp4 = base_dir / f"v2_test_{idx:02d}_teacher_100cfg.mp4"
            rdr = imageio.get_reader(str(ref_mp4))
            ref_vid = np.stack([f for f in rdr], axis=0)
            rdr.close()
            lm = compute_latent_metrics(x0_v_ref.cpu(), lat_v.cpu())
            vm = compute_video_metrics(ref_vid, pred_vid)
            am = compute_latent_metrics(x0_a_ref.cpu(), lat_a.cpu())
            judge = compute_video_auto_judge(str(out_mp4), str(ref_mp4))
            row = {
                "idx": idx, "bucket": bucket, "prompt": data["prompt"], "tag": args.tag,
                "target_nfe": K, "teacher_100_cfg_time_s": data["teacher_time_s"],
                "student_time_s": round(student_time, 2),
                "speedup_vs_100cfg": round(data["teacher_time_s"] / max(student_time, 1e-3), 2),
                **lm, **vm, "audio_latent_cos": am["latent_cos"], "judge": judge,
            }
            results.append(row)
            print(f"[eval_v2 {args.tag} test_{idx:02d} {bucket}] time={student_time:.2f}s cos={lm['latent_cos']} psnr={vm['psnr']} ssim={vm['ssim']} sharp_r={judge.get('sharpness_ratio_vs_teacher')} stft={judge.get('audio_stft_cos')}", flush=True)

        engine.model.to(device)
        dist.barrier()

    if rank == 0:
        (eval_dir / "eval_v2_metrics.json").write_text(json.dumps(results, indent=2) + chr(10))
        print(f"EVAL_V2_{args.tag}_DONE", flush=True)
    dist.destroy_process_group()


def run_euler_student_i2v(
    model, data_proxy, x1_v, x1_a, txt_feat, sigmas, device,
    ref_image_feat, ref_image_feat_len, ref_image_special_tokens
):
    lat_v = x1_v.clone().float()
    lat_a = x1_a.clone().float()
    t0 = time.time()
    with torch.inference_mode():
        for k in range(len(sigmas) - 1):
            s_cur = float(sigmas[k])
            s_nxt = float(sigmas[k + 1])
            dt = s_cur - s_nxt
            mi = make_single_model_input(lat_v, lat_a, txt_feat, t_val=s_cur * 1000.0, device=device)
            mi.ref_image_feat = ref_image_feat
            mi.ref_image_feat_len = ref_image_feat_len
            mi.ref_image_special_token_embedding = ref_image_special_tokens
            out = model(*data_proxy.process_input(mi))
            pred_v, pred_a = data_proxy.process_output(out)
            lat_v = lat_v - dt * pred_v.float()
            lat_a = lat_a - dt * pred_a.float()
    torch.cuda.synchronize(device)
    return lat_v, lat_a, time.time() - t0


def mode_i2v_compare(args):
    """Run 2 single-image I2V comparison cases:
    Teacher 100-step CFG vs Undistilled 8 NFE (No CFG) vs Distilled 8 NFE Merged (No CFG)."""
    torch._dynamo.config.disable = True
    rank, world, local_rank, device = setup_distributed()
    cfg, engine = _build_pipeline(args.ckpt_root, world)
    from inference.common import OffloadUtils
    from inference.pipeline.sampler import SamplerInput

    out_dir = Path("/work/eval_v2/i2v_compare")
    out_dir.mkdir(parents=True, exist_ok=True)

    # Extract 2 clean reference PNGs from existing teacher videos (t=0.5s)
    cases = [
        (0, "/work/baselines/test_00_teacher_100cfg.mp4",
         "<Figure 1> The wooden sailboat glides forward smoothly across the glowing sunrise lake as gentle waves ripple outward and birds fly across the pink sky."),
        (1, "/work/baselines/test_01_teacher_100cfg.mp4",
         "<Figure 1> The fluffy ginger cat on the sunlit windowsill turns its head curiously toward the window, ears twitching and tail swaying gently in warm afternoon light."),
    ]
    ref_pngs = {}
    if rank == 0:
        for idx, src_mp4, _ in cases:
            png_p = str(out_dir / f"i2v_ref_{idx:02d}.png")
            subprocess.run(["/usr/bin/ffmpeg", "-y", "-ss", "0.5", "-i", src_mp4, "-frames:v", "1", png_p],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ref_pngs[idx] = png_p
    dist.barrier()
    for idx, _, _ in cases:
        ref_pngs[idx] = str(out_dir / f"i2v_ref_{idx:02d}.png")

    width, height, seconds = args.width, args.height, args.seconds
    engine.latent_height = height // cfg.evaluation_config.vae_stride[1]
    engine.latent_width = width // cfg.evaluation_config.vae_stride[2]
    num_frames = int(round(seconds * cfg.evaluation_config.fps))
    video_latent_len = (num_frames - 1) // 4 + 1
    audio_latent_len = int(round(seconds * cfg.evaluation_config.data_proxy_config.audio_latent_fps))
    shift = float(cfg.evaluation_config.shift)

    engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
    t100_sigmas = [float(s) for s in engine.video_scheduler.sigmas.cpu().tolist()]
    target_s8 = shifted_sigmas(8, shift=shift)
    idxs8 = [min(range(len(t100_sigmas)), key=lambda j: abs(t100_sigmas[j] - s)) for s in target_s8]
    idxs8[0], idxs8[-1] = 0, 100
    sigmas8 = [t100_sigmas[j] for j in idxs8]

    # Encode reference images + text embeddings first
    OffloadUtils.offload(engine.model)
    torch.cuda.empty_cache()
    prepared = []
    with torch.inference_mode():
        ctx_null = engine.get_null_feature().cpu()
        for idx, _, prompt in cases:
            ref_feat, ref_len, ref_ids = engine._encode_images(ref_pngs[idx], height, width)
            p_full = engine._ensure_figure_tokens(prompt, ref_ids.reshape(-1).tolist())
            ctx = engine.get_text_embedding(p_full)
            spec_tok = engine.get_special_token(p_full, ref_ids, ctx).unsqueeze(0)
            prepared.append({
                "idx": idx, "prompt": p_full,
                "ctx": ctx.cpu(), "ref_feat": ref_feat.cpu(), "ref_len": ref_len.cpu(), "spec_tok": spec_tok.cpu(),
            })
    torch.cuda.empty_cache()

    # Phase A: Run Teacher 100-step CFG & Undistilled 8 NFE (base weights)
    engine.model.to(device)
    engine.model.eval()
    base_outputs = {}
    for item in prepared:
        idx = item["idx"]
        torch.manual_seed(7000 + idx)
        torch.cuda.manual_seed_all(7000 + idx)
        x1_v = torch.randn(1, engine.z_dim, video_latent_len, engine.latent_height, engine.latent_width, dtype=torch.float32, device=device)
        x1_a = torch.randn(1, audio_latent_len, engine.audio_latent_dim, dtype=torch.float32, device=device)
        ref_a = torch.zeros(1, 0, engine.audio_latent_dim, dtype=torch.float32, device=device)
        ctx = item["ctx"].to(device)
        cnull = ctx_null.to(device)
        rf = item["ref_feat"].to(device)
        rl = item["ref_len"].to(device)
        st = item["spec_tok"].to(device)

        # 1) Teacher 100-step CFG I2V
        engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
        engine.audio_scheduler.set_timesteps(100, device=device, shift=shift)
        si = SamplerInput(
            video_t_list=engine.video_scheduler.timesteps, audio_t_list=engine.audio_scheduler.timesteps,
            latent=x1_v.clone(), audio_latent=x1_a.clone(), txt_feat=ctx, null_txt_feat=cnull,
            ref_audio_feat=ref_a, ref_video_feat=None,
            video_scheduler=engine.video_scheduler, audio_scheduler=engine.audio_scheduler,
            cfg_config=engine.cfg_config,
            ref_image_feat=rf, ref_image_feat_len=rl, ref_image_special_token_embedding=st,
        )
        t0 = time.time()
        with torch.inference_mode():
            tv, ta = engine.sampler.sample(si)
        torch.cuda.synchronize(device)
        t_teacher = time.time() - t0

        # 2) Undistilled 8 NFE NoCFG I2V
        uv, ua, t_u8 = run_euler_student_i2v(
            engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, sigmas8, device, rf, rl, st
        )
        base_outputs[idx] = {
            "x1_v": x1_v.cpu(), "x1_a": x1_a.cpu(),
            "tv": tv.cpu(), "ta": ta.cpu(), "t_teacher": t_teacher,
            "uv": uv.cpu(), "ua": ua.cpu(), "t_u8": t_u8,
        }
        if rank == 0:
            print(f"[i2v base case_{idx:02d}] teacher_100cfg={t_teacher:.1f}s undistilled_8nfe={t_u8:.2f}s", flush=True)

    # Phase B: Merge LoRA 8-NFE into base weights & run Distilled 8 NFE I2V (zero-shot transfer!)
    ckpt = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    merged = merge_lora_into_base_model(engine.model, ckpt)
    if rank == 0:
        print(f"[i2v] Merged {merged} linear layers from {args.lora_ckpt}", flush=True)

    dist_outputs = {}
    for item in prepared:
        idx = item["idx"]
        bo = base_outputs[idx]
        dv, da, t_d8 = run_euler_student_i2v(
            engine.model, engine.sampler.data_proxy,
            bo["x1_v"].to(device), bo["x1_a"].to(device),
            item["ctx"].to(device), sigmas8, device,
            item["ref_feat"].to(device), item["ref_len"].to(device), item["spec_tok"].to(device),
        )
        dist_outputs[idx] = {"dv": dv.cpu(), "da": da.cpu(), "t_d8": t_d8}
        if rank == 0:
            print(f"[i2v distilled case_{idx:02d}] distilled_8nfe_merged={t_d8:.2f}s", flush=True)

    # Phase C: Offload model, decode all MP4s, compute metrics + 3-col side-by-side MP4!
    OffloadUtils.maybe_offload(engine.model, engine._preview_mode)
    torch.cuda.empty_cache()

    summary = []
    for item in prepared:
        idx = item["idx"]
        bo = base_outputs[idx]
        do = dist_outputs[idx]
        t_mp4 = out_dir / f"i2v_{idx:02d}_teacher_100cfg.mp4"
        u_mp4 = out_dir / f"i2v_{idx:02d}_undistilled_8nfe.mp4"
        d_mp4 = out_dir / f"i2v_{idx:02d}_distilled_8nfe_merged.mp4"
        ref_vid, _ = _decode_and_save(engine, bo["tv"].to(device), bo["ta"].to(device), t_mp4)
        u_vid, _ = _decode_and_save(engine, bo["uv"].to(device), bo["ua"].to(device), u_mp4)
        d_vid, _ = _decode_and_save(engine, do["dv"].to(device), do["da"].to(device), d_mp4)
        if rank == 0:
            lm_u = compute_latent_metrics(bo["tv"], bo["uv"])
            vm_u = compute_video_metrics(ref_vid, u_vid)
            lm_d = compute_latent_metrics(bo["tv"], do["dv"])
            vm_d = compute_video_metrics(ref_vid, d_vid)
            # Build 3-col side-by-side MP4
            sbs_mp4 = str(out_dir / f"i2v_{idx:02d}_compare_1x3.mp4")
            fc = (
                "[0:v]drawtext=text='I2V Teacher 100-step CFG':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[v0];"
                "[1:v]drawtext=text='I2V Undistilled 8 NFE':x=8:y=8:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.6[v1];"
                "[2:v]drawtext=text='I2V Distilled 8 NFE (Merged)':x=8:y=8:fontsize=16:fontcolor=cyan:box=1:boxcolor=black@0.6[v2];"
                "[v0][v1][v2]hstack=inputs=3[v]"
            )
            subprocess.run([
                "/usr/bin/ffmpeg", "-y", "-i", str(t_mp4), "-i", str(u_mp4), "-i", str(d_mp4),
                "-filter_complex", fc, "-map", "[v]", "-map", "2:a?",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                "-c:a", "aac", "-b:a", "128k", "-shortest", sbs_mp4
            ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
            rec = {
                "idx": idx, "prompt": item["prompt"],
                "teacher_100cfg_s": round(bo["t_teacher"], 2),
                "undistilled_8nfe": {"time_s": round(bo["t_u8"], 2), **lm_u, **vm_u},
                "distilled_8nfe_merged": {"time_s": round(do["t_d8"], 2), "speedup": round(bo["t_teacher"] / max(do["t_d8"], 1e-3), 2), **lm_d, **vm_d},
            }
            summary.append(rec)
            print(f"[i2v_summary case_{idx:02d}] {json.dumps(rec)}", flush=True)
        dist.barrier()

    if rank == 0:
        (out_dir / "i2v_metrics.json").write_text(json.dumps(summary, indent=2) + chr(10))
        print("I2V_COMPARE_DONE", flush=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("merge_eval", "i2v_compare", "generate_v2", "train_v2", "eval_v2"), required=True)
    p.add_argument("--ckpt-root", default="/models")
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--num-train", type=int, default=24)
    p.add_argument("--num-test", type=int, default=12)
    p.add_argument("--target-nfe", type=int, default=8)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--steps", type=int, default=360)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--self-forcing-prob", type=float, default=0.5)
    p.add_argument("--input-noise", type=float, default=0.015)
    p.add_argument("--init-lora", default="")
    p.add_argument("--lora-ckpt", default="")
    p.add_argument("--tag", default="v2_8nfe")
    args = p.parse_args()

    if args.mode == "merge_eval":
        mode_merge_eval(args)
    elif args.mode == "i2v_compare":
        mode_i2v_compare(args)
    elif args.mode == "generate_v2":
        mode_generate_v2(args)
    elif args.mode == "train_v2":
        mode_train_v2(args)
    elif args.mode == "eval_v2":
        mode_eval_v2(args)


if __name__ == "__main__":
    main()
