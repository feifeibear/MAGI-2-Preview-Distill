"""MAGI-2-preview 100 NFE -> 8/12 NFE Distillation Engine (4-GPU CP=EP=4)."""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F


TRAIN_PROMPTS = [
    "A cinematic wide shot of ocean waves crashing against dark volcanic cliffs at sunset, golden light reflecting on foaming water, seagulls flying overhead, natural ocean sound.",
    "A golden retriever running joyfully across a sunlit green meadow, slow motion fur moving in the breeze, shallow depth of field, warm afternoon light.",
    "Close-up of a barista pouring steamed milk into a ceramic cup to form a latte art heart on a wooden cafe counter, soft warm indoor lighting.",
    "A red sports car driving fast along a wet neon-lit city street at night, reflections of colorful signs shimmering on the asphalt, rain falling gently.",
    "An aerial drone shot gliding smoothly over snow-covered alpine mountain peaks under a clear blue sky, crisp sunlight casting sharp shadows.",
    "A chef tossing diced vegetables in a blazing wok over high flames in a busy kitchen, smoke rising, dramatic warm lighting, sizzling sound.",
    "Time-lapse of white fluffy clouds drifting over a tranquil turquoise mountain lake surrounded by pine trees, mirror reflections on the water.",
    "A young woman walking through a Kyoto bamboo forest in soft morning mist, sunlight filtering through tall green stalks, peaceful atmosphere.",
    "Close-up of a crackling campfire at night in the woods, glowing orange embers floating upward into the dark starry sky.",
    "A steam locomotive train crossing a stone viaduct bridge over a lush green valley, thick white steam billowing into the air.",
    "Underwater view of colorful tropical fish swimming around a vibrant coral reef, shafts of sunlight dancing through crystal clear blue water.",
    "A potter shaping wet clay on a spinning pottery wheel, hands covered in slip, warm workshop lighting, intimate macro detail.",
    "Autumn leaves falling gently in a quiet city park as a cyclist rides down a tree-lined path, warm amber and red tones.",
    "A futuristic white robot walking down a clean minimalist hallway with soft blue ambient lighting, smooth mechanical motion.",
    "Close-up of raindrops hitting a glass window with blurred warm city lights bokeh in the background, calm rainy evening mood.",
    "A majestic eagle soaring through a deep desert canyon with red sandstone cliffs, sweeping camera pan, bright natural sunlight.",
]

TEST_PROMPTS = [
    "A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples.",
    "A fluffy ginger cat sitting on a sunlit windowsill, blinking slowly and watching birds outside, cozy home interior.",
    "A street dancer performing energetic breakdance moves in an urban plaza at dusk, warm streetlights, dynamic tracking camera shot.",
    "Close-up of ink drops swirling and blooming in clear water in slow motion, rich indigo and gold pigments expanding gracefully.",
]


def setup_distributed():
    dist.init_process_group(backend="nccl")
    rank = dist.get_rank()
    world = dist.get_world_size()
    local_rank = int(os.environ.get("LOCAL_RANK", rank))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)

    import magi_compiler.config as mc_cfg
    mc_cfg.get_compile_config().compile_mode = mc_cfg.CompileMode.NONE

    from inference.infra.distributed import initialize_expert_parallel, initialize_model_parallel
    initialize_model_parallel(cp_size=world)
    if world > 1:
        initialize_expert_parallel(world)
    return rank, world, local_rank, device


def load_preview_config(ckpt_root: str, world: int):
    os.environ["MAGI2_CKPT_ROOT"] = ckpt_root
    from inference.common.magi2_config import load_config
    cfg_path = "/work/magi2_code/configs/magi2_preview.json"
    cfg = load_config(cfg_path, cli_parse_args=False)
    cfg.engine_config.cp_size = world
    cfg.engine_config.ep_size = world
    return cfg


def build_and_load_preview_model(cfg, device):
    from inference.infra.checkpoint.load_checkpoint import load_magi2_model

    t0 = time.time()
    model = load_magi2_model(cfg)
    if dist.get_rank() == 0:
        print(f"[load] Preview model loaded to GPU in {time.time() - t0:.1f}s, "
              f"alloc={torch.cuda.memory_allocated(device)/1e9:.2f} GB", flush=True)
    return model


def build_data_proxy(cfg):
    from inference.pipeline.preview_data_proxy import Magi2DataProxy
    return Magi2DataProxy(cfg.evaluation_config.data_proxy_config)


def make_single_model_input(
    latent: torch.Tensor,
    audio_latent: torch.Tensor,
    txt_feat: torch.Tensor,
    t_val: float,
    device: torch.device,
):
    from inference.pipeline.preview_data_proxy import ModelInput

    t_norm = torch.tensor([t_val / 1000.0], device=device, dtype=latent.dtype)
    _, _, vt, vh, vw = latent.shape
    at = audio_latent.shape[1]
    per_token_video_t = t_norm.view(1, 1, 1, 1, 1).expand(1, 1, vt, vh, vw).clone()
    per_token_audio_t = t_norm.view(1, 1, 1).expand(1, at, 1).clone()
    ref_audio = torch.zeros(1, 0, audio_latent.shape[2], device=device, dtype=latent.dtype)
    ref_video = torch.empty_like(latent)
    return ModelInput(
        x_t=latent,
        audio_x_t=audio_latent,
        audio_feat_len=torch.tensor([at], device=device),
        txt_feat=txt_feat,
        txt_feat_len=torch.tensor([txt_feat.shape[1]], device=device),
        t=t_norm,
        per_token_video_t=per_token_video_t,
        per_token_audio_t=per_token_audio_t,
        ref_audio_feat=ref_audio,
        ref_audio_feat_len=torch.tensor([0], device=device),
        ref_video_feat=ref_video,
        ref_video_feat_len=torch.tensor([0], device=device),
        ref_image_feat=None,
        ref_image_feat_len=None,
        ref_image_special_token_embedding=None,
    )


def shifted_sigmas(num_steps: int, shift: float = 7.0) -> list[float]:
    s = np.linspace(1.0, 0.0, num_steps + 1)
    s_shifted = shift * s / (1.0 + (shift - 1.0) * s)
    s_shifted[0] = 1.0
    s_shifted[-1] = 0.0
    return [float(x) for x in s_shifted]


def mode_smoke_train(args):
    rank, world, local_rank, device = setup_distributed()
    cfg = load_preview_config(args.ckpt_root, world)
    model = build_and_load_preview_model(cfg, device)
    data_proxy = build_data_proxy(cfg)

    from magi2_distill.distill_modules import attach_lora_and_enable_grad
    trainable = attach_lora_and_enable_grad(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, enable_grad_checkpoint=True
    )
    n_params = sum(p.numel() for p in trainable)
    if rank == 0:
        print(f"[smoke_train] Trainable LoRA params: {n_params/1e6:.2f}M ({len(trainable)} tensors)", flush=True)

    optimizer = torch.optim.AdamW(trainable, lr=1e-4, weight_decay=0.0)
    model.train()

    # Exact 448x256, 10s shape: T=32, H=16, W=28, audio=250
    torch.manual_seed(42)
    latent = torch.randn(1, 48, 32, 16, 28, device=device, dtype=torch.float32)
    audio_latent = torch.randn(1, 250, 64, device=device, dtype=torch.float32)
    txt_feat = torch.randn(1, 64, 5120, device=device, dtype=torch.float32)
    target_v = torch.randn_like(latent)
    target_a = torch.randn_like(audio_latent)

    torch.cuda.reset_peak_memory_stats(device)
    dt = 0.0
    nonzero = 0
    finite = False
    for step in range(2):
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        mi = make_single_model_input(latent, audio_latent, txt_feat, t_val=500.0, device=device)
        packed = data_proxy.process_input(mi)
        out = model(*packed)
        pred_v, pred_a = data_proxy.process_output(out)
        loss = F.smooth_l1_loss(pred_v.float(), target_v) + 0.5 * F.smooth_l1_loss(pred_a.float(), target_a)
        loss.backward()
        for p in trainable:
            if p.grad is not None:
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        nonzero = sum(1 for p in trainable if p.grad is not None and p.grad.abs().max().item() > 0)
        finite = all(p.grad is not None and torch.isfinite(p.grad).all().item() for p in trainable)
        gnorm = torch.nn.utils.clip_grad_norm_(trainable, 1.0).item()
        optimizer.step()
        torch.cuda.synchronize(device)
        dt = time.time() - t0
        peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        if rank == 0:
            print(
                f"[smoke_train] step={step} loss={loss.item():.5f} gnorm={gnorm:.4f} "
                f"nonzero={nonzero}/{len(trainable)} finite={finite} "
                f"time={dt:.2f}s peak_vram={peak_gb:.2f} GiB",
                flush=True,
            )
    if rank == 0:
        res = {
            "status": "SMOKE_TRAIN_PASS",
            "lora_params": n_params,
            "peak_vram_gib": round(torch.cuda.max_memory_allocated(device) / (1024 ** 3), 2),
            "step_seconds": round(dt, 2),
            "nonzero_grads": nonzero,
            "total_lora_tensors": len(trainable),
            "all_finite": finite,
        }
        Path("/work/smoke_train_result.json").write_text(json.dumps(res, indent=2) + "\n")
        print("SMOKE_TRAIN_PASS", flush=True)
    dist.destroy_process_group()


def _decode_and_save(engine, latent_v, latent_a, out_mp4: Path):
    video, audio = engine.post_process(latent_v, latent_a)
    if dist.get_rank() == 0:
        out_mp4.parent.mkdir(parents=True, exist_ok=True)
        import imageio
        import subprocess
        import wave

        vid_np = video.detach().cpu().numpy() if isinstance(video, torch.Tensor) else np.asarray(video)
        if vid_np.dtype != np.uint8:
            vid_np = np.clip(vid_np * 255.0 if vid_np.max() <= 1.5 else vid_np, 0, 255).astype(np.uint8)
        tmp_vid = out_mp4.with_suffix(".noaudio.mp4")
        fps = float(engine.config.fps)
        writer = imageio.get_writer(str(tmp_vid), fps=fps, codec="libx264", quality=8)
        for frame in vid_np:
            writer.append_data(frame)
        writer.close()

        if audio is not None:
            aud_np = audio.detach().cpu().float().numpy() if isinstance(audio, torch.Tensor) else np.asarray(audio, dtype=np.float32)
            if aud_np.ndim == 2 and aud_np.shape[0] <= 2 and aud_np.shape[1] > 2:
                aud_np = aud_np.T
            aud_i16 = (np.clip(aud_np, -1.0, 1.0) * 32767.0).astype(np.int16)
            tmp_wav = out_mp4.with_suffix(".wav")
            n_ch = 1 if aud_i16.ndim == 1 else aud_i16.shape[1]
            with wave.open(str(tmp_wav), "wb") as wf:
                wf.setnchannels(n_ch)
                wf.setsampwidth(2)
                wf.setframerate(44100)
                wf.writeframes(aud_i16.tobytes())
            subprocess.run(
                ["ffmpeg", "-y", "-i", str(tmp_vid), "-i", str(tmp_wav),
                 "-c:v", "copy", "-c:a", "aac", "-shortest", str(out_mp4)],
                check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            tmp_vid.unlink(missing_ok=True)
            tmp_wav.unlink(missing_ok=True)
        else:
            tmp_vid.rename(out_mp4)
        return vid_np, audio
    return None, None


def compute_video_metrics(ref_vid: np.ndarray, pred_vid: np.ndarray) -> dict:
    n = min(len(ref_vid), len(pred_vid))
    r = ref_vid[:n].astype(np.float64)
    p = pred_vid[:n].astype(np.float64)
    mse = np.mean((r - p) ** 2)
    psnr = float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-10)))
    r_y = 0.299 * r[..., 0] + 0.587 * r[..., 1] + 0.114 * r[..., 2]
    p_y = 0.299 * p[..., 0] + 0.587 * p[..., 1] + 0.114 * p[..., 2]
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    ssims = []
    for i in range(n):
        mu1, mu2 = r_y[i].mean(), p_y[i].mean()
        v1, v2 = r_y[i].var(), p_y[i].var()
        cov = np.mean((r_y[i] - mu1) * (p_y[i] - mu2))
        s = ((2 * mu1 * mu2 + c1) * (2 * cov + c2)) / ((mu1 ** 2 + mu2 ** 2 + c1) * (v1 + v2 + c2))
        ssims.append(float(s))
    return {"psnr": round(psnr, 3), "ssim": round(float(np.mean(ssims)), 4)}


def compute_latent_metrics(ref_l: torch.Tensor, pred_l: torch.Tensor) -> dict:
    rf = ref_l.float().flatten()
    pf = pred_l.float().flatten()
    mse = F.mse_loss(pf, rf).item()
    cos = F.cosine_similarity(pf.unsqueeze(0), rf.unsqueeze(0)).item()
    return {"latent_mse": round(mse, 5), "latent_cos": round(cos, 4)}


def run_euler_student(model, data_proxy, x1_v, x1_a, txt_feat, sigmas: list[float], device):
    num_steps = len(sigmas) - 1
    lat_v = x1_v.clone().to(device=device, dtype=torch.float32)
    lat_a = x1_a.clone().to(device=device, dtype=torch.float32)
    txt = txt_feat.to(device=device, dtype=torch.float32)
    t0 = time.time()
    with torch.inference_mode():
        for k in range(num_steps):
            s_cur = float(sigmas[k])
            s_nxt = float(sigmas[k + 1])
            dt = s_cur - s_nxt
            mi = make_single_model_input(lat_v, lat_a, txt, t_val=s_cur * 1000.0, device=device)
            packed = data_proxy.process_input(mi)
            out = model(*packed)
            v_v, v_a = data_proxy.process_output(out)
            lat_v = lat_v - dt * v_v.float()
            lat_a = lat_a - dt * v_a.float()
    torch.cuda.synchronize(device)
    return lat_v, lat_a, time.time() - t0


def mode_generate(args):
    rank, world, local_rank, device = setup_distributed()
    cfg = load_preview_config(args.ckpt_root, world)

    from inference.pipeline.pipeline import Magi2Pipeline
    from magi2_distill.distill_modules import sdpa_varlen_with_sink, diff_scatter_head_gather_seq, diff_scatter_seq_gather_head
    from inference.model import magi2_preview as mp
    from inference.infra.distributed import psm

    def _sdpa_attn(q, k, v, varlen_handler, cp_split_sizes, attn_softcap, attn_sinks):
        q_ = q.squeeze(0).bfloat16()
        k_ = k.squeeze(0).bfloat16()
        v_ = v.squeeze(0).bfloat16()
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

    os.environ["MAGI2_OFFLOAD_TEXT_ENC"] = "cpu"
    os.environ["MAGI2_OFFLOAD_MAGI2_PREVIEW"] = "roundtrip"
    os.environ["MAGI2_OFFLOAD_VAE"] = "cpu"
    pipe = Magi2Pipeline(cfg)
    engine = pipe.evaluator.inference_engine

    all_items = (
        [("test", i, p) for i, p in enumerate(TEST_PROMPTS[: args.num_test])]
        + [("train", i, p) for i, p in enumerate(TRAIN_PROMPTS[: args.num_train])]
    )

    from inference.common import OffloadUtils
    OffloadUtils.offload(engine.model)
    torch.cuda.empty_cache()
    encoded = {}
    with torch.inference_mode():
        ctx_null = engine.get_null_feature().cpu()
        for split, idx, prompt in all_items:
            encoded[(split, idx)] = engine.get_text_embedding(prompt).cpu()
    torch.cuda.empty_cache()

    engine.model.to(device)
    engine.model.eval()

    shift = float(cfg.evaluation_config.shift)
    engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
    t100_sigmas = [float(s) for s in engine.video_scheduler.sigmas.cpu().tolist()]

    def map_knots(num_steps: int):
        target_s = shifted_sigmas(num_steps, shift=shift)
        idxs = []
        for s in target_s:
            best = min(range(len(t100_sigmas)), key=lambda j: abs(t100_sigmas[j] - s))
            idxs.append(best)
        idxs[0] = 0
        idxs[-1] = 100
        actual_s = [t100_sigmas[j] for j in idxs]
        return idxs, actual_s

    knots_12_idx, knots_12_s = map_knots(12)
    knots_8_idx, knots_8_s = map_knots(8)
    if rank == 0:
        print(f"[generate] 12-step knot indices={knots_12_idx} sigmas={[round(x,4) for x in knots_12_s]}", flush=True)
        print(f"[generate]  8-step knot indices={knots_8_idx} sigmas={[round(x,4) for x in knots_8_s]}", flush=True)

    width, height, seconds = args.width, args.height, args.seconds
    engine.latent_height = height // cfg.evaluation_config.vae_stride[1]
    engine.latent_width = width // cfg.evaluation_config.vae_stride[2]
    num_frames = int(round(seconds * cfg.evaluation_config.fps))
    video_latent_len = (num_frames - 1) // 4 + 1
    audio_latent_len = int(round(seconds * cfg.evaluation_config.data_proxy_config.audio_latent_fps))
    if rank == 0:
        print(f"[generate] resolution={width}x{height} seconds={seconds} "
              f"video_latent_T={video_latent_len} H={engine.latent_height} W={engine.latent_width} audio_T={audio_latent_len}",
              flush=True)

    traj_dir = Path("/work/trajectories")
    base_dir = Path("/work/baselines")
    traj_dir.mkdir(parents=True, exist_ok=True)
    base_dir.mkdir(parents=True, exist_ok=True)

    baseline_summary = []
    for split, idx, prompt in all_items:
        out_pt = traj_dir / f"{split}_{idx:02d}.pt"
        seed = 1000 + idx if split == "train" else 2000 + idx
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        x1_v = torch.randn(1, engine.z_dim, video_latent_len, engine.latent_height, engine.latent_width,
                           dtype=torch.float32, device=device)
        x1_a = torch.randn(1, audio_latent_len, engine.audio_latent_dim,
                           dtype=torch.float32, device=device)
        ctx = encoded[(split, idx)].to(device)
        cnull = ctx_null.to(device)
        ref_a = torch.zeros(1, 0, engine.audio_latent_dim, dtype=torch.float32, device=device)

        if not out_pt.exists():
            engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
            engine.audio_scheduler.set_timesteps(100, device=device, shift=shift)
            video_cfgs, audio_cfgs = engine.sampler.precalculate_cfg(
                engine.video_scheduler.timesteps, video_latent_len, engine.cfg_config
            )
            lat_v = x1_v.clone()
            lat_a = x1_a.clone()
            needed = set(knots_12_idx) | set(knots_8_idx)
            saved_v = {0: lat_v.cpu().to(torch.bfloat16)}
            saved_a = {0: lat_a.cpu().to(torch.bfloat16)}

            t0 = time.time()
            with torch.inference_mode():
                for step_i, (t_step, v_cfg, a_cfg) in enumerate(
                    zip(engine.video_scheduler.timesteps, video_cfgs, audio_cfgs)
                ):
                    mi = engine.sampler.prepare_model_input(
                        latent=lat_v, audio_latent=lat_a,
                        txt_feat=ctx, null_txt_feat=cnull,
                        ref_audio_feat=ref_a, t=t_step, cfg_config=engine.cfg_config,
                    )
                    pred = engine.sampler.forward(mi)
                    lat_v, lat_a, _, _ = engine.sampler.step(
                        pred, lat_v, lat_a, v_cfg, a_cfg,
                        engine.video_scheduler, engine.audio_scheduler, t_step,
                        cfg_config=engine.cfg_config,
                    )
                    if (step_i + 1) in needed:
                        saved_v[step_i + 1] = lat_v.cpu().to(torch.bfloat16)
                        saved_a[step_i + 1] = lat_a.cpu().to(torch.bfloat16)
            torch.cuda.synchronize(device)
            teacher_time = time.time() - t0

            if rank == 0:
                payload = {
                    "split": split,
                    "idx": idx,
                    "prompt": prompt,
                    "seed": seed,
                    "width": width,
                    "height": height,
                    "seconds": seconds,
                    "shift": shift,
                    "teacher_time_s": round(teacher_time, 2),
                    "txt_feat": ctx.cpu().to(torch.bfloat16),
                    "knots_12_sigmas": knots_12_s,
                    "knots_12_v": [saved_v[j] for j in knots_12_idx],
                    "knots_12_a": [saved_a[j] for j in knots_12_idx],
                    "knots_8_sigmas": knots_8_s,
                    "knots_8_v": [saved_v[j] for j in knots_8_idx],
                    "knots_8_a": [saved_a[j] for j in knots_8_idx],
                    "x0_v": saved_v[100],
                    "x0_a": saved_a[100],
                }
                torch.save(payload, out_pt)
                print(f"[generate] Saved {out_pt.name} (100-step CFG teacher in {teacher_time:.1f}s)", flush=True)
            dist.barrier()
        else:
            if rank == 0:
                print(f"[generate] Skipping existing {out_pt.name}", flush=True)
            dist.barrier()

        if split == "test":
            data = torch.load(out_pt, map_location="cpu", weights_only=False)
            x0_v_ref = data["x0_v"].float().to(device)
            x0_a_ref = data["x0_a"].float().to(device)
            row = {"idx": idx, "prompt": prompt, "teacher_100_cfg_time_s": data["teacher_time_s"]}

            variants = {}
            for n_steps, ks in ((12, knots_12_s), (8, knots_8_s)):
                lv, la, dt_s = run_euler_student(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, ks, device)
                variants[f"undistilled_{n_steps}nfe_nocfg"] = (lv, la, dt_s)

                engine.video_scheduler.set_timesteps(n_steps, device=device, shift=shift)
                engine.audio_scheduler.set_timesteps(n_steps, device=device, shift=shift)
                vcfgs, acfgs = engine.sampler.precalculate_cfg(engine.video_scheduler.timesteps, video_latent_len, engine.cfg_config)
                lv_c, la_c = x1_v.clone(), x1_a.clone()
                t_c0 = time.time()
                with torch.inference_mode():
                    for ts, vc, ac in zip(engine.video_scheduler.timesteps, vcfgs, acfgs):
                        mi = engine.sampler.prepare_model_input(
                            latent=lv_c, audio_latent=la_c, txt_feat=ctx, null_txt_feat=cnull,
                            ref_audio_feat=ref_a, t=ts, cfg_config=engine.cfg_config,
                        )
                        pred = engine.sampler.forward(mi)
                        lv_c, la_c, _, _ = engine.sampler.step(
                            pred, lv_c, la_c, vc, ac, engine.video_scheduler, engine.audio_scheduler, ts, cfg_config=engine.cfg_config
                        )
                torch.cuda.synchronize(device)
                variants[f"undistilled_{n_steps}step_cfg"] = (lv_c, la_c, time.time() - t_c0)

            OffloadUtils.maybe_offload(engine.model, engine._preview_mode)
            torch.cuda.empty_cache()

            ref_vid, _ = _decode_and_save(engine, x0_v_ref, x0_a_ref, base_dir / f"test_{idx:02d}_teacher_100cfg.mp4")
            for vname, (lv, la, dt_s) in variants.items():
                pred_vid, _ = _decode_and_save(engine, lv, la, base_dir / f"test_{idx:02d}_{vname}.mp4")
                if rank == 0:
                    lm = compute_latent_metrics(x0_v_ref.cpu(), lv.cpu())
                    vm = compute_video_metrics(ref_vid, pred_vid)
                    am = compute_latent_metrics(x0_a_ref.cpu(), la.cpu())
                    row[vname] = {
                        "time_s": round(dt_s, 2),
                        **lm,
                        **vm,
                        "audio_latent_cos": am["latent_cos"],
                    }
            if rank == 0:
                baseline_summary.append(row)
                (base_dir / "baseline_metrics.json").write_text(json.dumps(baseline_summary, indent=2) + "\n")
                print(f"[baseline test_{idx:02d}] {json.dumps(row)}", flush=True)

            engine.model.to(device)
            dist.barrier()

    if rank == 0:
        print("GENERATE_AND_BASELINE_DONE", flush=True)
    dist.destroy_process_group()


def mode_train(args):
    rank, world, local_rank, device = setup_distributed()
    cfg = load_preview_config(args.ckpt_root, world)
    model = build_and_load_preview_model(cfg, device)
    data_proxy = build_data_proxy(cfg)

    from magi2_distill.distill_modules import attach_lora_and_enable_grad, lora_state_dict
    trainable = attach_lora_and_enable_grad(
        model, lora_rank=args.lora_rank, lora_alpha=args.lora_alpha, enable_grad_checkpoint=True
    )

    traj_files = sorted(Path("/work/trajectories").glob("train_*.pt"))
    assert len(traj_files) > 0, "No training trajectories found!"
    trajs = [torch.load(f, map_location="cpu", weights_only=False) for f in traj_files]
    K = args.target_nfe
    k_key_s = f"knots_{K}_sigmas"
    k_key_v = f"knots_{K}_v"
    k_key_a = f"knots_{K}_a"

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.999), weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=args.lr * 0.1)
    model.train()

    if rank == 0:
        print(f"[train] target_nfe={K}, trajectories={len(trajs)}, steps={args.steps}, "
              f"lora_rank={args.lora_rank}, lr={args.lr}, grad_accum={args.grad_accum}", flush=True)

    rng = np.random.default_rng(seed=42 + K)
    loss_log = []
    t_start = time.time()
    torch.cuda.reset_peak_memory_stats(device)

    for step in range(1, args.steps + 1):
        optimizer.zero_grad(set_to_none=True)
        total_loss_val = 0.0
        vel_loss_val = 0.0
        x0_loss_val = 0.0

        for _ in range(args.grad_accum):
            ti = int(rng.integers(0, len(trajs)))
            k = int(rng.integers(0, K))
            tr = trajs[ti]
            sigmas = tr[k_key_s]
            s_cur = float(sigmas[k])
            s_nxt = float(sigmas[k + 1])
            dt = max(s_cur - s_nxt, 1e-5)

            x_cur_v = tr[k_key_v][k].to(device=device, dtype=torch.float32)
            x_nxt_v = tr[k_key_v][k + 1].to(device=device, dtype=torch.float32)
            x0_v = tr["x0_v"].to(device=device, dtype=torch.float32)

            x_cur_a = tr[k_key_a][k].to(device=device, dtype=torch.float32)
            x_nxt_a = tr[k_key_a][k + 1].to(device=device, dtype=torch.float32)
            x0_a = tr["x0_a"].to(device=device, dtype=torch.float32)

            txt = tr["txt_feat"].to(device=device, dtype=torch.float32)

            v_tgt_v = (x_cur_v - x_nxt_v) / dt
            v_tgt_a = (x_cur_a - x_nxt_a) / dt

            mi = make_single_model_input(x_cur_v, x_cur_a, txt, t_val=s_cur * 1000.0, device=device)
            packed = data_proxy.process_input(mi)
            out = model(*packed)
            pred_v, pred_a = data_proxy.process_output(out)

            pred_vf = pred_v.float()
            pred_af = pred_a.float()

            l_vel = F.smooth_l1_loss(pred_vf, v_tgt_v) + 0.5 * F.smooth_l1_loss(pred_af, v_tgt_a)
            x0_hat_v = x_cur_v - s_cur * pred_vf
            x0_hat_a = x_cur_a - s_cur * pred_af
            l_x0 = F.smooth_l1_loss(x0_hat_v, x0_v) + 0.5 * F.smooth_l1_loss(x0_hat_a, x0_a)

            loss = (l_vel + 0.25 * l_x0) / args.grad_accum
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

        if step % 10 == 0 or step == 1 or step == args.steps:
            elapsed = time.time() - t_start
            peak_gb = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
            rec = {
                "step": step,
                "loss": round(total_loss_val, 5),
                "vel_loss": round(vel_loss_val, 5),
                "x0_loss": round(x0_loss_val, 5),
                "gnorm": round(gnorm, 4),
                "lr": round(scheduler.get_last_lr()[0], 7),
                "elapsed_s": round(elapsed, 1),
                "peak_vram_gib": round(peak_gb, 2),
            }
            loss_log.append(rec)
            if rank == 0:
                print(f"[train {K}nfe] {json.dumps(rec)}", flush=True)

    if rank == 0:
        ckpt_path = Path(f"/work/checkpoints/lora_{K}nfe.pt")
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "target_nfe": K,
            "lora_rank": args.lora_rank,
            "lora_alpha": args.lora_alpha,
            "steps": args.steps,
            "state_dict": lora_state_dict(model),
            "loss_log": loss_log,
        }, ckpt_path)
        print(f"TRAIN_{K}NFE_DONE saved={ckpt_path}", flush=True)
    dist.destroy_process_group()


def mode_eval(args):
    rank, world, local_rank, device = setup_distributed()
    cfg = load_preview_config(args.ckpt_root, world)

    from inference.pipeline.pipeline import Magi2Pipeline
    from inference.common import OffloadUtils
    from magi2_distill.distill_modules import attach_lora_and_enable_grad, load_lora_state_dict

    os.environ["MAGI2_OFFLOAD_TEXT_ENC"] = "cpu"
    os.environ["MAGI2_OFFLOAD_MAGI2_PREVIEW"] = "roundtrip"
    os.environ["MAGI2_OFFLOAD_VAE"] = "cpu"
    pipe = Magi2Pipeline(cfg)
    engine = pipe.evaluator.inference_engine

    torch.cuda.empty_cache()

    ckpt = torch.load(args.lora_ckpt, map_location="cpu", weights_only=False)
    K = int(ckpt["target_nfe"])
    attach_lora_and_enable_grad(
        engine.model,
        lora_rank=int(ckpt["lora_rank"]),
        lora_alpha=float(ckpt["lora_alpha"]),
        enable_grad_checkpoint=False,
    )
    loaded = load_lora_state_dict(engine.model, ckpt["state_dict"])
    engine.model.to(device)
    engine.model.eval()
    if rank == 0:
        print(f"[eval] Loaded {loaded} LoRA tensors for {K}-NFE student from {args.lora_ckpt}", flush=True)

    test_files = sorted(Path("/work/trajectories").glob("test_*.pt"))
    eval_dir = Path(f"/work/eval/{K}nfe")
    eval_dir.mkdir(parents=True, exist_ok=True)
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

        OffloadUtils.maybe_offload(engine.model, engine._preview_mode)
        torch.cuda.empty_cache()

        pred_vid, _ = _decode_and_save(engine, lat_v, lat_a, eval_dir / f"test_{idx:02d}_distilled_{K}nfe.mp4")
        if rank == 0:
            import imageio
            ref_mp4 = base_dir / f"test_{idx:02d}_teacher_100cfg.mp4"
            ref_reader = imageio.get_reader(str(ref_mp4))
            ref_vid = np.stack([frame for frame in ref_reader], axis=0)
            ref_reader.close()

            lm = compute_latent_metrics(x0_v_ref.cpu(), lat_v.cpu())
            vm = compute_video_metrics(ref_vid, pred_vid)
            am = compute_latent_metrics(x0_a_ref.cpu(), lat_a.cpu())
            row = {
                "idx": idx,
                "prompt": data["prompt"],
                "target_nfe": K,
                "teacher_100_cfg_time_s": data["teacher_time_s"],
                "student_time_s": round(student_time, 2),
                "speedup_vs_100cfg": round(data["teacher_time_s"] / max(student_time, 1e-3), 2),
                **lm,
                **vm,
                "audio_latent_cos": am["latent_cos"],
            }
            results.append(row)
            print(f"[eval {K}nfe test_{idx:02d}] {json.dumps(row)}", flush=True)

        engine.model.to(device)
        dist.barrier()

    if rank == 0:
        (eval_dir / "eval_metrics.json").write_text(json.dumps(results, indent=2) + "\n")
        print(f"EVAL_{K}NFE_DONE", flush=True)
    dist.destroy_process_group()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke_train", "generate", "train", "eval"), required=True)
    p.add_argument("--ckpt-root", default="/models")
    p.add_argument("--width", type=int, default=448)
    p.add_argument("--height", type=int, default=256)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--num-train", type=int, default=16)
    p.add_argument("--num-test", type=int, default=4)
    p.add_argument("--target-nfe", type=int, default=12)
    p.add_argument("--lora-rank", type=int, default=32)
    p.add_argument("--lora-alpha", type=float, default=32.0)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--lora-ckpt", default="")
    args = p.parse_args()

    if args.mode == "smoke_train":
        mode_smoke_train(args)
    elif args.mode == "generate":
        mode_generate(args)
    elif args.mode == "train":
        mode_train(args)
    elif args.mode == "eval":
        mode_eval(args)


if __name__ == "__main__":
    main()
