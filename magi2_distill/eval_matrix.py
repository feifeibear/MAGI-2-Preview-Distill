"""MAGI-2-Preview v2 8-NFE Generalization Matrix:
Tests Multi-Duration (5s / 15s) x Multi-Resolution (448x256 / 640x384 / 896x512) x Multi-Scene I2V
comparing 100-step CFG Teacher vs Undistilled 8 NFE vs v2 Self-Forcing 8 NFE Merged (Zero-Overhead).
"""
from __future__ import annotations

import gc
import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist

from magi2_distill.engine_v1 import (
    _decode_and_save,
    compute_latent_metrics,
    compute_video_metrics,
    run_euler_student,
    setup_distributed,
    shifted_sigmas,
)
from magi2_distill.engine_v2 import (
    _build_pipeline,
    compute_video_auto_judge,
    merge_lora_into_base_model,
    run_euler_student_i2v,
)


CASES = [
    # 1. Multi-Duration (448x256 T2V)
    {"id": "dur_5s_sailboat", "group": "duration", "task": "t2v", "w": 448, "h": 256, "sec": 5.0, "seed": 8101,
     "prompt": "A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples."},
    {"id": "dur_15s_sailboat", "group": "duration", "task": "t2v", "w": 448, "h": 256, "sec": 15.0, "seed": 8102,
     "prompt": "A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples."},
    {"id": "dur_15s_frisbee", "group": "duration", "task": "t2v", "w": 448, "h": 256, "sec": 15.0, "seed": 8103,
     "prompt": "A golden retriever leaping through mid-air to catch a red frisbee over a green park lawn, water droplets flying, high-speed dynamic action."},
    # 2. Multi-Resolution (Preview T2V)
    {"id": "res_640x384_5s_craftsman", "group": "resolution", "task": "t2v", "w": 640, "h": 384, "sec": 5.0, "seed": 8201,
     "prompt": "Close-up portrait of an elderly craftsman's weathered hands carefully carving a small wooden bird with a chisel, warm workshop light."},
    {"id": "res_640x384_10s_dancer", "group": "resolution", "task": "t2v", "w": 640, "h": 384, "sec": 10.0, "seed": 8202, "run_teacher": False,
     "prompt": "A street dancer performing energetic breakdance moves in an urban plaza at dusk, warm streetlights, dynamic tracking camera shot."},
    {"id": "res_896x512_5s_sailboat", "group": "resolution", "task": "t2v", "w": 896, "h": 512, "sec": 5.0, "seed": 8203, "run_teacher": False,
     "prompt": "A wooden sailboat gliding peacefully across a calm lake at sunrise, pink and orange sky reflected on the water, gentle ripples."},
    # res_896x512_10s_car: confirmed >71.12 GiB HBM OOM on 4x72 GiB BF16 (64.95 GiB weights + 10s 896x512 activations); requires NVFP4/8-card.
    # 3. Multi-Scene I2V (Single-Image Reference)
    {"id": "i2v_448_10s_face", "group": "i2v", "task": "i2v", "w": 448, "h": 256, "sec": 10.0, "seed": 8301,
     "ref_mp4": "/work/baselines_v2/v2_test_00_teacher_100cfg.mp4",
     "prompt": "<Figure 1> The elderly craftsman carefully carves the wooden bird with his chisel, fingers shifting steadily in warm workshop light."},
    {"id": "i2v_448_10s_motion", "group": "i2v", "task": "i2v", "w": 448, "h": 256, "sec": 10.0, "seed": 8302,
     "ref_mp4": "/work/baselines_v2/v2_test_04_teacher_100cfg.mp4",
     "prompt": "<Figure 1> The golden retriever leaps forward energetically across the sunlit green lawn to catch the red frisbee as water droplets spray."},
    {"id": "i2v_448_10s_lowlight", "group": "i2v", "task": "i2v", "w": 448, "h": 256, "sec": 10.0, "seed": 8303,
     "ref_mp4": "/work/baselines_v2/v2_test_10_teacher_100cfg.mp4",
     "prompt": "<Figure 1> The warm candle flame flickers gently on the antique oak desk in the dark Victorian library as tiny dust motes drift through the golden light."},
    {"id": "i2v_896x512_5s_car", "group": "i2v", "task": "i2v", "w": 896, "h": 512, "sec": 5.0, "seed": 8304, "run_teacher": False,
     "ref_mp4": "/work/baselines_v2/v2_test_06_teacher_100cfg.mp4",
     "prompt": "<Figure 1> Smooth cinematic camera orbits slowly around the vintage red sports car on the coastal cliff road as ocean waves crash below at sunset."},
]


def main():
    torch._dynamo.config.disable = True
    rank, world, local_rank, device = setup_distributed()
    cfg, engine = _build_pipeline("/models", world)
    from inference.common import OffloadUtils
    from inference.pipeline.sampler import SamplerInput

    out_dir = Path("/work/eval_v2/matrix")
    out_dir.mkdir(parents=True, exist_ok=True)
    ref_dir = out_dir / "refs"
    ref_dir.mkdir(parents=True, exist_ok=True)

    # Extract reference PNGs for I2V cases on rank 0
    if rank == 0:
        for c in CASES:
            if c["task"] == "i2v":
                png_p = str(ref_dir / f"{c['id']}_ref.png")
                subprocess.run(
                    ["/usr/bin/ffmpeg", "-y", "-ss", "0.5", "-i", c["ref_mp4"], "-frames:v", "1", png_p],
                    check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
                )
    dist.barrier()

    shift = float(cfg.evaluation_config.shift)
    engine.video_scheduler.set_timesteps(100, device=device, shift=shift)
    t100_sigmas = [float(s) for s in engine.video_scheduler.sigmas.cpu().tolist()]
    target_s8 = shifted_sigmas(8, shift=shift)
    idxs8 = [min(range(len(t100_sigmas)), key=lambda j: abs(t100_sigmas[j] - s)) for s in target_s8]
    idxs8[0], idxs8[-1] = 0, 100
    sigmas8 = [t100_sigmas[j] for j in idxs8]

    # Phase 0: Encode all prompts & I2V images while preview model is offloaded
    OffloadUtils.offload(engine.model)
    torch.cuda.empty_cache()
    prepared = []
    with torch.inference_mode():
        ctx_null = engine.get_null_feature().cpu()
        for c in CASES:
            lat_h = c["h"] // cfg.evaluation_config.vae_stride[1]
            lat_w = c["w"] // cfg.evaluation_config.vae_stride[2]
            num_frames = int(round(c["sec"] * cfg.evaluation_config.fps))
            vid_t = (num_frames - 1) // 4 + 1
            aud_t = int(round(c["sec"] * cfg.evaluation_config.data_proxy_config.audio_latent_fps))
            if c["task"] == "i2v":
                png_p = str(ref_dir / f"{c['id']}_ref.png")
                rf, rl, rids = engine._encode_images(png_p, c["h"], c["w"])
                p_full = engine._ensure_figure_tokens(c["prompt"], rids.reshape(-1).tolist())
                ctx = engine.get_text_embedding(p_full)
                st = engine.get_special_token(p_full, rids, ctx).unsqueeze(0)
                prepared.append({**c, "lat_h": lat_h, "lat_w": lat_w, "vid_t": vid_t, "aud_t": aud_t,
                                 "ctx": ctx.cpu(), "rf": rf.cpu(), "rl": rl.cpu(), "st": st.cpu()})
            else:
                ctx = engine.get_text_embedding(c["prompt"])
                prepared.append({**c, "lat_h": lat_h, "lat_w": lat_w, "vid_t": vid_t, "aud_t": aud_t,
                                 "ctx": ctx.cpu(), "rf": None, "rl": None, "st": None})
    torch.cuda.empty_cache()
    if rank == 0:
        print(f"[matrix] Encoded {len(prepared)} cases cleanly", flush=True)

    # Phase 1: Base weights -> Teacher 100-step CFG + Undistilled 8 NFE (No CFG)
    engine.model.to(device)
    engine.model.eval()
    base_res = {}
    for item in prepared:
        cid = item["id"]
        torch.manual_seed(item["seed"])
        torch.cuda.manual_seed_all(item["seed"])
        x1_v = torch.randn(1, engine.z_dim, item["vid_t"], item["lat_h"], item["lat_w"], dtype=torch.float32, device=device)
        x1_a = torch.randn(1, item["aud_t"], engine.audio_latent_dim, dtype=torch.float32, device=device)
        ref_a = torch.zeros(1, 0, engine.audio_latent_dim, dtype=torch.float32, device=device)
        ctx = item["ctx"].to(device)
        cnull = ctx_null.to(device)
        rf = item["rf"].to(device) if item["rf"] is not None else None
        rl = item["rl"].to(device) if item["rl"] is not None else None
        st = item["st"].to(device) if item["st"] is not None else None

        ok = True
        err_msg = ""
        tv = ta = uv = ua = None
        t_teacher = t_u8 = peak_u8 = 0.0
        try:
            torch.cuda.reset_peak_memory_stats(device)
            if item["task"] == "i2v":
                uv, ua, t_u8 = run_euler_student_i2v(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, sigmas8, device, rf, rl, st)
            else:
                uv, ua, t_u8 = run_euler_student(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, sigmas8, device)
            peak_u8 = torch.cuda.max_memory_allocated(device) / (1024 ** 3)

            if item.get("run_teacher", True):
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
        except torch.OutOfMemoryError as e:
            ok = False
            err_msg = f"OOM: {e}"
            torch.cuda.empty_cache()

        # Sync ok flag across ranks
        ok_t = torch.tensor([1 if ok else 0], device=device)
        dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
        ok = bool(ok_t.item() == 1)

        if ok:
            base_res[cid] = {
                "ok": True, "x1_v": x1_v.cpu(), "x1_a": x1_a.cpu(),
                "tv": tv.cpu() if tv is not None else None, "ta": ta.cpu() if ta is not None else None,
                "t_teacher": t_teacher,
                "uv": uv.cpu(), "ua": ua.cpu(), "t_u8": t_u8, "peak_u8": peak_u8,
            }
            if rank == 0:
                print(f"[matrix base {cid}] {item['w']}x{item['h']} {item['sec']}s {item['task']} | teacher={t_teacher:.1f}s u8={t_u8:.2f}s peak={peak_u8:.2f}GiB", flush=True)
        else:
            base_res[cid] = {"ok": False, "error": err_msg}
            if rank == 0:
                print(f"[matrix base {cid}] FAILED: {err_msg}", flush=True)
        del x1_v, x1_a, tv, ta, uv, ua
        torch.cuda.empty_cache()
        dist.barrier()

    # Phase 2: Merge lora_v2_8nfe.pt in-place (224 layers, ZERO wrapper overhead!) -> run v2 8 NFE Merged!
    ckpt = torch.load("/work/checkpoints_v2/lora_v2_8nfe.pt", map_location="cpu", weights_only=False)
    merged = merge_lora_into_base_model(engine.model, ckpt)
    if rank == 0:
        print(f"[matrix] Merged {merged} layers from lora_v2_8nfe.pt in-place!", flush=True)

    v2_res = {}
    for item in prepared:
        cid = item["id"]
        if not base_res[cid]["ok"]:
            continue
        bo = base_res[cid]
        x1_v = bo["x1_v"].to(device)
        x1_a = bo["x1_a"].to(device)
        ctx = item["ctx"].to(device)
        rf = item["rf"].to(device) if item["rf"] is not None else None
        rl = item["rl"].to(device) if item["rl"] is not None else None
        st = item["st"].to(device) if item["st"] is not None else None

        torch.cuda.reset_peak_memory_stats(device)
        if item["task"] == "i2v":
            dv, da, t_v2 = run_euler_student_i2v(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, sigmas8, device, rf, rl, st)
        else:
            dv, da, t_v2 = run_euler_student(engine.model, engine.sampler.data_proxy, x1_v, x1_a, ctx, sigmas8, device)
        peak_v2 = torch.cuda.max_memory_allocated(device) / (1024 ** 3)
        v2_res[cid] = {"dv": dv.cpu(), "da": da.cpu(), "t_v2": t_v2, "peak_v2": peak_v2}
        if rank == 0:
            print(f"[matrix v2 {cid}] v2_8nfe={t_v2:.2f}s speedup={bo['t_teacher']/max(t_v2,1e-3):.1f}x peak={peak_v2:.2f}GiB", flush=True)
        del x1_v, x1_a, dv, da
        torch.cuda.empty_cache()

    # Phase 3: Drop preview model completely & decode all MP4s + metrics + 1x3 comparison videos!
    engine.model = None
    engine.sampler.model = None
    gc.collect()
    torch.cuda.empty_cache()

    summary = []
    sbs_targets = {"dur_15s_sailboat", "dur_15s_frisbee", "res_896x512_5s_sailboat", "i2v_448_10s_motion", "i2v_896x512_5s_car"}
    for item in prepared:
        cid = item["id"]
        bo = base_res[cid]
        if not bo["ok"]:
            if rank == 0:
                summary.append({"id": cid, "group": item["group"], "task": item["task"], "w": item["w"], "h": item["h"], "sec": item["sec"], "ok": False, "error": bo["error"]})
            continue
        do = v2_res[cid]
        has_t = bo["tv"] is not None
        t_mp4 = out_dir / f"{cid}_teacher.mp4"
        u_mp4 = out_dir / f"{cid}_u8.mp4"
        d_mp4 = out_dir / f"{cid}_v2_8nfe.mp4"
        ref_vid = None
        if has_t:
            ref_vid, _ = _decode_and_save(engine, bo["tv"].to(device), bo["ta"].to(device), t_mp4)
        u_vid, _ = _decode_and_save(engine, bo["uv"].to(device), bo["ua"].to(device), u_mp4)
        d_vid, _ = _decode_and_save(engine, do["dv"].to(device), do["da"].to(device), d_mp4)
        if rank == 0:
            if has_t:
                lm_u, vm_u, am_u = compute_latent_metrics(bo["tv"], bo["uv"]), compute_video_metrics(ref_vid, u_vid), compute_latent_metrics(bo["ta"], bo["ua"])
                lm_d, vm_d, am_d = compute_latent_metrics(bo["tv"], do["dv"]), compute_video_metrics(ref_vid, d_vid), compute_latent_metrics(bo["ta"], do["da"])
                ju, jd = compute_video_auto_judge(str(u_mp4), str(t_mp4)), compute_video_auto_judge(str(d_mp4), str(t_mp4))
                rec = {
                    "id": cid, "group": item["group"], "task": item["task"],
                    "w": item["w"], "h": item["h"], "sec": item["sec"], "ok": True, "has_teacher": True,
                    "teacher_100cfg_s": round(bo["t_teacher"], 2),
                    "u8": {"time_s": round(bo["t_u8"], 2), "peak_gib": round(bo["peak_u8"], 2), **lm_u, **vm_u, "audio_cos": am_u["latent_cos"], "judge": ju},
                    "v2_8nfe": {"time_s": round(do["t_v2"], 2), "speedup": round(bo["t_teacher"]/max(do["t_v2"],1e-3), 2), "peak_gib": round(do["peak_v2"], 2), **lm_d, **vm_d, "audio_cos": am_d["latent_cos"], "judge": jd},
                }
                print(f"[matrix DONE {cid}] {item['w']}x{item['h']} {item['sec']}s {item['task']} | v2={do['t_v2']:.2f}s ({rec['v2_8nfe']['speedup']}x) | Cos: {lm_u['latent_cos']}->{lm_d['latent_cos']} | SSIM: {vm_u['ssim']}->{vm_d['ssim']} | STFT: {ju.get('audio_stft_cos')}->{jd.get('audio_stft_cos')} | Blk/Flsh: {jd['black_frame_ratio']}/{jd['flash_spike_ratio']}", flush=True)
            else:
                ju, jd = compute_video_auto_judge(str(u_mp4)), compute_video_auto_judge(str(d_mp4))
                rec = {
                    "id": cid, "group": item["group"], "task": item["task"],
                    "w": item["w"], "h": item["h"], "sec": item["sec"], "ok": True, "has_teacher": False,
                    "note": "Teacher 100-step CFG (batch_cfg=2) OOMs on 4x72GiB; 8-NFE No-CFG student fits cleanly!",
                    "u8": {"time_s": round(bo["t_u8"], 2), "peak_gib": round(bo["peak_u8"], 2), "judge": ju},
                    "v2_8nfe": {"time_s": round(do["t_v2"], 2), "peak_gib": round(do["peak_v2"], 2), "judge": jd},
                }
                print(f"[matrix DONE {cid}] {item['w']}x{item['h']} {item['sec']}s {item['task']} (NoCFG-Only!) | v2={do['t_v2']:.2f}s peak={do['peak_v2']:.2f}GiB | Sharp: {ju['laplacian_sharpness']}->{jd['laplacian_sharpness']} | Blk/Flsh: {jd['black_frame_ratio']}/{jd['flash_spike_ratio']}", flush=True)
            summary.append(rec)

            if cid in sbs_targets:
                if has_t:
                    sbs_p = str(out_dir / f"{cid}_compare_1x3.mp4")
                    fc = (
                        f"[0:v]drawtext=text='Teacher 100CFG ({bo['t_teacher']:.0f}s)':x=8:y=8:fontsize=16:fontcolor=white:box=1:boxcolor=black@0.6[v0];"
                        f"[1:v]drawtext=text='Undistilled 8NFE ({bo['t_u8']:.1f}s)':x=8:y=8:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.6[v1];"
                        f"[2:v]drawtext=text='v2 8NFE Merged ({do['t_v2']:.1f}s, {rec['v2_8nfe']['speedup']:.1f}x)':x=8:y=8:fontsize=16:fontcolor=cyan:box=1:boxcolor=black@0.6[v2];"
                        "[v0][v1][v2]hstack=inputs=3[v]"
                    )
                    subprocess.run([
                        "/usr/bin/ffmpeg", "-y", "-i", str(t_mp4), "-i", str(u_mp4), "-i", str(d_mp4),
                        "-filter_complex", fc, "-map", "[v]", "-map", "2:a?",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", sbs_p
                    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                else:
                    sbs_p = str(out_dir / f"{cid}_compare_1x2.mp4")
                    fc = (
                        f"[0:v]drawtext=text='Undistilled 8NFE ({bo['t_u8']:.1f}s)':x=8:y=8:fontsize=20:fontcolor=yellow:box=1:boxcolor=black@0.6[v0];"
                        f"[1:v]drawtext=text='v2 8NFE Merged ({do['t_v2']:.1f}s)':x=8:y=8:fontsize=20:fontcolor=cyan:box=1:boxcolor=black@0.6[v1];"
                        "[v0][v1]hstack=inputs=2[v]"
                    )
                    subprocess.run([
                        "/usr/bin/ffmpeg", "-y", "-i", str(u_mp4), "-i", str(d_mp4),
                        "-filter_complex", fc, "-map", "[v]", "-map", "1:a?",
                        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "22", "-preset", "fast",
                        "-c:a", "aac", "-b:a", "128k", "-shortest", sbs_p
                    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
                print(f"[matrix SBS] {sbs_p}", flush=True)
        dist.barrier()

    if rank == 0:
        (out_dir / "matrix_metrics.json").write_text(json.dumps(summary, indent=2) + chr(10))
        print("MATRIX_EVAL_ALL_DONE", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
