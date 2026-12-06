"""D2 Hardened Zero-Overhead In-Place Merge Helper (v4) for MAGI-2-Preview v2 8-NFE.
Caller contract for cross-process sidecar double-merge guard:
- Cross-process / post-restart protection requires callers to explicitly pass the same `manifest_path`
  on both merge and subsequent load/re-merge calls; omitting `manifest_path` only enforces in-process checks.
Note on API vs meta_v2:
- meta_v2 merge_v2_lora.py returns int (224) for lightweight downstream compatibility.
- This D2 hardened helper returns an audit metadata dict {'merged_layers': 224, 'pre_fp', 'post_fp', 'lora_sha256', ...}.
  Do NOT silently overwrite meta_v2 without updating caller expectations.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

EXPECTED_LORA_SHA256 = "65e25c351713937f58d981e1a896ff8ebf6126b1f110046c0ffdc03a82d807cd"
EXPECTED_MERGED_LAYERS = 224
EXPECTED_LORA_RANK = 32
MERGE_SENTINEL_ATTR = "_magi2_v2_8nfe_merged_meta"
KNOWN_MERGED_FPS: set[str] = set()

EXACT_8NFE_SIGMAS_SHIFT7: list[float] = [
    0.9998570084571838,
    0.9807354211807251,
    0.9543717503547668,
    0.922400951385498,
    0.87478107213974,
    0.8107281923294067,
    0.6997198462486267,
    0.5109485983848572,
    0.0,
]


def verify_sha256(path: str | Path, expected: str = EXPECTED_LORA_SHA256) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    got = h.hexdigest()
    if expected and got != expected:
        raise ValueError(f"SHA256 mismatch for {path}: got {got}, expected {expected}")
    return got


def get_8nfe_sigmas(shift: float = 7.0) -> list[float]:
    if abs(float(shift) - 7.0) > 1e-6:
        raise ValueError(f"v2 8-NFE checkpoint was trained exclusively with shift=7.0, got shift={shift}")
    return list(EXACT_8NFE_SIGMAS_SHIFT7)


def _canonical_target_name(name: str) -> str:
    return name[:-7] if name.endswith(".weight") else name


def _parse_and_validate_lora_pairs(ckpt: Mapping) -> tuple[dict[str, dict[str, Any]], float]:
    import torch

    sd = ckpt["state_dict"]
    rank = int(ckpt.get("lora_rank", 32))
    alpha = float(ckpt.get("lora_alpha", 32.0))
    if rank != EXPECTED_LORA_RANK or abs(alpha - 32.0) > 1e-6:
        raise ValueError(f"Unexpected LoRA config: rank={rank}, alpha={alpha} (expected 32/32)")
    scale = alpha / float(rank)
    by_mod: dict[str, dict[str, Any]] = {}
    for k, v in sd.items():
        if k.endswith(".lora_A"):
            by_mod.setdefault(k[:-7], {})["A"] = v
        elif k.endswith(".lora_B"):
            by_mod.setdefault(k[:-7], {})["B"] = v
    if len(by_mod) != EXPECTED_MERGED_LAYERS:
        raise ValueError(f"Expected {EXPECTED_MERGED_LAYERS} LoRA modules, found {len(by_mod)}")
    for mod_name in sorted(by_mod.keys()):
        pair = by_mod[mod_name]
        if "A" not in pair or "B" not in pair:
            raise ValueError(f"Preflight failed: missing A or B tensor at {mod_name}")
        A, B = pair["A"], pair["B"]
        if A.ndim != 2 or B.ndim != 2:
            raise RuntimeError(f"Preflight failed: non-2D LoRA tensor at {mod_name}: B={tuple(B.shape)} A={tuple(A.shape)}")
        if B.shape[1] != A.shape[0] or A.shape[0] != EXPECTED_LORA_RANK:
            raise RuntimeError(
                f"Preflight failed: LoRA inner dim/rank mismatch at {mod_name}: "
                f"B={tuple(B.shape)} A={tuple(A.shape)} expected_rank={EXPECTED_LORA_RANK}"
            )
        if not bool(torch.isfinite(A).all().item()) or not bool(torch.isfinite(B).all().item()):
            raise RuntimeError(f"Preflight failed: non-finite (NaN/Inf) LoRA weight at {mod_name}")
    return by_mod, scale


def _validate_weight_vs_lora_shape(name: str, w_shape: tuple[int, ...], b_shape: tuple[int, ...], a_shape: tuple[int, ...]) -> None:
    d_shape = (b_shape[0], a_shape[1])
    if w_shape == d_shape:
        return
    if len(w_shape) == 2 and w_shape[1] == d_shape[1] and w_shape[0] % d_shape[0] == 0:
        return
    if len(w_shape) == 3 and w_shape[1:] == d_shape:
        return
    raise RuntimeError(f"Preflight shape mismatch at {name}: weight={w_shape} vs delta={d_shape}")


def compute_canonical_224_byte_fingerprint(canonical_weights: Mapping[str, Any], target_names: list[str]) -> str:
    """Byte-exact SHA256 fingerprint across ALL 224 LoRA target weights using canonical module names (no .weight suffix).
    Produces identical hashes for nn.Module and state_dict containing identical weights.
    """
    import torch

    h = hashlib.sha256()
    for name in sorted(_canonical_target_name(n) for n in target_names):
        w = canonical_weights[name]
        raw = w.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes()
        h.update(f"{name}:{tuple(w.shape)}:{w.dtype}:".encode("utf-8"))
        h.update(raw)
    return h.hexdigest()


def compute_model_target_fingerprint(model: Any, target_names: list[str]) -> str:
    named_mods = dict(model.named_modules())
    return compute_canonical_224_byte_fingerprint({m: named_mods[m].weight.data for m in target_names}, target_names)


def compute_state_dict_target_fingerprint(state_dict: Mapping[str, Any], target_names: list[str]) -> str:
    return compute_canonical_224_byte_fingerprint({m: state_dict[f"{m}.weight"] for m in target_names}, target_names)


def _load_known_fps(manifest_path: str | Path | None) -> set[str]:
    fps = set(KNOWN_MERGED_FPS)
    if manifest_path is not None and Path(manifest_path).exists():
        data = json.loads(Path(manifest_path).read_text())
        if isinstance(data, dict) and data.get("post_fp"):
            fps.add(str(data["post_fp"]))
    return fps


BASE_MODEL_REVISION = "2dea51b64db47ee5b4402d36fd90829a0c58913b"


def _save_manifest(manifest_path: str | Path | None, meta: dict[str, Any], target_names: list[str]) -> None:
    if manifest_path is None:
        return
    p = Path(manifest_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    save_obj = {
        "base_model_revision": BASE_MODEL_REVISION,
        "lora_sha256": meta["lora_sha256"],
        "merged_layers": meta["merged_layers"],
        "canonical_targets_sha256": hashlib.sha256("\n".join(sorted(target_names)).encode("utf-8")).hexdigest(),
        "pre_fp": meta["pre_fp"],
        "post_fp": meta["post_fp"],
        "offload_backup_refreshed": meta.get("offload_backup_refreshed", False),
    }
    p.write_text(json.dumps(save_obj, indent=2) + "\n")


def refresh_offload_backup_if_present(model: Any, target_names: list[str]) -> bool:
    """Refresh MAGI-2 OffloadUtils ROUNDTRIP CPU backup (_BACKUP_ATTR) in-place for all 224 merged layers.
    Real layout (verified in inference/common/offload_utils.py & module_state_backup.py):
      backup = (module_param_backup: dict[str, Tensor], module_buffer_backup: dict[str, Tensor], other_backup: dict)
    Fail-closed: raises immediately if _BACKUP_ATTR exists but any target key is missing or backup shape is invalid.
    Returns False ONLY when the model has no _BACKUP_ATTR (i.e. OffloadUtils ROUNDTRIP not configured).
    """
    from inference.common.offload_utils import _BACKUP_ATTR

    if not hasattr(model, _BACKUP_ATTR):
        return False
    backup = getattr(model, _BACKUP_ATTR)
    if not (isinstance(backup, tuple) and len(backup) == 3 and isinstance(backup[0], dict)):
        raise RuntimeError(f"Unexpected OffloadUtils backup structure: {type(backup)}")
    module_param_backup = backup[0]
    named_mods = dict(model.named_modules())
    refreshed = 0
    for mod_name in target_names:
        key = f"{mod_name}.weight"
        if key not in module_param_backup:
            raise KeyError(f"OffloadUtils CPU backup missing expected parameter key: {key}")
        module_param_backup[key].copy_(named_mods[mod_name].weight.data.detach().cpu())
        refreshed += 1
    if refreshed != len(target_names):
        raise RuntimeError(f"Expected to refresh {len(target_names)} backup tensors, got {refreshed}")
    return True


def assert_merged_fingerprint(model: Any, expected_fp: str | None = None) -> str:
    meta = getattr(model, MERGE_SENTINEL_ATTR, None)
    if meta is None:
        raise RuntimeError("Guard failure: model has no merged sentinel metadata.")
    exp = expected_fp or meta["post_fp"]
    cur = compute_model_target_fingerprint(model, meta["target_names"])
    if cur != exp:
        raise RuntimeError(
            f"Guard failure: 224-layer weight fingerprint mismatch! expected={exp[:16]}... got={cur[:16]}... "
            "(weights may have been reverted to unmerged base after offload/reload!)"
        )
    return cur


def merge_lora_into_base_model(
    model: Any,
    ckpt_path: str | Path,
    verify: bool = True,
    manifest_path: str | Path | None = None,
    refresh_offload: bool = True,
    ckpt_override: Mapping | None = None,
) -> dict[str, Any]:
    """All-or-nothing 224-layer preflight (keys, shapes, A/B 2D, inner_dim==rank==32, finite)
    + true storage-level in-place copy_() merge + canonical cross-entry/cross-process double-merge guard.
    Failure recovery rule: if an OOM/comm error occurs mid-write, discard model and reload clean base.
    """
    import torch

    if getattr(model, MERGE_SENTINEL_ATTR, None) is not None:
        raise RuntimeError("Refusing double-merge: model already carries merged sentinel metadata.")
    got_sha = verify_sha256(ckpt_path) if (verify and ckpt_override is None) else "override_or_unverified"
    ckpt = ckpt_override if ckpt_override is not None else torch.load(ckpt_path, map_location="cpu", weights_only=False)
    by_mod, scale = _parse_and_validate_lora_pairs(ckpt)
    target_names = sorted(by_mod.keys())
    named_mods = dict(model.named_modules())

    missing = [m for m in target_names if m not in named_mods]
    if missing:
        raise KeyError(f"Preflight failed: base model missing {len(missing)} target modules, e.g. {missing[:3]}")
    for mod_name in target_names:
        pair = by_mod[mod_name]
        _validate_weight_vs_lora_shape(mod_name, tuple(named_mods[mod_name].weight.shape), tuple(pair["B"].shape), tuple(pair["A"].shape))

    pre_fp = compute_model_target_fingerprint(model, target_names)
    known = _load_known_fps(manifest_path)
    if pre_fp in known:
        raise RuntimeError(f"Refusing double-merge on model: canonical pre_fp={pre_fp[:16]}... is already merged.")

    for mod_name in target_names:
        mod = named_mods[mod_name]
        pair = by_mod[mod_name]
        A = pair["A"].to(device=mod.weight.device, dtype=torch.float32)
        B = pair["B"].to(device=mod.weight.device, dtype=torch.float32)
        delta = (B @ A) * scale
        w = mod.weight.data
        if w.shape == delta.shape:
            new_w = (w.float() + delta).to(w.dtype)
        elif w.ndim == 2 and w.shape[1] == delta.shape[1] and w.shape[0] % delta.shape[0] == 0:
            new_w = (w.float() + delta.repeat(w.shape[0] // delta.shape[0], 1)).to(w.dtype)
        elif w.ndim == 3 and w.shape[1:] == delta.shape:
            new_w = (w.float() + delta.unsqueeze(0)).to(w.dtype)
        w.copy_(new_w)

    post_fp = compute_model_target_fingerprint(model, target_names)
    assert post_fp != pre_fp
    offload_refreshed = refresh_offload_backup_if_present(model, target_names) if refresh_offload else False
    KNOWN_MERGED_FPS.add(post_fp)
    meta = {
        "merged_layers": len(target_names),
        "pre_fp": pre_fp,
        "post_fp": post_fp,
        "lora_sha256": got_sha,
        "offload_backup_refreshed": offload_refreshed,
        "target_names": target_names,
    }
    setattr(model, MERGE_SENTINEL_ATTR, meta)
    _save_manifest(manifest_path, meta, target_names)
    return meta


def merge_lora_into_state_dict(
    state_dict: dict[str, Any],
    ckpt_path: str | Path,
    verify: bool = True,
    manifest_path: str | Path | None = None,
    ckpt_override: Mapping | None = None,
) -> dict[str, Any]:
    """All-or-nothing 224-layer preflight + in-place state_dict merge + canonical cross-entry/cross-process guard."""
    import torch

    got_sha = verify_sha256(ckpt_path) if (verify and ckpt_override is None) else "override_or_unverified"
    ckpt = ckpt_override if ckpt_override is not None else torch.load(ckpt_path, map_location="cpu", weights_only=False)
    by_mod, scale = _parse_and_validate_lora_pairs(ckpt)
    target_names = sorted(by_mod.keys())
    target_keys = [f"{m}.weight" for m in target_names]

    missing = [k for k in target_keys if k not in state_dict]
    if missing:
        raise KeyError(f"Preflight failed: state_dict missing {len(missing)} keys, e.g. {missing[:3]}")
    for mod_name in target_names:
        pair = by_mod[mod_name]
        _validate_weight_vs_lora_shape(f"{mod_name}.weight", tuple(state_dict[f"{mod_name}.weight"].shape), tuple(pair["B"].shape), tuple(pair["A"].shape))

    pre_fp = compute_state_dict_target_fingerprint(state_dict, target_names)
    known = _load_known_fps(manifest_path)
    if pre_fp in known:
        raise RuntimeError(f"Refusing double-merge on state_dict: canonical pre_fp={pre_fp[:16]}... is already merged.")

    for mod_name in target_names:
        key = f"{mod_name}.weight"
        w = state_dict[key]
        pair = by_mod[mod_name]
        A = pair["A"].to(device=w.device, dtype=torch.float32)
        B = pair["B"].to(device=w.device, dtype=torch.float32)
        delta = (B @ A) * scale
        if w.shape == delta.shape:
            new_w = (w.float() + delta).to(w.dtype)
        elif w.ndim == 2 and w.shape[1] == delta.shape[1] and w.shape[0] % delta.shape[0] == 0:
            new_w = (w.float() + delta.repeat(w.shape[0] // delta.shape[0], 1)).to(w.dtype)
        elif w.ndim == 3 and w.shape[1:] == delta.shape:
            new_w = (w.float() + delta.unsqueeze(0)).to(w.dtype)
        w.copy_(new_w)

    post_fp = compute_state_dict_target_fingerprint(state_dict, target_names)
    assert post_fp != pre_fp
    KNOWN_MERGED_FPS.add(post_fp)
    meta = {"merged_layers": len(target_names), "pre_fp": pre_fp, "post_fp": post_fp, "lora_sha256": got_sha}
    _save_manifest(manifest_path, meta, target_names)
    return meta
