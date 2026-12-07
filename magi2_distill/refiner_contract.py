"""Pure-Python CPU contract specification and validator for MAGI-2 Refiner LoRA distillation.

EXPLICIT SCOPE (CPU CONTRACT SPECIFICATION ONLY):
  - Pure-Python canonical target specification, merge-admission identity comparator, and
    callback-level sampling branch contract.
  - Does NOT execute GPU training, real PyTorch attach/merge, model.forward hooks, or CP backward.
  - Grounded in pinned upstream SandAI-org/MAGI-2-preview@f68a0f9b and HuggingFace
    sand-ai/MAGI-2-preview@2dea51b64db47ee5b4402d36fd90829a0c58913b:
      * Exact 120/120 checkpoint weight_map keys:
          block.layers.{i}.attention.{linear_qkv,linear_proj}.weight
          block.layers.{i}.mlp.{up_gate_proj,down_proj}.weight
      * Multi-modality layers [0, 1, 28, 29] (16 NativeMoELinear modules):
          logical_3d_shape = [3, out, in], physical_flattened_shape = [3*out, in]
      * Layout distinction at rank=32:
          - Chosen shared-2D residual (same B@A added to each modality slice): 57,008,640 params
          - Alternative native 3D per-modality: 72,210,944 params (NOT interchangeable with 57M)
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass

UPSTREAM_COMMIT = "f68a0f9b"
HF_WEIGHT_REV = "2dea51b64db47ee5b4402d36fd90829a0c58913b"
NUM_LAYERS = 30
HIDDEN_SIZE = 4096
HEAD_DIM = 128
NUM_HEADS_Q = 32
NUM_HEADS_KV = 8
QKV_OUT = NUM_HEADS_Q * HEAD_DIM + NUM_HEADS_KV * HEAD_DIM * 2  # 6144
INTERMEDIATE_SIZE = int(HIDDEN_SIZE * 4 * 2 / 3) // 4 * 4  # 10920
UP_GATE_OUT = INTERMEDIATE_SIZE * 2  # 21840
MM_LAYERS = frozenset({0, 1, 28, 29})
DEFAULT_RANK = 32
EXPECTED_TARGET_COUNT = 120
EXPECTED_SHARED_2D_PARAMS_R32 = 57_008_640
EXPECTED_PER_MODALITY_3D_PARAMS_R32 = 72_210_944
HEX64_RE = re.compile(r"^[0-9a-f]{64}$")

REQUIRED_IDENTITY_KEYS = frozenset(
    {"base_fingerprint", "adapter_sha256", "pre_merge_fingerprint", "post_merge_fingerprint"}
)

FINGERPRINT_DOMAINS = {
    "base_fingerprint": "Canonical SHA256 over the 120 frozen Refiner base weight tensors (sorted by weight_key, shape/dtype/bytes).",
    "adapter_sha256": "Raw file SHA256 of the Refiner LoRA adapter checkpoint (.pt).",
    "pre_merge_fingerprint": "Observed runtime 120-target model state SHA256 immediately before merge (MUST equal expected base_fingerprint when unmerged).",
    "post_merge_fingerprint": "Observed runtime 120-target model state SHA256 after merge (explicit key required: None when unmerged; 64-hex when merged).",
}

PROJECTION_SPECS = (
    ("attention.linear_qkv", HIDDEN_SIZE, QKV_OUT),
    ("attention.linear_proj", HIDDEN_SIZE, HIDDEN_SIZE),
    ("mlp.up_gate_proj", HIDDEN_SIZE, UP_GATE_OUT),
    ("mlp.down_proj", INTERMEDIATE_SIZE, HIDDEN_SIZE),
)


def _is_strict_int(v: object) -> bool:
    return type(v) is int


def _is_hex64(v: object) -> bool:
    return type(v) is str and bool(HEX64_RE.fullmatch(v))


def _validate_strict_2d_shape(shp: object, label: str) -> list[int]:
    if type(shp) is not list or len(shp) != 2:
        raise TypeError(f"{label} must be a 2-element list of strict positive ints, got {shp!r}")
    for d in shp:
        if type(d) is not int or d <= 0:
            raise TypeError(f"{label} element must be strict positive int, got {d!r} ({type(d).__name__})")
    return shp


def _require_identity_keys(d: dict, label: str) -> None:
    missing = REQUIRED_IDENTITY_KEYS - set(d.keys())
    if missing:
        raise ValueError(f"{label} missing required explicit keys: {sorted(missing)}")


def build_canonical_refiner_120_targets(rank: int = DEFAULT_RANK) -> dict:
    if not _is_strict_int(rank) or rank <= 0:
        raise ValueError(f"Invalid LoRA rank (strict positive int required): {rank!r}")
    targets = []
    total_shared_2d = 0
    total_per_modality_3d = 0
    for layer_idx in range(NUM_LAYERS):
        is_mm = layer_idx in MM_LAYERS
        num_modality = 3 if is_mm else 1
        module_class = "NativeMoELinear" if is_mm else "BaseLinear"
        for suffix, in_f, out_f in PROJECTION_SPECS:
            name = f"block.layers.{layer_idx}.{suffix}"
            weight_key = f"{name}.weight"
            shared_params = rank * (in_f + out_f)
            per_mod_params = num_modality * shared_params
            total_shared_2d += shared_params
            total_per_modality_3d += per_mod_params
            targets.append(
                {
                    "name": name,
                    "weight_key": weight_key,
                    "layer_idx": layer_idx,
                    "module_class": module_class,
                    "num_modality": num_modality,
                    "in_features": in_f,
                    "out_features": out_f,
                    "logical_3d_shape": [num_modality, out_f, in_f] if is_mm else [out_f, in_f],
                    "physical_flattened_shape": [num_modality * out_f, in_f],
                    "expected_base_dtype": "bfloat16",
                    "expected_adapter_dtype": "float32",
                    "lora_layout": "shared_2d_residual",
                    "lora_A_shape": [rank, in_f],
                    "lora_B_shape": [out_f, rank],
                    "merge_slice_rule": (
                        "for m in range(3): W[m*out:(m+1)*out, :] += (alpha/r) * (B @ A)"
                        if is_mm
                        else "W += (alpha/r) * (B @ A)"
                    ),
                    "lora_params_shared_2d": shared_params,
                    "lora_params_per_modality_3d_alt": per_mod_params,
                }
            )
    canonical_bytes = json.dumps(targets, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "schema_version": "magi2_refiner_canonical_120_v2_2",
        "upstream_commit": UPSTREAM_COMMIT,
        "hf_weight_rev": HF_WEIGHT_REV,
        "stage": "refiner",
        "status": "CPU_CONTRACT_SPEC_ONLY",
        "dtype_scope_note": "expected_base_dtype/expected_adapter_dtype are contract expectations only, not full on-disk checkpoint dtype verification.",
        "fingerprint_domains": FINGERPRINT_DOMAINS,
        "lora_layout": "shared_2d_residual",
        "rank": rank,
        "target_count": len(targets),
        "mm_layer_indices": sorted(MM_LAYERS),
        "total_lora_params_shared_2d": total_shared_2d,
        "total_lora_params_per_modality_3d_alt": total_per_modality_3d,
        "excluded_modules": [
            "block.layers.*.attention.linear_g.weight (enable_attn_gating=True, kept frozen)",
            "input/output modality adapters and RMSNorms (kept frozen)",
        ],
        "canonical_targets_sha256": hashlib.sha256(canonical_bytes).hexdigest(),
        "targets": targets,
    }


def validate_refiner_stage_merge_contract(
    *,
    stage: object,
    canonical_spec: dict,
    ckpt_target_shapes: dict[str, dict[str, list[int]]],
    verify_mode: str = "merge_admission",
    sidecar_manifest: dict | None = None,
    expected_identity: dict | None = None,
    observed_identity: dict | None = None,
) -> dict:
    """Validate Refiner canonical-120 schema, shapes, and merge-admission identity."""
    if type(stage) is not str or stage != "refiner":
        raise ValueError(f"Expected strict str stage='refiner', got {stage!r}")
    if type(verify_mode) is not str:
        raise TypeError(f"verify_mode must be strict str, got {type(verify_mode).__name__}")
    if verify_mode not in ("merge_admission", "schema_only"):
        raise ValueError(f"Unsupported verify_mode: {verify_mode!r}")
    if not isinstance(canonical_spec, dict):
        raise ValueError("canonical_spec must be a dict")

    auth = build_canonical_refiner_120_targets(rank=DEFAULT_RANK)
    for k in (
        "schema_version",
        "upstream_commit",
        "hf_weight_rev",
        "stage",
        "lora_layout",
        "rank",
        "target_count",
        "total_lora_params_shared_2d",
        "total_lora_params_per_modality_3d_alt",
        "canonical_targets_sha256",
    ):
        if canonical_spec.get(k) != auth[k] or type(canonical_spec.get(k)) is not type(auth[k]):
            raise ValueError(f"Canonical spec field mismatch on {k!r}")

    if canonical_spec.get("targets") != auth["targets"]:
        raise ValueError("Canonical spec targets list does not match authoritative recomputed 120 targets")

    recomputed_sha = hashlib.sha256(
        json.dumps(canonical_spec["targets"], sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if recomputed_sha != auth["canonical_targets_sha256"]:
        raise ValueError("Recomputed canonical targets SHA256 mismatch")

    if not isinstance(ckpt_target_shapes, dict):
        raise ValueError("ckpt_target_shapes must be a dict")
    auth_by_key = {t["weight_key"]: t for t in auth["targets"]}
    if set(ckpt_target_shapes.keys()) != set(auth_by_key.keys()):
        raise ValueError(f"Checkpoint weight_key set mismatch: got {len(ckpt_target_shapes)}, expected {EXPECTED_TARGET_COUNT}")
    for wk, auth_t in auth_by_key.items():
        entry = ckpt_target_shapes[wk]
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid shape entry for {wk}")
        phys = _validate_strict_2d_shape(entry.get("physical_flattened_shape"), f"{wk}.physical_flattened_shape")
        la = _validate_strict_2d_shape(entry.get("lora_A_shape"), f"{wk}.lora_A_shape")
        lb = _validate_strict_2d_shape(entry.get("lora_B_shape"), f"{wk}.lora_B_shape")
        if phys != auth_t["physical_flattened_shape"]:
            raise ValueError(f"Shape mismatch on {wk}: got {phys}, expected {auth_t['physical_flattened_shape']}")
        if la != auth_t["lora_A_shape"] or lb != auth_t["lora_B_shape"]:
            raise ValueError(f"LoRA A/B shape mismatch on {wk}")

    if verify_mode == "schema_only":
        if sidecar_manifest is not None or expected_identity is not None or observed_identity is not None:
            raise ValueError("schema_only mode forbids supplying sidecar_manifest/expected_identity/observed_identity")
        return {
            "ok": True,
            "verify_mode": "schema_only",
            "identity_verified": False,
            "merge_admitted": False,
            "stage": "refiner",
            "verified_targets": EXPECTED_TARGET_COUNT,
            "recomputed_canonical_sha256": recomputed_sha,
        }

    if not isinstance(expected_identity, dict) or not isinstance(observed_identity, dict):
        raise ValueError("merge_admission mode requires both expected_identity and observed_identity dicts")
    _require_identity_keys(expected_identity, "expected_identity")
    _require_identity_keys(observed_identity, "observed_identity")

    merged = False
    if sidecar_manifest is not None:
        if not isinstance(sidecar_manifest, dict):
            raise ValueError("sidecar_manifest must be a dict")
        if sidecar_manifest.get("stage") != "refiner":
            raise ValueError(f"Sidecar manifest stage mismatch: {sidecar_manifest.get('stage')!r}")
        if "merged" not in sidecar_manifest or type(sidecar_manifest["merged"]) is not bool:
            raise ValueError("Sidecar manifest requires explicit strict bool 'merged'")
        _require_identity_keys(sidecar_manifest, "sidecar_manifest")
        merged = sidecar_manifest["merged"]

    for fp_key in ("base_fingerprint", "adapter_sha256", "pre_merge_fingerprint"):
        e_val = expected_identity[fp_key]
        o_val = observed_identity[fp_key]
        if not (_is_hex64(e_val) and _is_hex64(o_val)):
            raise ValueError(f"Invalid 64-hex {fp_key!r} in expected/observed identity")
        if o_val != e_val:
            raise ValueError(f"Identity mismatch on {fp_key!r}")
        if sidecar_manifest is not None:
            m_val = sidecar_manifest[fp_key]
            if not _is_hex64(m_val) or m_val != e_val:
                raise ValueError(f"Sidecar manifest mismatch on {fp_key!r}")

    e_post = expected_identity["post_merge_fingerprint"]
    o_post = observed_identity["post_merge_fingerprint"]
    if merged is True:
        m_post = sidecar_manifest["post_merge_fingerprint"]  # type: ignore[index]
        if not (_is_hex64(m_post) and _is_hex64(e_post) and _is_hex64(o_post)):
            raise ValueError("Merged state requires valid 64-hex post_merge_fingerprint")
        if m_post != e_post or o_post != e_post:
            raise ValueError("post_merge_fingerprint mismatch on merged state")
        raise RuntimeError("Double-merge blocked: sidecar manifest indicates refiner weights already merged")
    else:
        if expected_identity["pre_merge_fingerprint"] != expected_identity["base_fingerprint"]:
            raise ValueError("Unmerged invariant violated: pre_merge_fingerprint must equal expected base_fingerprint")
        if e_post is not None or o_post is not None:
            raise ValueError("Unmerged state requires explicit post_merge_fingerprint=None in expected/observed")
        if sidecar_manifest is not None and sidecar_manifest["post_merge_fingerprint"] is not None:
            raise ValueError("Unmerged sidecar manifest requires explicit post_merge_fingerprint=None")

    return {
        "ok": True,
        "verify_mode": "merge_admission",
        "identity_verified": True,
        "merge_admitted": True,
        "has_sidecar": sidecar_manifest is not None,
        "stage": "refiner",
        "verified_targets": EXPECTED_TARGET_COUNT,
        "recomputed_canonical_sha256": recomputed_sha,
    }


@dataclass(frozen=True)
class RefinerForwardAudit:
    branch_mode: str
    steps: int
    total_forward_calls: int
    cond_calls: int
    null_calls: int


def run_refiner_sampling_contract(*, steps: object, branch_mode: object, video_cfg: object, forward_fn) -> RefinerForwardAudit:
    """Callback-level sampling contract distinguishing native_cfg, cfg=0 null-only, and conditional_only."""
    if not _is_strict_int(steps) or steps <= 0:
        raise ValueError(f"steps must be strict positive int, got {steps!r}")
    if type(branch_mode) is not str:
        raise ValueError(f"branch_mode must be str, got {branch_mode!r}")
    if isinstance(video_cfg, bool) or not isinstance(video_cfg, (int, float)) or not math.isfinite(video_cfg):
        raise ValueError(f"video_cfg must be finite numeric (non-bool), got {video_cfg!r}")
    cond_calls = 0
    null_calls = 0
    if branch_mode == "native_cfg":
        if video_cfg == 0.0:
            raise ValueError("Native video_cfg==0.0 is null-only; refuse to treat cfg=0 as conditional single-branch!")
        for s in range(steps):
            forward_fn(step=s, branch="cond")
            cond_calls += 1
            forward_fn(step=s, branch="null")
            null_calls += 1
    elif branch_mode == "conditional_only":
        for s in range(steps):
            forward_fn(step=s, branch="cond")
            cond_calls += 1
    else:
        raise ValueError(f"Unsupported branch_mode: {branch_mode!r}")
    return RefinerForwardAudit(branch_mode, steps, cond_calls + null_calls, cond_calls, null_calls)


def assert_refiner_forward_calls(audit: RefinerForwardAudit, expected_nfe: object) -> None:
    if not isinstance(audit, RefinerForwardAudit):
        raise TypeError("audit must be RefinerForwardAudit")
    if not _is_strict_int(expected_nfe) or expected_nfe <= 0:
        raise TypeError(f"expected_nfe must be strict positive int, got {expected_nfe!r}")
    for fname in ("steps", "total_forward_calls", "cond_calls", "null_calls"):
        val = getattr(audit, fname)
        if not _is_strict_int(val) or val < 0:
            raise TypeError(f"audit.{fname} must be strict non-negative int, got {val!r}")
    if audit.steps <= 0 or audit.total_forward_calls != audit.cond_calls + audit.null_calls or audit.total_forward_calls != expected_nfe:
        raise ValueError("Forward call count invariant violated")
    if audit.branch_mode == "conditional_only":
        if audit.null_calls != 0 or audit.cond_calls != expected_nfe or audit.steps != expected_nfe:
            raise ValueError("conditional_only invariant violated")
    elif audit.branch_mode == "native_cfg":
        if audit.steps * 2 != expected_nfe or audit.cond_calls != audit.steps or audit.null_calls != audit.steps:
            raise ValueError("native_cfg invariant violated")
    else:
        raise ValueError(f"Unknown branch_mode in audit: {audit.branch_mode!r}")
