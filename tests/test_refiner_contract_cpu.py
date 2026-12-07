"""Pure-Python CPU unit tests (21 tests) for magi2_distill.refiner_contract."""
from __future__ import annotations

import copy
import math
import unittest

from magi2_distill.refiner_contract import (
    EXPECTED_PER_MODALITY_3D_PARAMS_R32,
    EXPECTED_SHARED_2D_PARAMS_R32,
    EXPECTED_TARGET_COUNT,
    RefinerForwardAudit,
    assert_refiner_forward_calls,
    build_canonical_refiner_120_targets,
    run_refiner_sampling_contract,
    validate_refiner_stage_merge_contract,
)

HEX_BASE = "1" * 64
HEX_ADAPTER = "2" * 64
HEX_POST = "4" * 64
HEX_WRONG = "f" * 64


class TestRefinerContractCPU(unittest.TestCase):
    def setUp(self) -> None:
        self.spec = build_canonical_refiner_120_targets(rank=32)
        self.shapes = {
            t["weight_key"]: {
                "physical_flattened_shape": list(t["physical_flattened_shape"]),
                "lora_A_shape": list(t["lora_A_shape"]),
                "lora_B_shape": list(t["lora_B_shape"]),
            }
            for t in self.spec["targets"]
        }

    def _id(self, *, merged: bool = False, pre: str = HEX_BASE) -> dict:
        return {
            "base_fingerprint": HEX_BASE,
            "adapter_sha256": HEX_ADAPTER,
            "pre_merge_fingerprint": pre,
            "post_merge_fingerprint": HEX_POST if merged else None,
        }

    def _manifest(self, *, merged: bool = False, pre: str = HEX_BASE) -> dict:
        m = self._id(merged=merged, pre=pre)
        m["stage"] = "refiner"
        m["merged"] = merged
        return m

    def test_01_sidecar_none_with_matching_identities_admitted(self) -> None:
        r = validate_refiner_stage_merge_contract(
            stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
            verify_mode="merge_admission", sidecar_manifest=None,
            expected_identity=self._id(), observed_identity=self._id(),
        )
        self.assertTrue(r["ok"] and r["identity_verified"] and r["merge_admitted"])
        self.assertFalse(r["has_sidecar"])

    def test_02_sidecar_none_conflicting_adapter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                verify_mode="merge_admission", sidecar_manifest=None,
                expected_identity=self._id(), observed_identity=dict(self._id(), adapter_sha256=HEX_WRONG),
            )

    def test_03_merge_admission_missing_identities_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                verify_mode="merge_admission", sidecar_manifest=None,
            )

    def test_04_schema_only_explicitly_not_merge_admitted(self) -> None:
        r = validate_refiner_stage_merge_contract(
            stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes, verify_mode="schema_only"
        )
        self.assertTrue(r["ok"])
        self.assertFalse(r["identity_verified"])
        self.assertFalse(r["merge_admitted"])

    def test_05_schema_only_forbids_identities(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                verify_mode="schema_only", expected_identity=self._id(), observed_identity=self._id(),
            )

    def test_06_unmerged_pre_not_equal_base_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(pre=HEX_WRONG),
                expected_identity=self._id(pre=HEX_WRONG),
                observed_identity=self._id(pre=HEX_WRONG),
            )

    def test_07_missing_post_key_rejected(self) -> None:
        exp_no_post = self._id()
        exp_no_post.pop("post_merge_fingerprint")
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                expected_identity=exp_no_post, observed_identity=self._id(),
            )

    def test_08_matching_sidecar_and_identities_admitted(self) -> None:
        r = validate_refiner_stage_merge_contract(
            stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
            sidecar_manifest=self._manifest(), expected_identity=self._id(), observed_identity=self._id(),
        )
        self.assertTrue(r["ok"] and r["has_sidecar"])

    def test_09_wrong_base_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(), expected_identity=self._id(),
                observed_identity=dict(self._id(), base_fingerprint=HEX_WRONG),
            )

    def test_10_wrong_adapter_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(), expected_identity=self._id(),
                observed_identity=dict(self._id(), adapter_sha256=HEX_WRONG),
            )

    def test_11_wrong_pre_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(), expected_identity=self._id(),
                observed_identity=dict(self._id(), pre_merge_fingerprint=HEX_WRONG),
            )

    def test_12_non_none_post_when_unmerged_rejected(self) -> None:
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(), expected_identity=self._id(),
                observed_identity=dict(self._id(), post_merge_fingerprint=HEX_POST),
            )

    def test_13_double_merge_blocked(self) -> None:
        with self.assertRaises(RuntimeError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes,
                sidecar_manifest=self._manifest(merged=True),
                expected_identity=self._id(merged=True),
                observed_identity=self._id(merged=True),
            )

    def test_14_float_shapes_rejected(self) -> None:
        float_shapes = copy.deepcopy(self.shapes)
        for e in float_shapes.values():
            e["physical_flattened_shape"] = [float(x) for x in e["physical_flattened_shape"]]  # type: ignore[misc]
        with self.assertRaises(TypeError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=float_shapes, verify_mode="schema_only"
            )

    def test_15_canonical_120_and_param_counts(self) -> None:
        self.assertEqual(self.spec["target_count"], EXPECTED_TARGET_COUNT)
        self.assertEqual(self.spec["total_lora_params_shared_2d"], EXPECTED_SHARED_2D_PARAMS_R32)
        self.assertEqual(self.spec["total_lora_params_per_modality_3d_alt"], EXPECTED_PER_MODALITY_3D_PARAMS_R32)

    def test_16_native_cfg_1_dual_branch(self) -> None:
        a = run_refiner_sampling_contract(steps=5, branch_mode="native_cfg", video_cfg=1.0, forward_fn=lambda **kw: None)
        assert_refiner_forward_calls(a, expected_nfe=10)

    def test_17_native_cfg_0_null_only_rejected(self) -> None:
        with self.assertRaises(ValueError):
            run_refiner_sampling_contract(steps=5, branch_mode="native_cfg", video_cfg=0.0, forward_fn=lambda **kw: None)

    def test_18_conditional_only_exact_nfe(self) -> None:
        for nfe in (2, 3, 5):
            a = run_refiner_sampling_contract(steps=nfe, branch_mode="conditional_only", video_cfg=0.0, forward_fn=lambda **kw: None)
            assert_refiner_forward_calls(a, expected_nfe=nfe)

    def test_19_float_nfe_and_forged_steps_rejected(self) -> None:
        with self.assertRaises(TypeError):
            assert_refiner_forward_calls(RefinerForwardAudit("conditional_only", 3, 3, 3, 0), expected_nfe=3.0)
        with self.assertRaises(ValueError):
            assert_refiner_forward_calls(RefinerForwardAudit("conditional_only", 99, 3, 3, 0), expected_nfe=3)

    def test_20_hidden_dual_branch_and_bad_cfg_rejected(self) -> None:
        for bad_cfg in ("2.0", True, math.nan, math.inf):
            with self.assertRaises(ValueError):
                run_refiner_sampling_contract(steps=3, branch_mode="conditional_only", video_cfg=bad_cfg, forward_fn=lambda **kw: None)
        a6 = run_refiner_sampling_contract(steps=3, branch_mode="native_cfg", video_cfg=2.0, forward_fn=lambda **kw: None)
        with self.assertRaises(ValueError):
            assert_refiner_forward_calls(a6, expected_nfe=3)

    def test_21_non_str_always_eq_verify_mode_rejected(self) -> None:
        class AlwaysEq:
            def __eq__(self, other: object) -> bool:
                return True

        with self.assertRaises(TypeError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=self.spec, ckpt_target_shapes=self.shapes, verify_mode=AlwaysEq()  # type: ignore[arg-type]
            )


    def test_22_legacy_v2_2_canonical_compat_and_wrong_version_rejected(self) -> None:
        self.assertEqual(self.spec["schema_version"], "magi2_refiner_canonical_120_v2_2")
        self.assertIn("shape/dtype/bytes", self.spec["fingerprint_domains"]["base_fingerprint"])
        legacy_spec = copy.deepcopy(self.spec)
        r_schema = validate_refiner_stage_merge_contract(
            stage="refiner", canonical_spec=legacy_spec, ckpt_target_shapes=self.shapes, verify_mode="schema_only"
        )
        self.assertTrue(r_schema["ok"] and not r_schema["merge_admitted"])
        r_admit = validate_refiner_stage_merge_contract(
            stage="refiner", canonical_spec=legacy_spec, ckpt_target_shapes=self.shapes,
            verify_mode="merge_admission", expected_identity=self._id(), observed_identity=self._id(),
        )
        self.assertTrue(r_admit["ok"] and r_admit["merge_admitted"])
        bad_ver = copy.deepcopy(self.spec)
        bad_ver["schema_version"] = "magi2_refiner_canonical_120_v1"
        with self.assertRaises(ValueError):
            validate_refiner_stage_merge_contract(
                stage="refiner", canonical_spec=bad_ver, ckpt_target_shapes=self.shapes, verify_mode="schema_only"
            )


if __name__ == "__main__":
    unittest.main()
