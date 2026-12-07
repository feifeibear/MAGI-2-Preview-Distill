"""Pure-Python CPU unit tests (14 tests) for magi2_distill.blind_eval_kit."""
from __future__ import annotations

import unittest

from magi2_distill.blind_eval_kit import (
    CANONICAL_6_PROMPTS,
    PUBLIC_PLAYBACK_ORDER_SEED,
    build_blind_schedule,
    score_blind_results,
)

TEST_KEY_1 = b"test_only_key_alpha_0001_32bytes"
TEST_KEY_2 = b"test_only_key_bravo_0002_32bytes"
RATERS = ["rater_a", "rater_b", "rater_c"]


class TestBlindEvalKitCPU(unittest.TestCase):
    def setUp(self) -> None:
        self.pub, self.key = build_blind_schedule(
            playback_order_seed=PUBLIC_PLAYBACK_ORDER_SEED, secret_lr_key=TEST_KEY_1
        )

    def _all_ok(self) -> dict[tuple[str, str, int], str]:
        return {
            (sys_name, pid, seed): "OK"
            for _, pid in CANONICAL_6_PROMPTS
            for sys_name in ("S1", "S2", "S3")
            for seed in (1001, 1002)
        }

    def _votes(self, triplet: tuple[str, str, str] = ("SAME", "SAME", "SAME")) -> dict[str, dict[str, str]]:
        return {r["pair_id"]: {RATERS[0]: triplet[0], RATERS[1]: triplet[1], RATERS[2]: triplet[2]} for r in self.key}

    def test_01_exact_24_pairs_and_no_system_leak(self) -> None:
        self.assertEqual(len(self.pub), 24)
        self.assertEqual(len(self.key), 24)
        self.assertEqual(sum(1 for r in self.key if r["group"] == "Pair-1"), 12)
        self.assertEqual(sum(1 for r in self.key if r["group"] == "Pair-2"), 6)
        self.assertEqual(sum(1 for r in self.key if r["group"] == "Pair-3"), 6)
        self.assertTrue(all("left_system" not in r and "candidate" not in r for r in self.pub))

    def test_02_reject_int_seed_short_key_and_ascii_public_seed(self) -> None:
        with self.assertRaises(TypeError):
            build_blind_schedule(secret_lr_key=-20261207)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            build_blind_schedule(secret_lr_key=20261207)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_blind_schedule(secret_lr_key=b"short_key")
        with self.assertRaises(ValueError):
            build_blind_schedule(secret_lr_key=b"prefix_20261207_suffix")

    def test_03_playback_order_decoupled_from_hmac_lr(self) -> None:
        pub2, key2 = build_blind_schedule(playback_order_seed=PUBLIC_PLAYBACK_ORDER_SEED, secret_lr_key=TEST_KEY_2)
        self.assertEqual([r["prompt_id"] for r in self.pub], [r["prompt_id"] for r in pub2])
        self.assertNotEqual([r["left_system"] for r in self.key], [r["left_system"] for r in key2])

    def test_04_reject_duplicate_rater_list_and_missing_seat(self) -> None:
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=["a", "a", "b"], arm_health=self._all_ok(), rater_votes=self._votes())
        bad_list = dict(self._votes())
        bad_list["PAIR_01"] = ["LEFT", "SAME", "RIGHT"]  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=bad_list)
        miss_seat = self._votes()
        del miss_seat["PAIR_01"]["rater_c"]
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=miss_seat)

    def test_05_reject_missing_bool_and_unknown_arm_health(self) -> None:
        h_miss = self._all_ok()
        del h_miss[("S1", "v2_test_01", 1001)]
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h_miss, rater_votes=self._votes())
        h_bool = self._all_ok()
        h_bool[("S1", "v2_test_01", 1001)] = True  # type: ignore[assignment]
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h_bool, rater_votes=self._votes())
        h_unk = self._all_ok()
        h_unk[("S1", "v2_test_01", 1001)] = "UNKNOWN"
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h_unk, rater_votes=self._votes())

    def test_06_explicit_failed_ref_vs_cand(self) -> None:
        h = self._all_ok()
        h[("S2", "v2_test_01", 1001)] = "FAILED"
        v = self._votes()
        for r in self.key:
            if (r["candidate"] == "S2" or r["reference"] == "S2") and r["prompt_id"] == "v2_test_01" and r["seed"] == 1001:
                del v[r["pair_id"]]
        res = score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h, rater_votes=v)
        self.assertEqual(res["group_summary"]["Pair-1"]["non_evaluable_ref_only_fail"], 1)
        self.assertEqual(res["group_summary"]["Pair-1"]["bad"], 0)
        self.assertEqual(res["group_summary"]["Pair-1"]["g_plus_s_count"], 11)
        self.assertEqual(res["group_summary"]["Pair-3"]["cand_only_fail_bad"], 1)

    def test_07_both_arms_fail_separated_from_cand_only_fail(self) -> None:
        h = self._all_ok()
        h[("S1", "v2_test_01", 1001)] = "FAILED"
        h[("S2", "v2_test_01", 1001)] = "FAILED"
        res = score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h, rater_votes=self._votes())
        p1 = res["group_summary"]["Pair-1"]
        self.assertEqual(p1["non_evaluable_both_arms_fail"], 1)
        self.assertEqual(p1["cand_only_fail_bad"], 0)
        self.assertEqual(p1["bad"], 0)

    def test_08_invalid_vote_on_failed_pair_not_swallowed(self) -> None:
        h = self._all_ok()
        h[("S2", "v2_test_01", 1001)] = "FAILED"
        v = self._votes()
        pid = next(r["pair_id"] for r in self.key if r["group"] == "Pair-1" and r["prompt_id"] == "v2_test_01" and r["seed"] == 1001)
        v[pid]["rater_a"] = "INVALID"
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h, rater_votes=v)

    def test_09_valid_votes_on_failed_pair_preserved(self) -> None:
        h = self._all_ok()
        h[("S2", "v2_test_01", 1001)] = "FAILED"
        pid = next(r["pair_id"] for r in self.key if r["group"] == "Pair-1" and r["prompt_id"] == "v2_test_01" and r["seed"] == 1001)
        res = score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=h, rater_votes=self._votes())
        rec = next(p for p in res["per_pair"] if p["pair_id"] == pid)
        self.assertEqual(rec["outcome"], "NON_EVALUABLE_REF_ONLY_FAIL")
        self.assertEqual(rec["submitted_votes_status"], "PRESERVED_ON_NON_EVALUABLE")
        self.assertEqual(rec["raw_votes_by_rater"], {"rater_a": "SAME", "rater_b": "SAME", "rater_c": "SAME"})

    def test_10_1g1s1b_convention_tracked_separately(self) -> None:
        res = score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=self._votes(("LEFT", "SAME", "RIGHT")))
        self.assertEqual(res["group_summary"]["Pair-1"]["same_convention_1g1s1b"], 12)
        self.assertEqual(res["group_summary"]["Pair-1"]["same_majority"], 0)

    def test_11_duplicate_pair_id_rejected(self) -> None:
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=list(self.key) + [dict(self.key[0])], expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=self._votes())

    def test_12_unknown_pair_id_in_votes_rejected(self) -> None:
        v = self._votes()
        v["PAIR_99"] = {"rater_a": "SAME", "rater_b": "SAME", "rater_c": "SAME"}
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=v)

    def test_13_missing_votes_on_healthy_pair_rejected(self) -> None:
        v = self._votes()
        del v["PAIR_01"]
        with self.assertRaises(ValueError):
            score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=v)

    def test_14_screening_status_and_scope_note(self) -> None:
        res = score_blind_results(secret_key=self.key, expected_raters=RATERS, arm_health=self._all_ok(), rater_votes=self._votes())
        self.assertEqual(res["status"], "SCREENING_SUMMARY_ONLY_NOT_FINAL_QUALITY_GATE")
        self.assertIn("does not independently prove 3 real human raters", res["rater_scope_note"])


if __name__ == "__main__":
    unittest.main()
