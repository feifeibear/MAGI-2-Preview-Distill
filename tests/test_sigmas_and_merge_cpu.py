"""Self-contained pure-Python CPU tests for MAGI-2-Preview-Distill (no GPU or torch required)."""
from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

from magi2_distill.sigmas import KNOTS_8_SIGMAS, get_8nfe_sigmas, shifted_sigmas

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestDistillContracts(unittest.TestCase):
    def test_exact_knots_8_sigmas_matches_config(self) -> None:
        cfg = json.loads((REPO_ROOT / "configs" / "stress_12_prompts.json").read_text(encoding="utf-8"))
        sigmas_cfg = cfg["sampler"]["sigmas"]
        self.assertEqual(len(sigmas_cfg), 9)
        self.assertEqual(sigmas_cfg, list(KNOTS_8_SIGMAS))
        self.assertEqual(get_8nfe_sigmas(7.0), list(KNOTS_8_SIGMAS))

    def test_get_8nfe_sigmas_defensive_copy_and_shift_guard(self) -> None:
        s = get_8nfe_sigmas(7.0)
        s[0] = -1.0
        self.assertEqual(get_8nfe_sigmas(7.0)[0], KNOTS_8_SIGMAS[0])
        with self.assertRaises(ValueError):
            get_8nfe_sigmas(5.0)

    def test_shifted_sigmas_monotonic_bounds(self) -> None:
        s = shifted_sigmas(8, 7.0)
        self.assertEqual(len(s), 9)
        self.assertAlmostEqual(s[0], 1.0, places=6)
        self.assertEqual(s[-1], 0.0)
        self.assertTrue(all(s[i] > s[i + 1] for i in range(len(s) - 1)))

    def test_stress_12_prompts_structure(self) -> None:
        cfg = json.loads((REPO_ROOT / "configs" / "stress_12_prompts.json").read_text(encoding="utf-8"))
        items = cfg["cases"]
        self.assertEqual(len(items), 12)
        buckets = {p["bucket"] for p in items}
        self.assertEqual(len(buckets), 6)

    def test_all_python_sources_parse_cleanly(self) -> None:
        py_files = sorted(REPO_ROOT.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 7)
        for fp in py_files:
            ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))

    def test_internal_package_imports_resolve(self) -> None:
        pkg_dir = REPO_ROOT / "magi2_distill"
        valid_modules = {p.stem for p in pkg_dir.glob("*.py")}
        forbidden_legacy = {"distill_modules", "magi2_distill_engine", "magi2_distill_engine_v2", "merge_v2_lora_d2"}
        for fp in sorted(pkg_dir.glob("*.py")):
            tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden_legacy, f"Legacy flat import {node.module} in {fp.name}")
                    if top == "magi2_distill" and "." in node.module:
                        sub = node.module.split(".")[1]
                        self.assertIn(sub, valid_modules, f"Missing internal module {node.module} in {fp.name}")
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden_legacy, f"Legacy flat import {alias.name} in {fp.name}")



    def test_doc_merge_snippets_match_real_api_signatures(self) -> None:
        import re
        merge_tree = ast.parse((REPO_ROOT / "magi2_distill" / "merge_lora.py").read_text(encoding="utf-8"))
        fn_params = {}
        for node in merge_tree.body:
            if isinstance(node, ast.FunctionDef):
                fn_params[node.name] = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
        for doc_rel in ("README.md", "model_card/README.md"):
            text = (REPO_ROOT / doc_rel).read_text(encoding="utf-8")
            self.assertNotIn("verify_merged_weights_guard", text)
            blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
            self.assertGreaterEqual(len(blocks), 1, f"No python block in {doc_rel}")
            for blk in blocks:
                # Uncomment Option B lines to check their AST calls too
                uncommented = "\n".join(line[2:] if line.startswith("# ") and ("merge_lora_into_state_dict" in line or "state_dict," in line or "checkpoint_path," in line or "verify=True," in line or "manifest_path=" in line or line.strip() == "# )") else line for line in blk.splitlines())
                tree = ast.parse(uncommented, filename=doc_rel)
                for n in ast.walk(tree):
                    if isinstance(n, ast.ImportFrom) and n.module == "magi2_distill.merge_lora":
                        for alias in n.names:
                            self.assertIn(alias.name, fn_params, f"{alias.name} missing in merge_lora.py ({doc_rel})")
                    elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in fn_params:
                        valid = fn_params[n.func.id]
                        for kw in n.keywords:
                            self.assertIn(kw.arg, valid, f"Bad kwarg {kw.arg} for {n.func.id} in {doc_rel}")


if __name__ == "__main__":
    unittest.main()
