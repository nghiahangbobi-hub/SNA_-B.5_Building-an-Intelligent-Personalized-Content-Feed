"""CPU-only tests of the publication guard; no data/model dependencies."""
import tempfile
import unittest
from pathlib import Path

from tools.check_repository import inspect_path


class RepositoryCheckTests(unittest.TestCase):
    def test_safe_summary_and_source(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("results/summary.csv", "src/model.py", "data/README.md"):
                f = root / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("example", encoding="utf-8")
                self.assertEqual(inspect_path(name, root), ([], []))

    def test_blocks_generated_artifacts_and_credentials(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name in ("notebooks/run.zip", "results/e0_eda/mind_small_outputs_r4fixed.zip", "results/run_tracking/dual_account_pytest_20261205.log", "results/run_tracking/dual_account_plan_20261205.json", "results/run_tracking/dual_account_startup_20261205.json", "results/run_tracking/remaining_main_plan.json", "weights/model.pt", "kaggle.json", "data/raw/train/news.tsv", "outputs/test.csv"):
                f = root / name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(b"example")
                errors, _ = inspect_path(name, root)
                self.assertTrue(errors, name)

    def test_blocks_machine_specific_path_and_tampered_legacy_bundle(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            # Assemble a synthetic path, not the user's actual private path.
            f = root / "script.py"
            f.write_text("C:" + "\\" + "Users" + "\\" + "someone" + "\\" + "input", encoding="utf-8")
            self.assertTrue(inspect_path("script.py", root)[0])
            rel = "notebooks/e0_eda/mind_small_e0_graphs.zip"
            f = root / rel
            f.parent.mkdir(parents=True)
            f.write_bytes(b"not the preserved source archive")
            self.assertTrue(inspect_path(rel, root)[0])


if __name__ == "__main__":
    unittest.main()
