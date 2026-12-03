import json
import tempfile
import unittest
from pathlib import Path

from diagnostics.verify_splits_leakage import validate_holdout_integrity
from src.data_audit_and_split import build_connected_component_folds


class SplitIntegrityTest(unittest.TestCase):
    def test_namespaced_graph_and_reproducible_folds(self):
        # Literal "same" appears in both ID domains; they are distinct nodes.
        truth = {"same": ["target-a"], "source-b": ["same"], "source-c": ["target-a"], "singleton": []}
        first = build_connected_component_folds(truth, n_splits=2, seed=42)
        second = build_connected_component_folds(truth, n_splits=2, seed=42)
        self.assertEqual(first, second)
        self.assertEqual(first["same"], first["source-c"])
        self.assertNotEqual(first["same"], first["source-b"])

    def test_validator_rejects_omissions_extras_duplicates_and_leakage(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            gt = root / "truth.tsv"
            split = root / "split.json"
            gt.write_text("source\ttargets\na\tx\nb\tx\nc\t\n")
            split.write_text(json.dumps({"a": 0, "b": 0, "c": 1}))
            result = validate_holdout_integrity(split, gt, n_folds=2)
            self.assertEqual(result["sources"], 3)
            self.assertEqual(result["cross_fold_target_links"], 0)
            for assignments in ({"a": 0, "b": 0}, {"a": 0, "b": 0, "c": 1, "ghost": 1}, {"a": 0, "b": 1, "c": 1}, {"a": 0, "b": "0", "c": 1}):
                split.write_text(json.dumps(assignments))
                with self.assertRaises(ValueError):
                    validate_holdout_integrity(split, gt, n_folds=2)
            split.write_text(json.dumps({"a": 0, "b": 0, "c": 1}))
            gt.write_text(gt.read_text() + "a\ty\n")
            with self.assertRaises(ValueError):
                validate_holdout_integrity(split, gt, n_folds=2)


if __name__ == "__main__":
    unittest.main()
