import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Source import configuration as c


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.json"

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return str(self.path)

    def load(self, branches, *flags, **model):
        path = self.write({"model": {"branches": branches, **model}})
        return self.cli("--requested_config", path, *flags)

    def cli(self, *flags):
        return c.SessionConfig.from_args(c.parse_args(list(flags)))

    def test_defaults(self):
        self.assertEqual(self.cli(), c.SessionConfig.from_defaults())

    def test_unimodal_cli(self):
        b = self.cli("--model.name", "spatial", "--model.architecture", "resnet",
                     "--model.input_kind", "histograms", "--model.training.batch_size", "64").model.branch
        self.assertEqual((b.name, b.architecture, b.input_kind, b.training.batch_size),
                         ("spatial", "resnet", "histograms", 64))

    def test_json_values_survive_cli(self):
        branches = [{"training": {"patience": 12}, "scheduler": {"max_lr": 0.01}}]
        b = self.load(branches, "--model.training.epochs", "80",
                      "--model.optimizer.learning_rate", "0.002").model.branch
        self.assertEqual((b.training.epochs, b.training.patience), (80, 12))
        self.assertAlmostEqual(b.optimizer.learning_rate, 0.002)
        self.assertAlmostEqual(b.scheduler.max_lr, 0.01)

    def test_cli_changes_dependents_explicitly(self):
        b = self.cli("--model.training.patience", "12",
                     "--model.scheduler.max_lr", "0.01").model.branch
        self.assertEqual(b.training.patience, 12)
        self.assertAlmostEqual(b.scheduler.max_lr, 0.01)

    def test_cli_does_not_recompute_defaults(self):
        b = self.cli("--model.training.epochs", "80",
                     "--model.optimizer.learning_rate", "0.002").model.branch
        base = c.BranchConfig.from_defaults()
        self.assertEqual(b.training.patience, base.training.patience)
        self.assertAlmostEqual(b.scheduler.max_lr, base.scheduler.max_lr)

    def test_quantum_cli_with_explicit_qubits(self):
        b = self.cli("--model.architecture", "ange_probs",
                     "--model.quantum.n_qubits", "7",
                     "--model.quantum.n_shots", "null").model.branch
        self.assertEqual(b.quantum.n_qubits, 7)
        self.assertIsNone(b.quantum.n_shots)

    def test_quantum_cli_without_explicit_qubits(self):
        b = self.cli("--model.architecture", "ange_probs").model.branch
        self.assertEqual(b.quantum, c.QuantumConfig.from_defaults())

    def test_quantum_override_preserves_other_json_fields(self):
        b = self.load([{"architecture": "ange_probs", "quantum": {"n_qubits": 4, "q_layers": 2}}],
                      "--model.quantum.n_qubits", "7").model.branch
        self.assertEqual((b.quantum.n_qubits, b.quantum.q_layers), (7, 2))

    def test_classic_ignores_quantum_flags(self):
        branch = self.cli(
            "--model.architecture", "baseline",
            "--model.quantum.n_qubits", "7",
        ).model.branch

        self.assertFalse(branch.is_quantum)
        self.assertIsNone(branch.quantum)

    def test_same_input_distinct_names_and_repr(self):
        sc = self.load([{"name": "first"}, {"name": "second"}, {"name": "third"}],
                       fusion={"hidden_dim": 128}, joint={"training": {"batch_size": 64}})
        self.assertEqual([b.name for b in sc.model.branches], ["first", "second", "third"])
        self.assertEqual({b.input_kind for b in sc.model.branches}, {"packets"})
        self.assertEqual(sc.training.batch_size, 64)
        self.assertIn("[FUSION]", repr(sc))

    def test_duplicate_names_rejected(self):
        with self.assertRaisesRegex(ValueError, "name"):
            self.load([{"name": "duplicate"}, {"name": "duplicate"}])

    def test_multimodal_rejects_model_flags(self):
        self.assertTrue(self.load([{"name": "a"}, {"name": "b"}]).model.is_multimodal)
        for flag, value in [("--model.name", "other"), ("--model.quantum.n_qubits", "7"),
                            ("--model.training.epochs", "90")]:
            with self.subTest(flag=flag), self.assertRaises(ValueError):
                self.load([{"name": "a"}, {"name": "b"}], flag, value)

    def test_multimodal_snapshot_via_source(self):
        b = asdict(c.BranchConfig.from_defaults())
        snapshot = asdict(c.SessionConfig.from_defaults())
        snapshot["model"] = dict(branches=[b, dict(b, name="second")],
                                 fusion=asdict(c.FusionConfig.from_defaults()),
                                 joint=asdict(c.JointTrainingConfig.from_defaults()))
        path = self.write(snapshot)
        expected = c.SessionConfig.from_json(path, partial=False)
        with patch.object(c, "find_session_config", return_value=Path(path)) as find:
            self.assertEqual(self.cli("--source_session_id", "previous"), expected)
            with self.assertRaises(ValueError):
                self.cli("--source_session_id", "previous", "--model.training.epochs", "90")
        find.assert_called_with("previous")

    def test_exclusive_sources(self):
        with self.assertRaisesRegex(ValueError, "mutuamente esclusivi"):
            self.cli("--requested_config", "config.json", "--source_session_id", "previous")


if __name__ == "__main__":
    unittest.main()
