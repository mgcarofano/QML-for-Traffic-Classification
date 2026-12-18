"""
    ## test_configuration.py \n
    *di Mario Gabriele Carofano*

    ---

    Suite di test per la patch "Estensione multi-modale" applicata sul file configuration.py.

"""

#   ####################################################################    #
#   Librerie

import json
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Source import configuration as c

#   ####################################################################    #
#   Definizione dei test

class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "config.json"

        # end

    def write(self, data):
        self.path.write_text(json.dumps(data), encoding="utf-8")
        return str(self.path)

        # end

    def load(self, branches, *flags, **model):
        path = self.write({"model": {"branches": branches, **model}})
        return self.cli("--requested_config", path, *flags)

        # end

    def cli(self, *flags):
        return c.SessionConfig.from_args(c.parse_args(list(flags)))

        # end

    def test_defaults(self):
        sc = self.cli()
        self.assertEqual(sc, c.SessionConfig.from_defaults())
        self.assertIs(sc.fit, sc.model.branch.fit)

        # end

    def test_unimodal_cli(self):
        b = self.cli(
            "--model.name", "spatial",
            "--model.architecture", "resnet",
            "--model.input_kind", "histograms",
            "--model.training.batch_size", "64"
        ).model.branch

        self.assertEqual(
            (b.name, b.architecture, b.input_kind, b.fit.training.batch_size),
            ("spatial", "resnet", "histograms", 64)
        )

        # end

    def test_json_values_survive_cli(self):
        branches = [{
            "fit": {
                "training": {
                    "patience": 12
                },
                "scheduler": {
                    "max_lr": 0.01
                }
            }
        }]

        b = self.load(
            branches,
            "--model.training.epochs", "80",
            "--model.optimizer.learning_rate", "0.002"
        ).model.branch

        self.assertEqual((b.fit.training.epochs, b.fit.training.patience), (80, 12))
        self.assertAlmostEqual(b.fit.optimizer.learning_rate, 0.002)
        self.assertAlmostEqual(b.fit.scheduler.max_lr, 0.01)

        # end

    def test_cli_changes_dependents_explicitly(self):
        b = self.cli(
            "--model.training.patience", "12",
            "--model.scheduler.max_lr", "0.01"
        ).model.branch

        self.assertEqual(b.fit.training.patience, 12)
        self.assertAlmostEqual(b.fit.scheduler.max_lr, 0.01)

        # end

    def test_cli_does_not_recompute_defaults(self):
        b = self.cli(
            "--model.training.epochs", "80",
            "--model.optimizer.learning_rate", "0.002"
        ).model.branch

        base = c.BranchConfig.from_defaults()
        self.assertEqual(b.fit.training.patience, base.fit.training.patience)
        self.assertAlmostEqual(b.fit.scheduler.max_lr, base.fit.scheduler.max_lr)

        # end

    def test_quantum_cli_with_explicit_qubits(self):
        b = self.cli(
            "--model.architecture", "ange_probs",
            "--model.quantum.n_qubits", "7",
            "--model.quantum.n_shots", "null"
        ).model.branch

        self.assertEqual(b.quantum.n_qubits, 7)
        self.assertIsNone(b.quantum.n_shots)

        # end

    def test_quantum_cli_without_explicit_qubits(self):
        b = self.cli("--model.architecture", "ange_probs").model.branch
        self.assertEqual(b.quantum, c.QuantumConfig.from_defaults())

        # end

    def test_quantum_override_preserves_other_json_fields(self):
        b = self.load(
            [{
                "architecture": "ange_probs",
                "quantum": {"n_qubits": 4, "q_layers": 2}
            }],
            "--model.quantum.n_qubits", "7"
        ).model.branch

        self.assertEqual(
            (b.quantum.n_qubits, b.quantum.q_layers),
            (7, 2)
        )

        # end

    def test_classic_ignores_quantum_flags(self):
        branch = self.cli(
            "--model.architecture", "baseline",
            "--model.quantum.n_qubits", "7",
        ).model.branch

        self.assertFalse(branch.is_quantum)
        self.assertIsNone(branch.quantum)

        # end

    def test_same_input_distinct_names_and_repr(self):
        sc = self.load(
            [{"name": "first"}, {"name": "second"}, {"name": "third"}],
            fusion={
                "hidden_dim": 128,
                "fit": {
                    "training": { "batch_size": 64 }
                }
            }
        )

        self.assertEqual([b.name for b in sc.model.branches], ["first", "second", "third"])
        self.assertEqual({b.input_kind for b in sc.model.branches}, {"packets"})
        self.assertIs(sc.fit, sc.model.fusion.fit)
        self.assertEqual(sc.fit.training.batch_size, 64)
        self.assertNotEqual(sc.model.branches[0].fit.training.batch_size, 64)
        self.assertIn("[FUSION]", repr(sc))

        # end

    def test_duplicate_names_rejected(self):
        with self.assertRaisesRegex(ValueError, "name"):
            self.load([{"name": "duplicate"}, {"name": "duplicate"}])

        # end

    def test_multimodal_rejects_model_flags(self):
        self.assertTrue(self.load([{"name": "a"}, {"name": "b"}]).model.is_multimodal)
        flag_value_list = [
            ("--model.name", "other"),
            ("--model.quantum.n_qubits", "7"),
            ("--model.training.epochs", "90")
        ]
    
        for flag, value in flag_value_list:
            with self.subTest(flag=flag), self.assertRaisesRegex(ValueError, "solo per modelli unimodali"):
                self.load([{"name": "a"}, {"name": "b"}], flag, value)

        # end

    def test_multimodal_snapshot_via_source(self):
        b = asdict(c.BranchConfig.from_defaults())
        snapshot = asdict(c.SessionConfig.from_defaults())
        snapshot["model"] = dict(
            branches=[b, dict(b, name="second")],
            fusion=asdict(c.FusionConfig.from_defaults())
        )
        path = self.write(snapshot)
        expected = c.SessionConfig.from_json(path, partial=False)
        with patch.object(c, "find_session_config", return_value=Path(path)) as find:
            self.assertEqual(self.cli("--source_session_id", "previous"), expected)
            with self.assertRaises(ValueError):
                self.cli("--source_session_id", "previous", "--model.training.epochs", "90")
        find.assert_called_with("previous")

        # end

    def test_exclusive_sources(self):
        with self.assertRaisesRegex(ValueError, "mutuamente esclusivi"):
            self.cli("--requested_config", "config.json", "--source_session_id", "previous")

        # end
    
    def test_unknown_fit_section_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "optimzer"):
            self.load([{
                "fit": {"optimzer": {"learning_rate": 0.0003}},
            }])

        # end

    def test_runtime_snapshot_rejects_string_debug_flag(self):
        runtime = c.RuntimeConfig.from_defaults()
        snapshot = {
            "flags": asdict(runtime.flags),
            "launch": asdict(runtime.launch),
        }

        # Verifica che lo snapshot sia caricabile prima di alterarlo.
        c.RuntimeConfig.from_json(self.write(snapshot))

        snapshot["flags"]["debug"] = "false"  # Stringa JSON, non booleano.
        path = self.write(snapshot)

        with self.assertRaisesRegex(ValueError, r"\bdebug\b"):
            c.RuntimeConfig.from_json(path)

        # end

#   ####################################################################    #
#   Main

if __name__ == "__main__":
    unittest.main()
