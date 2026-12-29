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
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from Source import configuration as c

#   ####################################################################    #
#   Definizione dei test

class ConfigurationTests(unittest.TestCase):

    #   -----------------------------------------------------------------   #
    #   Funzioni di utilità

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

    #   -----------------------------------------------------------------   #
    #   TEST 01, 02
    #   Configurazione unimodale con 'fit' omesso (default) o 'fit: null' in JSON parziale.

    def test_unimodal_partial_fit_omitted_or_null(self):
        # TEST 01: Configurazione unimodale con fit.
        # Risultato atteso: Successo.
        sc = self.load([{"name": "single"}])
        self.assertIsInstance(sc.model.branch.fit, c.FitConfig)
        self.assertIs(sc.fit, sc.model.branch.fit)
        self.assertIsNone(sc.model.joint)
        self.assertIsNone(sc.model.fusion)

        # TEST 02: Configurazione unimodale senza fit ('fit: null').
        # Risultato atteso: ValueError.
        with self.assertRaisesRegex(ValueError, r"\bFitConfig\b"):
            self.load([{"name": "single", "fit": None}])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 03, 04
    #   Configurazione unimodale con sezioni 'joint' o 'fusion' specificate.
    #   Risultato atteso: ValueError (per entrambi i test).

    def test_unimodal_rejects_joint_or_fusion(self):
        for section in ("joint", "fusion"):
            with self.subTest(section=section):
                # TEST 03: Configurazione unimodale con 'joint'.
                # TEST 04: Configurazione unimodale con 'fusion'.
                with self.assertRaisesRegex(ValueError, rf"model\.{section}"):
                    self.load([{"name": "single"}], **{section: {}})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 05, 13, 15, 16, 18
    #   Modello multimodale J con tre branch sullo stesso input_kind e nomi distinti.
    #   Risultato atteso: Successo (fit omesso/null -> None, fine_tuning disattivato).

    def test_same_input_distinct_names_and_repr(self):
        # TEST 05: Addestramento multimodale congiunto (J).
        # TEST 13: Più branch con lo stesso input_kind compatibile.
        # TEST 15: Multimodale con 'fit: null'.
        # TEST 16: Multimodale con 'fit' omesso nel JSON parziale.
        # TEST 18: 'fine_tuning' non impostato/null.
        sc = self.load(
            [{"name": "first"}, {"name": "second"}, {"name": "third"}],
            joint={"training": {"batch_size": 64}},
            fusion={"hidden_dim": 128}
        )

        self.assertEqual([b.name for b in sc.model.branches], ["first", "second", "third"])
        self.assertEqual({b.input_kind for b in sc.model.branches}, {"packets"})
        self.assertEqual(sc.model.input_kinds, ("packets",))
        self.assertIs(sc.fit, sc.model.joint)
        self.assertEqual(sc.fit.training.batch_size, 64)
        self.assertIsNone(sc.model.fusion.fine_tuning)
        self.assertTrue(all(b.fit is None for b in sc.model.branches))
        self.assertIn("[FUSION]", repr(sc))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 06
    #   Addestramento multimodale congiunto con fine-tuning (J+FT) e senza pre-training.
    #   Risultato atteso: Successo.

    def test_joint_plus_fine_tuning_without_pretraining(self):
        sc = self.load(
            [{"name": "first"}, {"name": "second"}],
            joint={"training": {"batch_size": 64}},
            fusion={"fine_tuning": {"training": {"batch_size": 16}}},
        )

        self.assertTrue(all(b.fit is None for b in sc.model.branches))
        self.assertIs(sc.fit, sc.model.joint)
        self.assertEqual(sc.fit.training.batch_size, 64)
        self.assertEqual(sc.model.fusion.fine_tuning.training.batch_size, 16)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 07, 08, 09, 14
    #   Rifiuto delle varianti di pre-training nei modelli multimodali.
    #   Risultato atteso: NotImplementedError.

    def test_multimodal_rejects_pretraining_variants(self):
        cases = [
            (
                # TEST 07: PT+J+FT.
                "PT+J+FT",
                [{"name": "a", "fit": {}}, {"name": "b", "fit": {}}],
                {"joint": {}, "fusion": {"fine_tuning": {}}},
            ),
            (
                # TEST 08: PT+J.
                "PT+J",
                [{"name": "a", "fit": {}}, {"name": "b", "fit": {}}],
                {"joint": {}, "fusion": {"fine_tuning": None}},
            ),
            (
                # TEST 09: Pre-training parziale.
                # TEST 14: Multimodale con 'fit: {}'.
                "PT_parziale",
                [
                    {"name": "pretrained", "fit": {}},
                    {"name": "omitted"},
                    {"name": "disabled", "fit": None},
                ],
                {},
            ),
        ]

        for label, branches, model_kwargs in cases:
            with self.subTest(case=label):
                with self.assertRaisesRegex(NotImplementedError, "Pre-training"):
                    self.load(branches, **model_kwargs)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 10, 11
    #   Modello multimodale con 'joint' o 'fusion' esplicitamente null.
    #   Risultato atteso: ValueError.

    def test_multimodal_rejects_explicit_null_joint_or_fusion(self):
        branches = [{"name": "first"}, {"name": "second"}]
        self.assertTrue(self.load(branches).model.is_multimodal)

        for section in ("joint", "fusion"):
            with self.subTest(section=section):
                # TEST 10: Multimodale senza 'joint' (null).
                # TEST 11: Multimodale senza 'fusion' (null).
                with self.assertRaisesRegex(
                    ValueError, rf"model\.{section}.*null"
                ):
                    self.load(branches, **{section: None})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 12
    #   Modello multimodale con nomi dei branch duplicati.
    #   Risultato atteso: ValueError.

    def test_duplicate_names_rejected(self):
        with self.assertRaisesRegex(ValueError, "name"):
            self.load([{"name": "duplicate"}, {"name": "duplicate"}])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 17
    #   Modello multimodale con 'fine_tuning: {}' nel JSON parziale.
    #   Risultato atteso: Attivazione FT con i valori di default di FitConfig.

    def test_multimodal_fine_tuning_empty_dict_enables_defaults(self):
        sc = self.load(
            [{"name": "first"}, {"name": "second"}],
            fusion={"fine_tuning": {}},
        )

        self.assertTrue(sc.model.has_fine_tuning)
        self.assertEqual(sc.model.fusion.fine_tuning, c.FitConfig.from_defaults())

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 19
    #   Serializzazione e deserializzazione (round-trip) di una configurazione J+FT.
    #   Risultato atteso: Configurazione equivalente all'originale.

    def test_joint_plus_fine_tuning_snapshot_round_trip(self):
        original = self.load(
            [{"name": "first"}, {"name": "second"}],
            joint={"training": {"batch_size": 64}},
            fusion={"fine_tuning": {"training": {"batch_size": 16}}},
        )

        path = self.write(asdict(original))
        restored = c.SessionConfig.from_json(path, partial=False)

        self.assertEqual(restored, original)
        self.assertTrue(all(b.fit is None for b in restored.model.branches))
        self.assertIs(restored.fit, restored.model.joint)
        self.assertEqual(restored.fit.training.batch_size, 64)
        self.assertEqual(restored.model.fusion.fine_tuning.training.batch_size, 16)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 20
    #   Accesso alla proprietà 'model.branch' su un modello multimodale.
    #   Risultato atteso: AttributeError.

    def test_multimodal_branch_property_raises(self):
        sc = self.load([{"name": "first"}, {"name": "second"}])

        with self.assertRaisesRegex(AttributeError, "unimodali"):
            _ = sc.model.branch

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 21
    #   Creazione della configurazione di default tramite CLI vuota.
    #   Risultato atteso: Successo (uguale a SessionConfig.from_defaults()).

    def test_defaults(self):
        sc = self.cli()
        self.assertEqual(sc, c.SessionConfig.from_defaults())
        self.assertIs(sc.fit, sc.model.branch.fit)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 22
    #   Override da CLI dei campi principali del branch unimodale.
    #   Risultato atteso: Successo (valori aggiornati correttamente).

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

    #   -----------------------------------------------------------------   #
    #   TEST 23
    #   Conservazione dei valori dipendenti dal JSON quando la CLI modifica altri campi.
    #   Risultato atteso: Successo (patience e max_lr caricati dal JSON restano invariati).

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

    #   -----------------------------------------------------------------   #
    #   TEST 24
    #   Modifica esplicita da CLI dei parametri dipendenti (patience e max_lr).
    #   Risultato atteso: Successo (valori aggiornati ai flag CLI).

    def test_cli_changes_dependents_explicitly(self):
        b = self.cli(
            "--model.training.patience", "12",
            "--model.scheduler.max_lr", "0.01"
        ).model.branch

        self.assertEqual(b.fit.training.patience, 12)
        self.assertAlmostEqual(b.fit.scheduler.max_lr, 0.01)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 25
    #   Assenza di ricalcolo silenzioso dei default quando la CLI modifica epochs o learning_rate.
    #   Risultato atteso: patience invariata; assegnare un valore al 'learning_rate' non attiva lo scheduler.
    #   Nota: per la conservazione di un 'max_lr' esistente, vedi TEST 23 (valore esplicito nel JSON) o TEST 37 (valore derivato durante il caricamento del JSON).

    def test_cli_does_not_recompute_defaults(self):
        b = self.cli(
            "--model.training.epochs", "80",
            "--model.optimizer.learning_rate", "0.002"
        ).model.branch

        base = c.BranchConfig.from_defaults()
        self.assertEqual(b.fit.training.epochs, 80)
        self.assertAlmostEqual(b.fit.optimizer.learning_rate, 0.002)
        self.assertEqual(b.fit.training.patience, base.fit.training.patience)
        self.assertIsNone(b.fit.scheduler)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 26
    #   Configurazione da CLI di un modello quantistico con n_qubits e n_shots espliciti.
    #   Risultato atteso: Successo (n_qubits=7, n_shots=None).

    def test_quantum_cli_with_explicit_qubits(self):
        b = self.cli(
            "--model.architecture", "ange_probs",
            "--model.quantum.n_qubits", "7",
            "--model.quantum.n_shots", "null"
        ).model.branch

        self.assertEqual(b.quantum.n_qubits, 7)
        self.assertIsNone(b.quantum.n_shots)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 27
    #   Configurazione da CLI di un modello quantistico senza specificare n_qubits.
    #   Risultato atteso: Successo (utilizza QuantumConfig.from_defaults()).

    def test_quantum_cli_without_explicit_qubits(self):
        b = self.cli("--model.architecture", "ange_probs").model.branch
        self.assertEqual(b.quantum, c.QuantumConfig.from_defaults())

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 28
    #   Override parziale da CLI della sezione quantum su un JSON esistente.
    #   Risultato atteso: Successo (n_qubits aggiornato, q_layers preservato dal JSON).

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

    #   -----------------------------------------------------------------   #
    #   TEST 29
    #   Modello classico con flag quantistici passati da CLI.
    #   Risultato atteso: Successo (flag quantistici ignorati, quantum=None).

    def test_classic_ignores_quantum_flags(self):
        branch = self.cli(
            "--model.architecture", "baseline",
            "--model.quantum.n_qubits", "7",
        ).model.branch

        self.assertFalse(branch.is_quantum)
        self.assertIsNone(branch.quantum)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 30
    #   Rifiuto degli override CLI del modello quando la configurazione è multimodale.
    #   Risultato atteso: ValueError per ogni flag 'model.*'.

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

    #   -----------------------------------------------------------------   #
    #   TEST 31
    #   Caricamento di uno snapshot multimodale completo tramite '--source_session_id'.
    #   Risultato atteso: Successo (snapshot identico); ValueError con override CLI sul modello.

    def test_multimodal_snapshot_via_source(self):
        b = asdict(c.BranchConfig.from_defaults())
        b["fit"] = None
        snapshot = asdict(c.SessionConfig.from_defaults())
        snapshot["model"] = dict(
            branches=[b, dict(b, name="second")],
            joint=asdict(c.FitConfig.from_defaults()),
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

    #   -----------------------------------------------------------------   #
    #   TEST 32
    #   Utilizzo simultaneo di '--requested_config' e '--source_session_id'.
    #   Risultato atteso: ValueError (parametri mutuamente esclusivi).

    def test_exclusive_sources(self):
        with self.assertRaisesRegex(ValueError, "mutuamente esclusivi"):
            self.cli("--requested_config", "config.json", "--source_session_id", "previous")

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 33
    #   Rifiuto di una sotto-sezione sconosciuta all'interno di 'fit'.
    #   Risultato atteso: ValueError.

    def test_unknown_fit_section_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "optimzer"):
            self.load([{
                "fit": {"optimzer": {"learning_rate": 0.0003}},
            }])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 34
    #   Rifiuto di un valore stringa al posto di un booleano in 'RuntimeConfig.flags.debug'.
    #   Risultato atteso: ValueError.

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

    #   -----------------------------------------------------------------   #
    #   TEST 35
    #   Costruzione diretta di BranchConfig e FusionConfig con dizionari invalidi per 'fit' e 'fine_tuning'.
    #   Risultato atteso: ValueError.

    def test_direct_construction_rejects_invalid_fit_types(self):
        with self.assertRaisesRegex(ValueError, "fit"):
            replace(c.BranchConfig.from_defaults(), fit={})

        with self.assertRaisesRegex(ValueError, "fine_tuning"):
            replace(c.FusionConfig.from_defaults(), fine_tuning={})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 36
    #   Serializzazione e deserializzazione (round-trip) di una configurazione unimodale.
    #   Risultato atteso: Configurazione equivalente all'originale con 'joint' e 'fusion' nulli.

    def test_unimodal_snapshot_round_trip(self):
        original = self.load([{"name": "single"}])
        snapshot = asdict(original)

        self.assertIsNone(snapshot["model"]["joint"])
        self.assertIsNone(snapshot["model"]["fusion"])

        restored = c.SessionConfig.from_json(
            self.write(snapshot), partial=False
        )
        self.assertEqual(restored, original)
        self.assertIs(restored.fit, restored.model.branch.fit)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 37
    #   Derivazione di 'patience' e 'max_lr' da JSON parziale e successivi override da CLI.
    #   Risultato atteso: 'patience' e 'max_lr' sono derivati dal JSON e restano invariati quando la CLI modifica solo 'epochs' e 'learning_rate'; cambiano soltanto se passati esplicitamente.

    def test_partial_json_derives_defaults_before_cli_overrides(self):
        branches = [{"fit": {
            "training": {"epochs": 80},
            "optimizer": {"learning_rate": 0.002},
            "scheduler": {"name": "one_cycle"},
        }}]
        base = self.load(branches).fit
        self.assertEqual(base.training.patience, 8)
        self.assertAlmostEqual(base.scheduler.max_lr, 0.006)

        flags = (
            "--model.training.epochs", "40",
            "--model.optimizer.learning_rate", "0.01",
        )
        fit = self.load(branches, *flags).fit
        self.assertEqual((fit.training.epochs, fit.training.patience), (40, 8))
        self.assertAlmostEqual(fit.optimizer.learning_rate, 0.01)
        self.assertAlmostEqual(fit.scheduler.max_lr, 0.006)

        fit = self.load(
            branches, *flags,
            "--model.training.patience", "12",
            "--model.scheduler.max_lr", "0.03",
        ).fit
        self.assertEqual(fit.training.patience, 12)
        self.assertAlmostEqual(fit.scheduler.max_lr, 0.03)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 38
    #   Scheduler omesso o esplicitamente null nel JSON, con override CLI del learning rate.
    #   Risultato atteso: lo scheduler resta disabilitato e viene preservato come null dopo il salvataggio e il ricaricamento dello snapshot.

    def test_scheduler_omitted_or_null_stays_disabled(self):
        for fit in ({}, {"scheduler": None}):
            with self.subTest(fit=fit):
                session = self.load(
                    [{"fit": fit}], "--model.optimizer.learning_rate", "0.01"
                )
                self.assertIsNone(session.fit.scheduler)
                snapshot = asdict(session)
                self.assertIsNone(snapshot["model"]["branches"][0]["fit"]["scheduler"])
                self.assertEqual(c.SessionConfig.from_json(self.write(snapshot)), session)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 39
    #   Attivazione da CLI di uno scheduler assente, con e senza un JSON di partenza.
    #   Risultato atteso: in entrambi i casi, 'max_lr' viene inizializzato a 0.03 a partire dal learning rate 0.01 impostato da CLI.

    def test_cli_initializes_missing_scheduler(self):
        flags = (
            "--model.optimizer.learning_rate", "0.01",
            "--model.scheduler.name", "one_cycle",
        )
        cases = (
            ("cli_only", self.cli(*flags).fit, 0.03),
            ("json_then_cli", self.load([{"fit": {"scheduler": None}}], *flags).fit, 0.03),
        )

        for label, fit, expected in cases:
            with self.subTest(path=label):
                self.assertEqual(fit.scheduler.name, "one_cycle")
                self.assertAlmostEqual(fit.optimizer.learning_rate, 0.01)
                self.assertAlmostEqual(fit.scheduler.max_lr, expected)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 40
    #   Validazione del campo 'scheduler.name' nel JSON parziale.
    #   Risultato atteso: i nomi supportati sono accettati; i nomi precedenti e il valore null per 'scheduler.name' causano ValueError.

    def test_scheduler_names(self):
        for name in ("one_cycle", "linear", "step"):
            with self.subTest(name=name):
                fit = self.load([{"fit": {"scheduler": {"name": name}}}]).fit
                self.assertEqual(fit.scheduler.name, name)
        for name in ("NoSched", "OneCycleSched", "LinearSched", "StepSched", None):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.load([{"fit": {"scheduler": {"name": name}}}])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 41
    #   Validazione del campo 'name' dei branch nel JSON parziale.
    #   Risultato atteso: i nomi non conformi causano ValueError; un identificativo valido come 'Header_2' viene accettato.

    def test_invalid_branch_names(self):
        for name in ("", " branch", "a.b", "a-b", "1branch", "_branch", "class", "caffè"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "name"):
                self.load([{"name": name}])
        self.assertEqual(self.load([{"name": "Header_2"}]).model.branch.name, "Header_2")

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 42
    #   Validazione di 'input_kind' rispetto ai valori ammessi e all'architettura.
    #   Risultato atteso: ValueError per una rappresentazione sconosciuta o non supportata dall'architettura selezionata.

    def test_invalid_and_incompatible_input_kinds(self):
        for kind in ("unknown", "histograms"):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                self.load([{"architecture": "traffic", "input_kind": kind}])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 43
    #   Validazione e round-trip del campo 'fusion.feature_normalization'.
    #   Risultato atteso: 'null', 'l2' e 'layernorm' sono accettati e preservati nello snapshot; i valori non ammessi e il vecchio campo 'normalize_features' causano ValueError.

    def test_feature_normalization_schema(self):
        branches = [{"name": "first"}, {"name": "second"}]
        self.assertIsNone(self.load(branches).model.fusion.feature_normalization)
        for value in (None, "l2", "layernorm"):
            with self.subTest(value=value):
                session = self.load(branches, fusion={"feature_normalization": value})
                self.assertEqual(session.model.fusion.feature_normalization, value)
                self.assertEqual(c.SessionConfig.from_json(self.write(asdict(session))), session)
        for value in (True, "L2", "batchnorm"):
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "feature_normalization"):
                self.load(branches, fusion={"feature_normalization": value})
        with self.assertRaisesRegex(ValueError, "normalize_features"):
            self.load(branches, fusion={"normalize_features": True})

        # end

    # end class ConfigurationTests

#   ####################################################################    #
#   Main

if __name__ == "__main__":
    unittest.main()
