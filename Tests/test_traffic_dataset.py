"""
    ## test_traffic_dataset.py \n
    *di Mario Gabriele Carofano*

    ---

    Suite di test per la patch "Estensione multi-modale" applicata sul file traffic_dataset.py.

"""

#   ####################################################################    #
#   Librerie

import os
import pickle
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

from Source.configuration import SessionConfig, TrafficConfig, TrafficFiltersConfig, CrossValidationConfig
from Source.configuration import RuntimeConfig, FlagsConfig, LaunchConfig
from Source.configuration import ModelConfig, FitConfig, TrainingConfig, FusionConfig, BranchConfig, PreprocessingConfig

from Source import traffic_dataset as td

#   ####################################################################    #
#   Definizione dei test

class TrafficDatasetTests(unittest.TestCase):

    #   -----------------------------------------------------------------   #
    #   Funzioni di utilità

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

        self.prev_cwd = Path.cwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, self.prev_cwd)

        # Percorso che rispecchia la struttura reale del progetto.
        self.rel_pickle = Path(
            "Dataset/originals/2019/app/"
            "mirage2019_LOPEZ_lopez_lopez_100P_4F_APP_xST_PAD_metadata.pickle"
        )
        self.rel_pickle.parent.mkdir(parents=True, exist_ok=True)
        self._write_synthetic_pickle(self.rel_pickle)

        self.session_dir = self.root / "Results" / "test_session"
        self.fold_dir = self.session_dir / "fold0"
        self.eval_dir = self.root / "Results" / "eval_session" / "fold0"
        self.labels_map_path = self.session_dir / "labels_map.json"
        self.fold_dir.mkdir(parents=True, exist_ok=True)

        # end

    def _write_synthetic_pickle(
            self,
            path: Path,
            n_flows: int = 24,
            n_packets: int = 10,
            seed: int = 42,
            negative_dir: bool = False,
        ):
        """Crea un file .pickle Mirage sintetico bilanciato su 3 classi."""
        rng = np.random.default_rng(seed)
        flows = []
        labels = []
        class_names = ["AppA", "AppB", "AppC"]

        for i in range(n_flows):
            flow = np.full((n_packets, 4), -1.0, dtype=np.float64)
            # Numero di pacchetti reali variabile in [3, n_packets - 2] (con padding finale).
            real_len = int(rng.integers(3, n_packets - 1))
            direction = rng.integers(0, 2, size=real_len).astype(np.float64)
            if negative_dir:
                direction = -1.0 * np.ones(real_len, dtype=np.float64)
            pl = rng.integers(60, 1200, size=real_len).astype(np.float64)
            win = rng.integers(0, 65535, size=real_len).astype(np.float64)
            iat = rng.integers(100, 5000, size=real_len).astype(np.float64)

            flow[:real_len, 0] = direction
            flow[:real_len, 1] = pl
            flow[:real_len, 2] = win
            flow[:real_len, 3] = iat

            flows.append(flow)
            labels.append(class_names[i % len(class_names)])

        with path.open("wb") as stream:
            pickle.dump(flows, stream)
            pickle.dump(np.array(labels), stream)

        # end

    def make_sc(self, branches, *, sub_sample_ratio=1.0, test_folds=1, test_ratio=0.25, batch_size=4):
        """Costruisce una SessionConfig valida (unimodale o multimodale)."""
        branch_objs = tuple(branches)
        is_multimodal = len(branch_objs) > 1

        if is_multimodal:
            joint = replace(
                FitConfig.from_defaults(),
                training=replace(TrainingConfig.from_defaults(), batch_size=batch_size),
            )
            fusion = FusionConfig.from_defaults()
        else:
            b = branch_objs[0]
            if b.fit is not None:
                b = replace(
                    b,
                    fit=replace(
                        b.fit,
                        training=replace(b.fit.training, batch_size=batch_size),
                    ),
                )
            branch_objs = (b,)
            joint = None
            fusion = None

        model = ModelConfig(branches=branch_objs, joint=joint, fusion=fusion)
        kfold = CrossValidationConfig(
            train_ratio=0.8,
            val_ratio=0.2,
            test_folds=test_folds,
            test_ratio=test_ratio if test_folds == 1 else None,
            sub_sample_ratio=sub_sample_ratio,
        )
        traffic = TrafficConfig(
            mtu=1500,
            bin_size=150,  # Griglia compatta 10x10 per test veloci.
            filters=TrafficFiltersConfig.from_defaults(),
        )
        return SessionConfig(traffic=traffic, kfold=kfold, model=model)

        # end

    def make_rc(
            self,
            *,
            exec_mode_train=True,
            allow_artifact_rebuild=False,
            flows_to_inspect=None,
            random_seed=123,
            save_output=True,
        ):
        """Costruisce una RuntimeConfig configurabile per i test."""
        flags = FlagsConfig(
            debug=False,
            debug_cycle=False,
            save_output=save_output,
            allow_artifact_rebuild=allow_artifact_rebuild,
        )
        launch = LaunchConfig(
            source_session_id=None if exec_mode_train else "prev_session",
            dataset=str(self.rel_pickle),
            exec_mode_train=exec_mode_train,
            requested_device="cpu",
            requested_dtype="float32",
            requested_config="",
            random_seed=random_seed,
            flows_to_inspect=flows_to_inspect,
        )
        return RuntimeConfig(flags=flags, launch=launch)

        # end

    def branch_packets(self, name="b_pkt", strategy="MinMax", apply_length_mask=True, unimodal=True):
        return BranchConfig(
            name=name,
            architecture="baseline",
            input_kind="packets",
            preprocessing=PreprocessingConfig(strategy=strategy, apply_length_mask=apply_length_mask),
            fit=FitConfig.from_defaults() if unimodal else None,
            quantum=None,
        )

        # end

    def branch_histograms(self, name="b_hist", strategy="Identity", apply_length_mask=False, unimodal=True):
        return BranchConfig(
            name=name,
            architecture="resnet",
            input_kind="histograms",
            preprocessing=PreprocessingConfig(strategy=strategy, apply_length_mask=apply_length_mask),
            fit=FitConfig.from_defaults() if unimodal else None,
            quantum=None,
        )

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 01
    #   Popolazione condivisa: stessi FlowID tra packets, histograms e multimodale.
    #   Risultato atteso: Sequenze di FlowID identiche in tutti e tre i casi.

    def test_shared_population(self):
        rc = self.make_rc()
        sc_pkt = self.make_sc([self.branch_packets(unimodal=True)])
        sc_hist = self.make_sc([self.branch_histograms(unimodal=True)])
        sc_mm = self.make_sc([
            self.branch_packets("p", unimodal=False),
            self.branch_histograms("h", unimodal=False),
        ])

        _, _, meta_pkt, _ = td.load_dataset(self.labels_map_path, None, sc_pkt, rc)
        _, _, meta_hist, _ = td.load_dataset(self.labels_map_path, None, sc_hist, rc)
        _, _, meta_mm, _ = td.load_dataset(self.labels_map_path, None, sc_mm, rc)

        np.testing.assert_array_equal(meta_pkt["FlowID"].to_numpy(), meta_hist["FlowID"].to_numpy())
        np.testing.assert_array_equal(meta_pkt["FlowID"].to_numpy(), meta_mm["FlowID"].to_numpy())

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 02
    #   Etichette condivise: stesso y_encoded e stessa mappatura tra unimodale e multimodale.
    #   Risultato atteso: y_encoded e class_names identici.

    def test_shared_labels(self):
        rc = self.make_rc()
        sc_pkt = self.make_sc([self.branch_packets(unimodal=True)])
        sc_mm = self.make_sc([
            self.branch_packets("p", unimodal=False),
            self.branch_histograms("h", unimodal=False),
        ])

        _, y_pkt, _, classes_pkt = td.load_dataset(self.labels_map_path, None, sc_pkt, rc)
        _, y_mm, _, classes_mm = td.load_dataset(self.labels_map_path, self.labels_map_path, sc_mm, rc)

        np.testing.assert_array_equal(y_pkt, y_mm)
        self.assertEqual(classes_pkt, classes_mm)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 03
    #   Invarianza all'ordine dei branch: invertire packets/histograms non altera le cache.
    #   Risultato atteso: Stessi file di cache e nessuna rigenerazione.

    def test_branch_order_invariance(self):
        rc = self.make_rc()
        sc_ph = self.make_sc([
            self.branch_packets("p", unimodal=False),
            self.branch_histograms("h", unimodal=False),
        ])
        sc_hp = self.make_sc([
            self.branch_histograms("h", unimodal=False),
            self.branch_packets("p", unimodal=False),
        ])

        raw_ph, meta_ph = td.load_or_build_representations(sc_ph, rc)
        _, meta_path, packets_path, histograms_path = td._build_cache_paths(sc_ph, rc)
        files_before = sorted(p.name for p in meta_path.parent.iterdir())

        with patch.object(td, "mirage_pickle_converter", side_effect=AssertionError("Rigenerazione inattesa")):
            raw_hp, meta_hp = td.load_or_build_representations(sc_hp, rc)

        files_after = sorted(p.name for p in meta_path.parent.iterdir())
        self.assertEqual(files_before, files_after)
        self.assertTrue(packets_path.is_file() and histograms_path.is_file())
        np.testing.assert_array_equal(meta_ph["FlowID"].to_numpy(), meta_hp["FlowID"].to_numpy())
        np.testing.assert_array_equal(raw_ph["packets"], raw_hp["packets"])
        np.testing.assert_array_equal(raw_ph["histograms"], raw_hp["histograms"])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 04
    #   input_kind duplicato: due branch 'packets' usano una sola rappresentazione grezza.
    #   Risultato atteso: raw_inputs contiene la sola chiave 'packets'.

    def test_duplicate_input_kind(self):
        rc = self.make_rc()
        sc = self.make_sc([
            self.branch_packets("pkt_a", strategy="MinMax", unimodal=False),
            self.branch_packets("pkt_b", strategy="Log1p", unimodal=False),
        ])

        raw_inputs, _ = td.load_or_build_representations(sc, rc)
        self.assertEqual(tuple(raw_inputs.keys()), ("packets",))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 05
    #   Cache cold vs warm: prima generazione e ricaricamento da disco producono dati identici.
    #   Risultato atteso: raw_inputs e metadata identici; converter non richiamato al secondo giro.

    def test_cache_cold_vs_warm(self):
        rc = self.make_rc()
        sc = self.make_sc([
            self.branch_packets("p", unimodal=False),
            self.branch_histograms("h", unimodal=False),
        ])

        raw_cold, meta_cold = td.load_or_build_representations(sc, rc)
        with patch.object(td, "mirage_pickle_converter", side_effect=AssertionError("Non dovrebbe rigenerare")):
            raw_warm, meta_warm = td.load_or_build_representations(sc, rc)

        np.testing.assert_array_equal(meta_cold["FlowID"].to_numpy(), meta_warm["FlowID"].to_numpy())
        np.testing.assert_array_equal(raw_cold["packets"], raw_warm["packets"])
        np.testing.assert_array_equal(raw_cold["histograms"], raw_warm["histograms"])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 06
    #   Cache incrementale: aggiungendo histograms viene generata soltanto la vista mancante.
    #   Risultato atteso: build_packets=False e build_histograms=True nella seconda chiamata.

    def test_incremental_cache(self):
        rc = self.make_rc()
        sc_pkt = self.make_sc([self.branch_packets(unimodal=True)])
        sc_hist = self.make_sc([self.branch_histograms(unimodal=True)])

        td.load_or_build_representations(sc_pkt, rc)
        real_converter = td.mirage_pickle_converter

        with patch.object(td, "mirage_pickle_converter", wraps=real_converter) as spy:
            td.load_or_build_representations(sc_hist, rc)

        spy.assert_called_once()
        _, kwargs = spy.call_args
        self.assertFalse(kwargs["build_packets"])
        self.assertTrue(kwargs["build_histograms"])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 07
    #   Bypass cache in modalità diagnostica con cache già popolata.
    #   Risultato atteso: cache intatta e restituiti solo i FlowID richiesti.

    def test_debug_cache_bypass_with_existing_cache(self):
        sc = self.make_sc([self.branch_packets(unimodal=True)])
        rc_normal = self.make_rc()
        td.load_or_build_representations(sc, rc_normal)

        _, meta_path, packets_path, _ = td._build_cache_paths(sc, rc_normal)
        meta_mtime_before = meta_path.stat().st_mtime_ns
        pkt_mtime_before = packets_path.stat().st_mtime_ns

        rc_diag = self.make_rc(flows_to_inspect=(1, 4))
        raw_diag, meta_diag = td.load_or_build_representations(sc, rc_diag)

        self.assertEqual(meta_diag["FlowID"].tolist(), [1, 4])
        self.assertEqual(len(raw_diag["packets"]), 2)
        self.assertEqual(meta_path.stat().st_mtime_ns, meta_mtime_before)
        self.assertEqual(packets_path.stat().st_mtime_ns, pkt_mtime_before)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 08
    #   Disallineamento FlowID nella cache: archivio .npz alterato rispetto a metadata.csv.
    #   Risultato atteso: ValueError.

    def test_cache_flow_id_mismatch(self):
        rc = self.make_rc()
        sc = self.make_sc([self.branch_packets(unimodal=True)])
        td.load_or_build_representations(sc, rc)

        _, _, packets_path, _ = td._build_cache_paths(sc, rc)
        with np.load(packets_path, allow_pickle=False) as archive:
            data = archive["data"]
            bad_flow_ids = archive["flow_ids"][::-1]  # Ordine invertito.

        np.savez_compressed(packets_path, data=data, flow_ids=bad_flow_ids)

        with self.assertRaisesRegex(ValueError, "FlowID"):
            td.load_or_build_representations(sc, rc)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 09
    #   Invalidazione cache dopo modifica del dataset originale.
    #   Risultato atteso: Saltato (manifest con SHA-256 non ancora implementato in traffic_dataset.py).

    @unittest.skip("Manifest con fingerprint SHA-256 del sorgente non ancora implementato.")
    def test_cache_source_changed(self):
        pass

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 10, 11
    #   Uguaglianza degli indici di split e dei FlowID effettivi tra modelli diversi.
    #   Risultato atteso: train/val/test indici e FlowID identici.

    def test_same_split_indices_and_flow_ids(self):
        rc = self.make_rc(random_seed=777)
        sc_pkt = self.make_sc([self.branch_packets(unimodal=True)])
        sc_mm = self.make_sc([
            self.branch_histograms("h", unimodal=False),
            self.branch_packets("p", unimodal=False),
        ])

        # TEST 10: Uguaglianza esatta degli indici delle tre partizioni.
        # TEST 11: Uguaglianza dei FlowID effettivi per ogni partizione.
        _, _, _, prep_pkt = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc_pkt, rc
        )
        idx_pkt, _ = prep_pkt(0, self.fold_dir)
        with np.load(self.fold_dir / "split_indices.npz", allow_pickle=False) as sp_pkt:
            payload_pkt = {k: sp_pkt[k].copy() for k in sp_pkt.files}

        eval_fold_dir = self.root / "Results" / "mm_session" / "fold0"
        eval_fold_dir.mkdir(parents=True, exist_ok=True)
        _, _, _, prep_mm = td.prepare_data_pipeline(
            self.labels_map_path, self.labels_map_path, torch.device("cpu"), torch.float32, sc_mm, rc
        )
        idx_mm, _ = prep_mm(0, eval_fold_dir)
        with np.load(eval_fold_dir / "split_indices.npz", allow_pickle=False) as sp_mm:
            payload_mm = {k: sp_mm[k].copy() for k in sp_mm.files}

        for a, b in zip(idx_pkt, idx_mm):
            np.testing.assert_array_equal(a, b)

        for key in payload_pkt:
            np.testing.assert_array_equal(payload_pkt[key], payload_mm[key])

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 12
    #   Split dopo sub-sampling: coerenza tra indici correnti e FlowID originali.
    #   Risultato atteso: flow_ids[indices] coincide con *_flow_ids salvati nello split.

    def test_split_after_subsampling(self):
        rc = self.make_rc(random_seed=99)
        sc = self.make_sc([self.branch_packets(unimodal=True)], sub_sample_ratio=0.75)

        _, _, metadata, _ = td.load_dataset(self.labels_map_path, None, sc, rc)
        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc, rc
        )
        prep(0, self.fold_dir)

        expected_flow_ids = metadata["FlowID"].to_numpy(dtype=np.int64)
        with np.load(self.fold_dir / "split_indices.npz", allow_pickle=False) as saved:
            for part in ("train", "val", "test"):
                np.testing.assert_array_equal(
                    saved[f"{part}_flow_ids"],
                    expected_flow_ids[saved[part]],
                )

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 13
    #   Assenza di data leakage attraverso la pipeline completa.
    #   Risultato atteso: MinMax fit solo su train (0, 10) trasforma val=100 -> 10.0 e test=200 -> 20.0.

    def test_no_preprocessing_leakage_end_to_end(self):
        # Dataset sintetico con 12 flussi (4 per classe) e 3 pacchetti reali ciascuno.
        # Per ogni classe assegniamo un valore distintivo su PL (colonna 1) in base al ruolo noto.
        rc = self.make_rc(random_seed=42)
        sc = self.make_sc([self.branch_packets("p", strategy="MinMax", apply_length_mask=True, unimodal=True)],
                          test_folds=1, test_ratio=0.25, batch_size=12)

        # 1. Calcola in anticipo gli split della pipeline su 24 flussi.
        pickle_path = Path("Dataset/originals/2019/app/leak_check.pickle")
        self._write_synthetic_pickle(pickle_path, n_flows=24, n_packets=6, seed=7)
        rc = replace(rc, launch=replace(rc.launch, dataset=str(pickle_path)))

        _, y_enc, _, _ = td.load_dataset(self.labels_map_path, None, sc, rc)
        folds = td.split_dataset(y_enc, sc.kfold, rc.launch.random_seed)
        non_test, test_idx = folds[0]
        train_idx, val_idx = td.split_train_val(non_test, y_enc[non_test], sc.kfold, rc.launch.random_seed)

        # 2. Riscrive la colonna PL (indice 1) del .pickle usando valori deterministici noti:
        #    train -> 0.0 e 10.0 | val -> 100.0 | test -> 200.0
        with pickle_path.open("rb") as f:
            flows = pickle.load(f)
            labels = pickle.load(f)

        for pos, fid in enumerate(train_idx):
            val = 0.0 if pos == 0 else 10.0
            real_mask = (flows[fid] != -1).any(axis=1)
            flows[fid][real_mask, 1] = val

        for fid in val_idx:
            real_mask = (flows[fid] != -1).any(axis=1)
            flows[fid][real_mask, 1] = 100.0

        for fid in test_idx:
            real_mask = (flows[fid] != -1).any(axis=1)
            flows[fid][real_mask, 1] = 200.0

        with pickle_path.open("wb") as f:
            pickle.dump(flows, f)
            pickle.dump(labels, f)

        # Rimuove la cache precedente per forzare la rilettura del sorgente aggiornato.
        _, meta_path, _, _ = td._build_cache_paths(sc, rc)
        for p in meta_path.parent.glob("*"):
            p.unlink()

        # 3. Esegue la pipeline reale.
        fold_dir = self.root / "Results" / "leak_session" / "fold0"
        fold_dir.mkdir(parents=True, exist_ok=True)
        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc, rc
        )
        _, (train_loader, val_loader, test_loader) = prep(0, fold_dir)

        # Verifica sia sullo scaler persistito sia sui tensori effettivi dei DataLoader.
        with (fold_dir / "scaler_p.pkl").open("rb") as f:
            scaler = pickle.load(f)

        self.assertAlmostEqual(float(scaler.data_min_[1]), 0.0, places=5)
        self.assertAlmostEqual(float(scaler.data_max_[1]), 10.0, places=5)

        x_val, _, l_val = next(iter(val_loader))
        x_test, _, l_test = next(iter(test_loader))
        self.assertTrue(torch.allclose(x_val[0, :l_val[0], 1], torch.tensor(10.0), atol=1e-4))
        self.assertTrue(torch.allclose(x_test[0, :l_test[0], 1], torch.tensor(20.0), atol=1e-4))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 14
    #   Scaler indipendenti per branch: stesso input_kind ma strategie differenti.
    #   Risultato atteso: Due file scaler_<branch>.pkl distinti e coerenti su disco.

    def test_independent_branch_scalers(self):
        rc = self.make_rc()
        sc = self.make_sc([
            self.branch_packets("pkt_minmax", strategy="MinMax", unimodal=False),
            self.branch_packets("pkt_log1p", strategy="Log1p", unimodal=False),
        ])

        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc, rc
        )
        prep(0, self.fold_dir)

        s_minmax_path = self.fold_dir / "scaler_pkt_minmax.pkl"
        s_log1p_path = self.fold_dir / "scaler_pkt_log1p.pkl"
        self.assertTrue(s_minmax_path.is_file())
        self.assertTrue(s_log1p_path.is_file())

        with s_minmax_path.open("rb") as f1, s_log1p_path.open("rb") as f2:
            s_minmax = pickle.load(f1)
            s_log1p = pickle.load(f2)

        self.assertEqual(type(s_minmax).__name__, "MinMaxScaler")
        self.assertEqual(type(s_log1p).__name__, "FunctionTransformer")

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 15
    #   Maschera del padding: le righe di padding sono escluse da fit e transform.
    #   Risultato atteso: Posizioni di padding esattamente a 0.0 dopo apply_data_preprocessing.

    def test_padding_mask(self):
        rc = self.make_rc()
        preprocessing = PreprocessingConfig(strategy="MinMax", apply_length_mask=True)
        X = np.array([
            [[1.0, 10.0], [2.0, 20.0], [-1.0, -1.0]],
            [[3.0, 30.0], [-1.0, -1.0], [-1.0, -1.0]],
        ], dtype=np.float32)
        lengths = np.array([2, 1], dtype=np.int64)

        scaler = td.build_scaler(X, lengths, self.fold_dir / "scaler_mask.pkl", None, preprocessing, rc)
        X_proc = td.apply_data_preprocessing(X, scaler, lengths, preprocessing)

        # Il minimo deve essere 1.0 (non -1.0 del padding).
        self.assertAlmostEqual(float(scaler.data_min_[0]), 1.0)
        # Le righe di padding devono essere azzerate.
        self.assertTrue(np.all(X_proc[0, 2, :] == 0.0))
        self.assertTrue(np.all(X_proc[1, 1:, :] == 0.0))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 16
    #   Dominio Log1p non valido: valori <= -1 devono essere rifiutati.
    #   Risultato atteso: ValueError.

    def test_invalid_log1p_domain(self):
        rc = self.make_rc()
        preprocessing = PreprocessingConfig(strategy="Log1p", apply_length_mask=False)
        X_bad = np.array([[[-1.0, 10.0], [0.0, 20.0]]], dtype=np.float32)

        with self.assertRaisesRegex(ValueError, "Log1p"):
            td.build_scaler(X_bad, None, self.fold_dir / "scaler_bad.pkl", None, preprocessing, rc)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 17
    #   Valutazione rigorosa: artefatti mancanti con allow_artifact_rebuild=False.
    #   Risultato atteso: FileNotFoundError per scaler, split_indices e labels_map.

    def test_missing_checkpoint_artifacts(self):
        rc_eval = self.make_rc(exec_mode_train=False, allow_artifact_rebuild=False)
        missing_dir = self.root / "Results" / "missing_ckpt" / "fold0"
        missing_dir.mkdir(parents=True, exist_ok=True)
        sc = self.make_sc([self.branch_packets(unimodal=True)])

        # 1) labels_map mancante
        with self.assertRaises(FileNotFoundError):
            td.load_dataset(
                self.labels_map_path,
                missing_dir / "labels_map.json",
                sc,
                rc_eval,
            )

        # 2) scaler mancante
        X_dummy = np.ones((4, 3, 2), dtype=np.float32)
        with self.assertRaises(FileNotFoundError):
            td.build_scaler(
                X_dummy,
                None,
                missing_dir / "scaler_b_pkt.pkl",
                None,
                PreprocessingConfig(strategy="MinMax", apply_length_mask=False),
                rc_eval,
            )

        # 3) split_indices mancante
        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc, rc_eval
        )
        with self.assertRaises(FileNotFoundError):
            prep(0, missing_dir)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 18
    #   Collation di default: batch multimodale misto (packets + histograms) senza collate_fn.
    #   Risultato atteso: Pattern 'inputs, labels, *extra = batch' funzionante.

    def test_default_collation(self):
        rc = self.make_rc()
        sc = self.make_sc([
            self.branch_packets("p", unimodal=False),
            self.branch_histograms("h", unimodal=False),
        ], batch_size=4)

        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float32, sc, rc
        )
        _, (train_loader, _, _) = prep(0, self.fold_dir)

        batch = next(iter(train_loader))
        inputs, labels, *extra = batch
        lengths = extra[0] if extra else None

        self.assertIsInstance(inputs, dict)
        self.assertEqual(set(inputs.keys()), {"p", "h"})
        self.assertEqual(labels.shape[0], 4)
        self.assertIsInstance(lengths, dict)
        self.assertEqual(set(lengths.keys()), {"p"})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 19
    #   Pre-training: creazione di un DataLoader unimodale da configurazione multimodale.
    #   Risultato atteso: Saltato (selezione esplicita dei branch non ancora implementata).

    @unittest.skip("Selezione esplicita dei branch in compute_data_loaders() non ancora implementata.")
    def test_pretraining_branch_selection(self):
        pass

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 20
    #   Pre-training: condivisione degli stessi split/scaler tra pre-training e fusion training.
    #   Risultato atteso: Saltato (PreparedFoldData/prepare_fold_data() non ancora implementati).

    @unittest.skip("Separazione prepare_fold_data() e PreparedFoldData non ancora implementata.")
    def test_pretraining_shared_splits(self):
        pass

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 21
    #   Verifica su dataset calcolato a mano: filtraggio, FlowID, DatasetID,
    #   RealPackets, valori esatti del FlowPic e allineamento campione per campione nel batch.

    def test_handcrafted_oracle_and_multimodal_alignment(self):
        oracle_pickle = Path("Dataset/originals/2019/app/oracle.pickle")
        oracle_pickle.parent.mkdir(parents=True, exist_ok=True)

        # Griglia 2x2: mtu=100, bin_size=50 -> bin [0, 50) e [50, 100].
        # Flusso 0 (valido, AppA): 2 pacchetti reali -> (size=25, ts=0) in bin (0,0), (size=75, ts=100) in bin (1,1).
        f0 = np.array([
            [0.0, 25.0, 100.0, 0.0],
            [1.0, 75.0, 200.0, 100000.0],
            [-1.0, -1.0, -1.0, -1.0],
        ], dtype=np.float64)

        # Flusso 1 (scartato): solo padding.
        f1 = np.full((3, 4), -1.0, dtype=np.float64)

        # Flusso 2 (valido, AppB): 2 pacchetti reali -> entrambi in bin (0,0) e (0,1).
        f2 = np.array([
            [0.0, 10.0, 50.0, 0.0],
            [0.0, 20.0, 60.0, 50000.0],
            [-1.0, -1.0, -1.0, -1.0],
        ], dtype=np.float64)

        with oracle_pickle.open("wb") as f:
            pickle.dump([f0, f1, f2], f)
            pickle.dump(np.array(["AppA", "AppA", "AppB"]), f)

        sc = SessionConfig(
            traffic=TrafficConfig(mtu=100, bin_size=50, filters=TrafficFiltersConfig.from_defaults()),
            kfold=CrossValidationConfig(train_ratio=0.8, val_ratio=0.2, test_folds=1, test_ratio=0.33, sub_sample_ratio=1.0),
            model=ModelConfig(
                branches=(
                    self.branch_packets("p", strategy="Identity", apply_length_mask=False, unimodal=False),
                    self.branch_histograms("h", strategy="Identity", apply_length_mask=False, unimodal=False),
                ),
                joint=replace(FitConfig.from_defaults(), training=replace(TrainingConfig.from_defaults(), batch_size=2)),
                fusion=FusionConfig.from_defaults(),
            ),
        )
        rc = replace(self.make_rc(random_seed=7), launch=replace(self.make_rc().launch, dataset=str(oracle_pickle)))

        raw_inputs, y_enc, meta, class_names = td.load_dataset(self.labels_map_path, None, sc, rc)

        # Metadati esatti attesi dopo lo scarto del flusso 1.
        np.testing.assert_array_equal(meta["FlowID"].to_numpy(), np.array([0, 2]))
        np.testing.assert_array_equal(meta["DatasetID"].to_numpy(), np.array([0, 1]))
        np.testing.assert_array_equal(meta["RealPackets"].to_numpy(), np.array([2, 2]))
        self.assertEqual(meta["Label"].tolist(), ["AppA", "AppB"])
        self.assertEqual(class_names, ["AppA", "AppB"])
        np.testing.assert_array_equal(y_enc, np.array([0, 1]))

        # FlowPic attesi cella per cella.
        expected_h0 = np.array([[0.5, 0.0], [0.0, 0.5]], dtype=np.float32)
        expected_h2 = np.array([[0.5, 0.5], [0.0, 0.0]], dtype=np.float32)
        np.testing.assert_allclose(raw_inputs["histograms"][0, 0], expected_h0, atol=1e-6)
        np.testing.assert_allclose(raw_inputs["histograms"][1, 0], expected_h2, atol=1e-6)

        # Allineamento campione per campione nel MultimodalTrafficDataset.
        ds = td.MultimodalTrafficDataset(
            inputs_by_branch={"p": raw_inputs["packets"], "h": raw_inputs["histograms"]},
            y_raw=y_enc,
            metadata=meta,
            lengths_by_branch={"p": meta["RealPackets"].to_numpy(dtype=np.int64)},
            num_classes=2,
            dtype=torch.float32,
        )
        for i in range(len(ds)):
            inp, label, lens = ds[i]
            np.testing.assert_allclose(inp["p"].numpy(), raw_inputs["packets"][i], atol=1e-6)
            np.testing.assert_allclose(inp["h"].numpy(), raw_inputs["histograms"][i], atol=1e-6)
            self.assertEqual(int(label.item()), int(y_enc[i]))
            self.assertEqual(int(lens["p"].item()), 2)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 22
    #   Invarianti degli split: sub-sampling esatto, partizioni disgiunte
    #   e copertura 1x nel test set su K-fold cross-validation.

    def test_split_invariants_and_kfold_coverage(self):
        rc = self.make_rc(random_seed=99)
        sc = self.make_sc([self.branch_packets(unimodal=True)], sub_sample_ratio=0.75, test_folds=3)

        _, y_enc, meta, _ = td.load_dataset(self.labels_map_path, None, sc, rc)
        self.assertEqual(len(meta), 18)  # 75% di 24 flussi.

        folds = td.split_dataset(y_enc, sc.kfold, rc.launch.random_seed)
        self.assertEqual(len(folds), 3)

        all_test = []
        for k, (non_test, test_idx) in enumerate(folds):
            train_idx, val_idx = td.split_train_val(non_test, y_enc[non_test], sc.kfold, rc.launch.random_seed)

            s_train, s_val, s_test = set(train_idx), set(val_idx), set(test_idx)
            self.assertEqual(len(s_train), len(train_idx))
            self.assertEqual(len(s_val), len(val_idx))
            self.assertEqual(len(s_test), len(test_idx))
            self.assertTrue(s_train.isdisjoint(s_val))
            self.assertTrue(s_train.isdisjoint(s_test))
            self.assertTrue(s_val.isdisjoint(s_test))
            self.assertEqual(s_train | s_val | s_test, set(range(len(meta))))
            all_test.append(test_idx)

        # Ogni campione deve comparire nel test esattamente una volta tra i 3 fold.
        np.testing.assert_array_equal(np.sort(np.concatenate(all_test)), np.arange(len(meta)))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 23
    #   Preprocessing senza maschera: scaler con shape errata ma stesso numero di elementi.
    #   Risultato atteso: ValueError prima del reshape, per packets e histograms.

    def test_preprocessing_rejects_wrong_shape_before_reshape(self):
        class WrongShapeScaler:
            def transform(self, rows):
                return rows.reshape(2, 6)

        preprocessing = PreprocessingConfig(strategy="MinMax", apply_length_mask=False)
        for shape in ((1, 3, 4), (1, 1, 3, 4)):
            with self.subTest(shape=shape):
                X = np.arange(12, dtype=np.float32).reshape(shape)
                with self.assertRaisesRegex(ValueError, "Lo scaler deve preservare la shape"):
                    td.apply_data_preprocessing(X, WrongShapeScaler(), None, preprocessing)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 24
    #   Preprocessing con maschera: lo scaler restituisce una sola riga replicabile.
    #   Risultato atteso: ValueError prima che NumPy possa replicare la riga.

    def test_preprocessing_rejects_broadcastable_shape_with_mask(self):
        class SingleRowScaler:
            def transform(self, rows):
                return rows[:1]

        preprocessing = PreprocessingConfig(strategy="MinMax", apply_length_mask=True)
        X = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
        lengths = np.array([2, 1], dtype=np.int64)
        with self.assertRaisesRegex(ValueError, "Lo scaler deve preservare la shape"):
            td.apply_data_preprocessing(X, SingleRowScaler(), lengths, preprocessing)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 25
    #   Preprocessing con scaler che preserva la shape, con e senza maschera.
    #   Risultato atteso: shape invariata, valori trasformati e padding azzerato solo con maschera.

    def test_preprocessing_preserves_shape_and_values(self):
        class IncrementScaler:
            def transform(self, rows):
                return rows + 1

        packets = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
        histograms = packets.reshape(2, 1, 3, 2)
        lengths = np.array([2, 1], dtype=np.int64)
        masked_expected = packets + 1
        masked_expected[0, 2:] = 0
        masked_expected[1, 1:] = 0
        for label, X, lens, expected in (
            ("packets", packets, None, packets + 1),
            ("histograms", histograms, None, histograms + 1),
            ("masked_packets", packets, lengths, masked_expected),
        ):
            with self.subTest(case=label):
                preprocessing = PreprocessingConfig(strategy="MinMax", apply_length_mask=lens is not None)
                result = td.apply_data_preprocessing(X, IncrementScaler(), lens, preprocessing)
                self.assertEqual(result.shape, X.shape)
                np.testing.assert_array_equal(result, expected)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 26
    #   Cache di training: due branch con preprocessing identico riusano gli array NumPy.
    #   Risultato atteso: un preprocessing per split; array condivisi e non scrivibili prima della conversione a tensore, con batch ancora leggibili.

    def test_training_reuses_read_only_preprocessed_arrays(self):
        rc = self.make_rc()
        sc = self.make_sc([
            self.branch_packets("first", unimodal=False),
            self.branch_packets("second", unimodal=False),
        ])
        _, _, _, prep = td.prepare_data_pipeline(
            self.labels_map_path, None, torch.device("cpu"), torch.float64, sc, rc
        )
        real_dataset = td.MultimodalTrafficDataset
        split_arrays = []

        def inspect_dataset(inputs_by_branch, *args, **kwargs):
            first = inputs_by_branch["first"]
            self.assertIs(first, inputs_by_branch["second"])
            self.assertFalse(first.flags.writeable)
            with self.assertRaises(ValueError):
                first.flat[0] = 123.0
            split_arrays.append(first)
            return real_dataset(inputs_by_branch, *args, **kwargs)

        with patch.object(td, "MultimodalTrafficDataset", side_effect=inspect_dataset), patch.object(
            td, "apply_data_preprocessing", wraps=td.apply_data_preprocessing
        ) as preprocess:
            _, loaders = prep(0, self.fold_dir)

        self.assertEqual(preprocess.call_count, 3)
        self.assertEqual(len(split_arrays), 3)
        self.assertEqual(len({id(array) for array in split_arrays}), 3)
        for label, loader in zip(("train", "val", "test"), loaders):
            with self.subTest(split=label):
                inputs, _, _ = next(iter(loader))
                torch.testing.assert_close(inputs["first"], inputs["second"])

        # end

    # end class TrafficDatasetTests

#   ####################################################################    #
#   Main

if __name__ == "__main__":
    unittest.main()
