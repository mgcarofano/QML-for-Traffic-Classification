"""
    ## test_models.py \n
    *di Mario Gabriele Carofano*

    ---

    Suite di test per la patch "Estensione multi-modale" applicata sul file models.py.

"""

#   ####################################################################    #
#   Librerie

import unittest
from dataclasses import replace

import torch
from torch import nn

from Source import models as m
from Source.configuration import SessionConfig

#   ####################################################################    #
#   Definizione dei test

class ModelsTests(unittest.TestCase):

    #   -----------------------------------------------------------------   #
    #   TEST 01
    #   Metadati dei modelli registrati.
    #   Risultato atteso: Ogni architettura dichiara gli input e l’encoder previsti.

    def test_registry_metadata(self):
        expected = {
            "traffic": ("cnn1d", {"packets"}),
            "baseline": ("cnn2d_lstm", {"packets", "histograms"}),
            "resnet": ("resnet", {"packets", "histograms"}),
            "ampe_fixed_probs": ("dense", {"packets", "histograms"}),
            "hybrid_ampe_fixed_probs": ("cnn2d_lstm", {"packets", "histograms"}),
            "ange_probs": ("dense", {"packets", "histograms"}),
            "hybrid_ange_probs": ("cnn2d_lstm", {"packets", "histograms"}),
        }
        self.assertEqual(m._BaseModel.supported_inputs, frozenset())
        for architecture, (encoder, inputs) in expected.items():
            with self.subTest(architecture=architecture):
                model_class = m.MODEL_REGISTRY[architecture]
                self.assertEqual(vars(model_class)["encoder_type"], encoder)
                self.assertIsInstance(vars(model_class)["supported_inputs"], frozenset)
                self.assertEqual(model_class.supported_inputs, inputs)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 02
    #   Dichiarazione assente, vuota, mutabile o con valori non ammessi per supported_inputs.
    #   Risultato atteso: TypeError per dichiarazioni mancanti o malformate; ValueError per valori sconosciuti.

    def test_invalid_supported_inputs(self):
        for fields, error in (
            ({}, TypeError),
            ({"supported_inputs": frozenset()}, TypeError),
            ({"supported_inputs": {"packets"}}, TypeError),
            ({"supported_inputs": frozenset({"unknown"})}, ValueError),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(error, "supported_inputs"):
                type("ConcreteModel", (m.TrafficCNN,), {"encoder_type": "cnn1d", **fields})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 03
    #   Dichiarazione assente, non testuale o con valore non ammesso per encoder_type.
    #   Risultato atteso: TypeError per dichiarazione mancante o non testuale; ValueError per encoder sconosciuto.

    def test_invalid_encoder_type(self):
        for fields, error in (
            ({}, TypeError),
            ({"encoder_type": 1}, TypeError),
            ({"encoder_type": "unknown"}, ValueError),
        ):
            with self.subTest(fields=fields), self.assertRaisesRegex(error, "encoder_type"):
                type("ConcreteModel", (m.TrafficCNN,), {
                    "supported_inputs": frozenset({"packets"}), **fields,
                })

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 04
    #   Definizione di una classe interna senza metadati propri.
    #   Risultato atteso: La classe con prefisso underscore viene definita senza errori.

    def test_internal_subclass_is_exempt(self):
        class _Intermediate(m._BaseModel):
            pass

        self.assertTrue(issubclass(_Intermediate, m._BaseModel))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 05
    #   Istanziazione diretta di TrafficCNN con una rappresentazione incompatibile.
    #   Risultato atteso: ValueError per histograms; packets è accettato senza passare encoder_type.

    def test_direct_constructor_checks_input_kind(self):
        with self.assertRaisesRegex(ValueError, "histograms"):
            m.TrafficCNN(8, 4, "histograms", 3)
        model = m.TrafficCNN(8, 4, "packets", 3)
        self.assertEqual((model.input_height, model.input_width, model.input_kind, model.num_classes),
                         (8, 4, "packets", 3))

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 06
    #   Costruzione di una sottoclasse quantistica con encoder valido ma non implementato.
    #   Risultato atteso: NotImplementedError con il nome della classe, prima di creare il circuito.

    def test_unimplemented_quantum_encoder(self):
        class ResNetQuantum(m._QuantumModel):
            supported_inputs = frozenset({"packets"})
            encoder_type = "resnet"

        with self.assertRaisesRegex(NotImplementedError, "ResNetQuantum"):
            ResNetQuantum(8, 4, "packets", 3, 1, 2, None, 42, "default.qubit", "backprop")

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 07
    #   Registrazione di due branch validi contenenti parametri.
    #   Risultato atteso: ModuleDict mantiene ordine e identità dei moduli e registra i parametri nello state_dict.

    def test_branch_registration(self):
        branches = {"header": nn.Linear(2, 3), "flowpic": nn.Linear(4, 3)}
        registered = m.build_branches_dict(branches)
        self.assertIsInstance(registered, nn.ModuleDict)
        self.assertEqual(list(registered), ["header", "flowpic"])
        for name, module in branches.items():
            self.assertIs(registered[name], module)
        self.assertEqual(set(registered.state_dict()), {
            "header.weight", "header.bias", "flowpic.weight", "flowpic.bias",
        })

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 08
    #   Registrazione di chiavi con punti o in collisione con ModuleDict.
    #   Risultato atteso: ValueError per il separatore e per ciascuna collisione.

    def test_invalid_branch_names(self):
        for name, message in (
            ("header.v1", "non può contenere"),
            ("training", "Collisione"),
            ("forward", "Collisione"),
            ("items", "Collisione"),
            ("state_dict", "Collisione"),
        ):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, message):
                m.build_branches_dict({name: nn.Identity()})

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 09
    #   Costruzione tramite select_model e forward unimodale per gli input classici dichiarati.
    #   Risultato atteso: Logits finiti di shape (B, C), senza modificare gli input o le lunghezze.

    def test_unimodal_classical_forward(self):
        for architecture, kinds in (
            ("traffic", ("packets",)),
            ("baseline", ("packets", "histograms")),
            ("resnet", ("packets", "histograms")),
        ):
            for kind in kinds:
                with self.subTest(architecture=architecture, kind=kind):
                    base = SessionConfig.from_defaults()
                    branch = replace(base.model.branch, architecture=architecture, input_kind=kind)
                    sc = replace(base, model=replace(base.model, branches=(branch,)))
                    model = m.select_model(3, 42, (8, 8), sc).eval()
                    self.assertIsInstance(model, m.MODEL_REGISTRY[architecture])
                    x = torch.linspace(0, 1, 128).reshape(2, 8, 8)
                    lengths = torch.tensor([5, 8]) if kind == "packets" else None
                    if kind == "histograms":
                        x = x.unsqueeze(1)
                    x_before = x.clone()
                    lengths_before = lengths.clone() if lengths is not None else None
                    with torch.no_grad():
                        logits = model(x, lengths)
                    self.assertEqual(tuple(logits.shape), (2, 3))
                    self.assertTrue(torch.isfinite(logits).all().item())
                    torch.testing.assert_close(x, x_before, rtol=0, atol=0)
                    if lengths is not None:
                        torch.testing.assert_close(lengths, lengths_before, rtol=0, atol=0)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 10
    #   Forward di TrafficCNN con uguali pacchetti validi e padding differente.
    #   Risultato atteso: I logits coincidono; entrambi gli input restano invariati.

    def test_masked_padding_invariance(self):
        model = m.TrafficCNN(8, 4, "packets", 3).eval()
        x = torch.ones(1, 8, 4)
        y = x.clone()
        y[:, 4:] = 999
        lengths = torch.tensor([4])
        x_before, y_before = x.clone(), y.clone()
        with torch.no_grad():
            torch.testing.assert_close(model(x, lengths), model(y, lengths))
        torch.testing.assert_close(x, x_before, rtol=0, atol=0)
        torch.testing.assert_close(y, y_before, rtol=0, atol=0)

        # end

    #   -----------------------------------------------------------------   #
    #   TEST 11
    #   Forward di TrafficCNN con lunghezze assenti, disallineate o fuori intervallo.
    #   Risultato atteso: ValueError relativo a lengths in tutti i casi.

    def test_invalid_packet_lengths(self):
        model = m.TrafficCNN(8, 4, "packets", 3).eval()
        x = torch.zeros(2, 8, 4)
        for lengths in (None, [5], [0, 8], [5, 9]):
            with self.subTest(lengths=lengths), self.assertRaisesRegex(ValueError, "lengths"):
                model(x, lengths)

        # end

    # end class ModelsTests

#   ####################################################################    #
#   Main

if __name__ == "__main__":
    unittest.main()
