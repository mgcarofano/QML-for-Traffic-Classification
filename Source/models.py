"""
	## models.py \n
	*di Mario Gabriele Carofano*

	---

	Questo modulo centralizza la definizione, la costruzione e la selezione dei modelli utilizzati per l'addestramento e la valutazione dei dataset di traffico di rete. Riunisce le architetture classiche e le reti quantistiche (e ibride), insieme alle funzioni di utilità per la gestione e selezione dei modelli.

	I componenti comuni sono organizzati in blocchi riutilizzabili per ridurre la duplicazione del codice e separare l'estrazione delle feature, l'elaborazione quantistica e la classificazione.

	La preparazione dei dati, la configurazione degli esperimenti e i cicli di addestramento e valutazione restano esterni al modulo. La scelta del dispositivo di calcolo, della precisione numerica e dei seed globali è demandata al codice chiamante.
"""

#	####################################################################	#
#	Librerie

import torch
import torch.nn as nn
import pennylane as qml

from typing import TYPE_CHECKING
if TYPE_CHECKING:
	from Source.configuration import SessionConfig, RuntimeConfig

#	####################################################################	#
#	Funzioni di compatibilità con checkpoint legacy

def is_legacy_checkpoint(weights) -> bool:
	"""Verifica se il checkpoint fornito utilizza layer non compatibili con il formato corrente del modello.

	Args:
		weights (dict): Dizionario dei pesi caricato da un checkpoint.

	Returns:
		bool
	"""

	legacy_prefixes = ("dense1.", "q_layer.", "dense2.", "fc.")
	return any(k.startswith(legacy_prefixes) for k in weights)

	# end

def migrate_legacy_weights(weights) -> dict:
	"""Converte uno `state_dict` legacy nel formato corrente del modello.

	Rinomina le chiavi dei layer provenienti da checkpoint precedenti alla ristrutturazione dell'architettura (`dense1`, `q_layer`, `dense2`) nelle corrispondenti chiavi attuali (`input_adapter`, `processing_block`, `classifier`) e aggiunge il parametro `processing_block.logit_scale` se assente. Se il dizionario non contiene chiavi legacy, lo restituisce invariato.

	Args:
		weights (dict): Dizionario dei pesi caricato da un checkpoint.

	Returns:
		dict: Dizionario dei pesi con le chiavi del formato corrente.
	"""

	# Mapping delle chiavi legacy ai nomi attuali dei layer.
	_LEGACY_KEY_MAP = {
		"dense1.weight":	"input_adapter.0.weight",
		"dense1.bias":		"input_adapter.0.bias",
		"q_layer.weights":	"processing_block.torch_layer.weights",
		"dense2.weight":	"classifier.weight",
		"dense2.bias":		"classifier.bias",
		"fc.weight":		"classifier.weight",
		"fc.bias":			"classifier.bias",
	}

	# Rinomina le chiavi solo se presenti (le altre restano invariate).
	migrated = {_LEGACY_KEY_MAP.get(k, k): v for k, v in weights.items()}

	return migrated

	# end

def add_missing_logit_scale(model, weights: dict, value: float = 1.0) -> dict:
	"""Aggiunge il layer 'logit_scale' se il modello lo prevede ma il checkpoint non lo contiene.

	Args:
		model: Il modello corrente.
		weights (dict): Dizionario dei pesi caricato da un checkpoint.
		value (float, optional): Valore da assegnare al layer 'logit_scale' se mancante. Default è 1.0.

	Returns:
		dict: Dizionario dei pesi aggiornato con il layer 'logit_scale' se necessario.
	"""

	key = "processing_block.logit_scale"
	state = model.state_dict()

	if key in state and key not in weights:
		weights = dict(weights)
		weights[key] = torch.tensor(float(value), dtype=state[key].dtype)

	return weights

	# end

def swap_groupnorm_to_batchnorm(model: nn.Module, weights: dict) -> list[str]:
	"""Ripristina BatchNorm2d per checkpoint legacy.

	Args:
		model (nn.Module): Il modello corrente.
		weights (dict): Dizionario dei pesi caricato da un checkpoint.

	Returns:
		list[str]: Nomi dei moduli sostituiti.
	"""

	replaced = []
	reference = next(model.parameters())

	for name, module in list(model.named_modules()):
		if isinstance(module, nn.GroupNorm) and f"{name}.running_mean" in weights:
			parent_name, _, child_name = name.rpartition(".")
			parent = model.get_submodule(parent_name) if parent_name else model

			batch_norm = nn.BatchNorm2d(module.num_channels).to(
				device=reference.device, dtype=reference.dtype
			)
			setattr(parent, child_name, batch_norm)
			replaced.append(name)

	return replaced

	# end

def select_model_legacy(
		model_name: str,
		n_features: int, n_packets: int, num_classes: int,
		n_layers: int, n_qubits: int, n_shots: int, dev_name: str,
		random_seed: int
	):
	"""Seleziona e restituisce il modello specificato.

	Args:
		model_name (str): Nome del modello da selezionare.
		n_features (int): Numero di feature per pacchetto.
		n_packets (int): Numero di pacchetti nell'input.
		num_classes (int): Numero di classi per la classificazione.
		n_layers (int): Numero di layer nel circuito quantistico (se applicabile).
		n_qubits (int): Numero di qubit nel circuito quantistico (se applicabile).
		n_shots (int): Numero di ripetizioni per il circuito quantistico (se applicabile).
		dev_name (str): Nome del dispositivo quantistico (se applicabile).
		random_seed (int): Seed per la generazione casuale (se applicabile).

	Raises:
		NotImplementedError: Se il modello specificato non è implementato.

	Returns:
		tuple: il modello selezionato.
	"""

	#   -----------------------------------------------------------------   #
	#   Modelli quantistici.

	if model_name == "ampe_fixed_probs":
		from Source.extra_models.quantum_models import AmpeDenseModel as QModel
		model = QModel(
			n_features, n_packets, num_classes,
			n_layers, n_qubits, n_shots,
			random_seed, dev_name,
		)

	elif model_name == "ange_probs":
		from Source.extra_models.quantum_models import AngeDenseModel as QModel
		model = QModel(
			n_features, n_packets, num_classes,
			n_layers, n_qubits, n_shots,
			random_seed, dev_name,
		)

	#   -----------------------------------------------------------------   #
	#   Modelli classici.

	elif model_name == "traffic":
		from Source.extra_models.classic_models import TrafficCNN as CModel
		model = CModel(n_features, n_packets, num_classes)

	elif model_name == "baseline":
		from Source.extra_models.classic_models import CNNLSTMModel as CModel
		model = CModel(n_features, n_packets, num_classes)

	#   -----------------------------------------------------------------   #
	#   Modello non riconosciuto.

	else:
		raise NotImplementedError(f"Modello non riconosciuto: {model_name}")

	#   -----------------------------------------------------------------   #
	#   Ritorno del modello selezionato.

	return model

	# end

#	####################################################################	#
#	Funzioni di utilità

@torch.no_grad()
def weight_init(m: nn.Module) -> None:
	"""Inizializzazione esplicita dei layer classici. Applica schemi di inizializzazione specifici per convoluzioni, lineari, batch norm e LSTM. La funzione non intercetta qml.qnn.TorchLayer, quindi non sovrascrive i pesi del circuito quantistico."""

	# Inizializzazione per layer convoluzionali.
	if isinstance(m, (nn.Conv1d, nn.Conv2d)):
		nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")

		if m.bias is not None:
			nn.init.zeros_(m.bias)

	# Inizializzazione per layer lineari.
	elif isinstance(m, nn.Linear):
		nonlinearity = getattr(m, "_init_nonlinearity", "linear",)

		if nonlinearity == "relu":
			nn.init.kaiming_uniform_(m.weight, mode="fan_in", nonlinearity="relu")
		else:
			nn.init.xavier_uniform_(m.weight, gain=1.0)

		if m.bias is not None:
			nn.init.zeros_(m.bias)

	# Inizializzazione per layer di normalizzazione batch.
	elif isinstance(m, nn.GroupNorm):
		if m.affine:
			nn.init.ones_(m.weight)
			nn.init.zeros_(m.bias)

	elif isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d)):
		if m.affine:
			nn.init.ones_(m.weight)
			nn.init.zeros_(m.bias)

		if m.track_running_stats:
			m.reset_running_stats()

	# Inizializzazione per layer LSTM.
	elif isinstance(m, nn.LSTM):
		for name, parameter in m.named_parameters(recurse=False):

			# La presenza di due bias separati (bias_ih, bias_hh) richiede un'inizializzazione specifica per ciascun gate: Xavier sui pesi di input, ortogonale per gate sui pesi ricorrenti.
			if name.startswith("weight_ih"):
				for gate in parameter.chunk(4, dim=0):
					nn.init.xavier_uniform_(gate)

			elif name.startswith("weight_hh"):
				for gate in parameter.chunk(4, dim=0):
					nn.init.orthogonal_(gate)

			elif name.startswith("bias"):
				nn.init.zeros_(parameter)

				# Gate order: input, forget, cell, output.
				# Only bias_ih gets +1: total forget bias is 1, not 2.
				if name.startswith("bias_ih"):
					hidden_size = m.hidden_size
					parameter[hidden_size : 2 * hidden_size].fill_(1.0)

	else:
		# Per altri tipi di layer, non viene applicata alcuna inizializzazione specifica.
		pass

	return

	# end

def check_model_compatibility(model, weights):
	"""Controlla la compatibilità tra il modello corrente e i pesi caricati da un checkpoint.

	Args:
		model (torch.nn.Module): Modello corrente.
		weights (dict): Pesi salvati del modello.

	Raises:
		RuntimeError: Se le shape dei pesi salvati non corrispondono a quelle del modello corrente.
	"""

	#	################################################################	#
	#	Inizializzazione

	from torch import Tensor

	current = model.state_dict()

	missing = sorted(current.keys() - weights.keys())
	unexpected = sorted(weights.keys() - current.keys())
	invalid = sorted(key for key in weights if not isinstance(weights[key], Tensor))

	mismatches = [
		f'{key}: atteso {tuple(current[key].shape)}, ricevuto {tuple(weights[key].shape)}'
		for key in sorted(current.keys() & weights.keys())
		if isinstance(weights[key], Tensor) and current[key].shape != weights[key].shape
	]

	#	################################################################	#
	#	Costruzione dell'elenco dei problemi di compatibilità

	problems = []

	for label, values in (
		('Chiavi mancanti', missing),
		('Chiavi inattese', unexpected),
		('Valori non tensoriali', invalid),
		('Shape diverse', mismatches)
	):
		if values:
			problems.append(f'{label}:\n  ' + '\n  '.join(values))

	if problems:
		legacy_mode_str = "legacy" if getattr(model, "is_legacy", False) else "current"
		raise RuntimeError(
			f"Errore durante il caricamento del modello: {type(model).__name__} ({legacy_mode_str}) \n"
			+ '\n'.join(problems)
		)

	# Si può ritornare senza errori se non ci sono problemi di compatibilità.
	return

	# end

def select_quantum_device(dev_name, n_qubits, random_seed):

	if dev_name == "default.qubit":
		return qml.device(dev_name, wires=n_qubits, seed=random_seed)

	elif dev_name.startswith("fake"):
		raise NotImplementedError(
			"Fake quantum devices are not yet supported. \n"
			f"Available devices are: ['default.qubit']"
		)

	elif dev_name.startswith("ibm"):
		raise NotImplementedError(
			"IBM quantum devices are not yet supported. \n"
			f"Available devices are: ['default.qubit']"
		)

	else:
		raise NotImplementedError(
			f"Quantum device '{dev_name}' is not supported. \n"
			f"Available devices are: ['default.qubit']"
		)

	# end

def mask_rows(x, lengths):
	"""Applica la maschera per gestire i padding nelle sequenze di pacchetti.

	Args:
		x (torch.Tensor): Il tensore di input da mascherare.
		lengths (torch.Tensor): Il vettore delle lunghezze effettive delle sequenze.

	Returns:
		torch.Tensor: Il tensore mascherato, con i valori di padding azzerati.
	"""

	if lengths is None:
		return x

	valid = torch.arange(x.shape[2], device=x.device)[None, :] < lengths[:, None]
	mask = valid[:, None, :, None] if x.ndim == 4 else valid[:, None, :]

	return x.masked_fill(~mask, 0.0)

	# end

def get_input_dimensions(input_shape: tuple, uses_payload: bool) -> tuple:
	"""Calcola le dimensioni di input per il modello. Gestisce anche i modelli MIMETIC, che richiedono input separati per payload e header.

	Args:
		input_shape (_type_): La shape del tensore di input, che può essere (T, F) per header o (T, F, L) per payload.
		uses_payload (_type_): Indica se il modello richiede l'input del payload (True) o solo dell'header (False).

	Raises:
		ValueError: Se la shape dell'input non corrisponde a quella prevista per il tipo di modello (payload o header).
		ValueError: Se la lunghezza del payload non è positiva, quando il modello richiede l'input del payload.

	Returns:
		tuple: Le dimensioni di input per il modello.
	"""

	if uses_payload:
		if len(input_shape) != 3:
			raise ValueError(
				"Errore nel caricamento del PAYLOAD in input: \n"
				f"Input_shape attesa (T, F, L) per PAYLOAD. \n"
				f"Ricevuto: {input_shape}."
			)
	else:
		if len(input_shape) != 2:
			raise ValueError(
				"Errore nel caricamento dell'HEADER in input: \n"
				f"Input_shape attesa (T, F) per HEADER. \n"
				f"Ricevuto: {input_shape}."
			)

		# end if

	height, width = input_shape[:2]

	if uses_payload:
		num_bytes = input_shape[2]

		if num_bytes < 1:
			raise ValueError(
				"Errore nel caricamento del PAYLOAD in input: \n"
				"La lunghezza del PAYLOAD deve essere positiva."
			)

		# end if

	return height, width, num_bytes if uses_payload else None

	# end

#	####################################################################	#
#	Definizione delle classi base per i modelli

class _BaseModel(nn.Module):
	"""Base PyTorch con validazione dei metadati comuni."""

	is_legacy : bool = False
	is_quantum : bool = False
	apply_length_mask : bool = True
	supported_inputs = frozenset({"mirage", "flowpic"})
	supported_encoders = frozenset({"dense", "cnn1d", "cnn2d_lstm", "resnet", "room_shambles"})

	def __init__(self, input_height, input_width, input_kind, num_classes, encoder_type):

		super().__init__()

		if input_kind not in self.supported_inputs:
			raise ValueError(
				f"Il modello {type(self).__name__} non supporta '{input_kind}'. \n"
				f"Input disponibili: {sorted(self.supported_inputs)}"
			)

		if encoder_type not in self.supported_encoders:
			raise ValueError(
				f"Encoder sconosciuto: {encoder_type}."
				f"Opzioni disponibili: {sorted(self.supported_encoders)}"
			)

		self.input_height = input_height
		self.input_width = input_width
		self.num_classes = num_classes
		self.input_kind = input_kind
		self.encoder_type = encoder_type

		# end

	def _prepare_input(self, x, lengths):
		"""Prepara l'input per il modello, applicando eventuale padding e mascheramento.

		Args:
			x: il dataset in input, come tensore PyTorch.
			lengths: le lunghezze reali dei flussi Mirage, necessarie per il padding corretto.

		## Raises (per tutti i tipi di dataset):
			ValueError: Se il formato del dataset in input non è valido.
			ValueError: Se il batch è vuoto o non è floating point.

		## Raises (solo per dataset di tipo Mirage):
			ValueError: Se il vettore delle lunghezze è None.
			ValueError: Se il vettore delle lunghezze non ha la shape corretta.
			ValueError: Se le lunghezze non sono comprese nell'intervallo valido.

		Returns:
			tuple: Una tupla contenente il tensore preparato e le lunghezze (None per FlowPic).
		"""

		expected = \
			(self.input_height, self.input_width) \
			if self.input_kind == "mirage" \
			else (1, self.input_height, self.input_width)

		# CHECK 1: verifica tipo e forma del dataset in input.
		if not isinstance(x, torch.Tensor) or tuple(x.shape[1:]) != expected:
			raise ValueError(
				f"Formato del dataset in input non valido. \n"
				f"Atteso: (B, {expected}), "
				f"Ricevuto: {x.shape}."
			)

		# CHECK 2: verifica che il batch non sia vuoto e che sia floating point.
		if x.shape[0] == 0 or not x.is_floating_point():
			raise ValueError(
				"Errore nel caricamento del dataset in input: \n"
				"Il batch deve essere non vuoto e floating point."
			)

		# Per dataset di tipo FlowPic, non è necessario applicare padding o mascheramento in quanto ogni istogramma contiene sia i pacchetti reali che quelli di padding.
		if self.input_kind == "flowpic":
			return x, None

		# Invece per dataset di tipo Mirage, si applica padding e mascheramento per gestire le lunghezze variabili dei flussi e migliorare l'efficienza e l'accuratezza del modello.
		elif self.input_kind == "mirage":

			# CHECK 3: verifica che il vettore delle lunghezze sia valido.
			if lengths is None:
				raise ValueError(
					"Errore nel caricamento di 'lengths': \n"
					"Il vettore delle lunghezze è richiesto per i dataset di tipo Mirage."
				)

			lengths = torch.as_tensor(lengths, device=x.device, dtype=torch.long)

			# CHECK 4: verifica la forma del vettore delle lunghezze.
			if tuple(lengths.shape) != (x.shape[0],):
				raise ValueError(
					"Errore nel caricamento di 'lengths': \n"
					f"Atteso: ({x.shape[0]},), "
					f"Ricevuto: {lengths.shape}."
				)

			# CHECK 5: verifica che le lunghezze siano comprese nell'intervallo valido.
			if torch.any((lengths < 1) | (lengths > self.input_height)):
				raise ValueError(
					"Errore nel caricamento di 'lengths': \n"
					f"Trovate lunghezze non valide. Devono essere comprese in [1,{self.input_height}]."
				)

			x = x.unsqueeze(1)
			if self.apply_length_mask:
				x = mask_rows(x, lengths)

			# mask = torch.arange(self.input_height, device=x.device)[None, :] < lengths[:, None]
			# x = x.masked_fill(~mask[:, :, None], 0.0).unsqueeze(1)

			return x, lengths

			# end if self.input_kind

		# end

	# end class

class _FeatureClassifier(_BaseModel):
	"""Un solo forward per feature -> adapter -> processing -> logits. I componenti vengono assegnati una sola volta, senza alias registrati.
	"""

	def forward(self, x, lengths=None):

		input, lengths = self._prepare_input(x, lengths)

		features = self.feature_extractor(input, lengths)
		features = self.input_adapter(features)
		features = self.processing_block(features)

		return self.classifier(features)

		# end

	# end class

#	####################################################################	#
#	Definizione di blocchi BatchNorm sicuri
#	Consente l'utilizzo di batch normalization manuale quando il batch è troppo piccolo per evitare problemi di stima della media e della varianza.

class _SafeBatchNorm1d(nn.BatchNorm1d):

	def forward(self, x):

		if self.training and x.numel() // x.shape[1] == 1:
			return nn.functional.batch_norm(
				x, self.running_mean, self.running_var,
				self.weight, self.bias, training=False,
				momentum=0.0, eps=self.eps
			)

		return super().forward(x)

		# end

	# end class

# class _SafeBatchNorm2d(nn.BatchNorm2d):

# 	def forward(self, x):

# 		if self.training and x.numel() // x.shape[1] == 1:
# 			return nn.functional.batch_norm(
# 				x, self.running_mean, self.running_var,
# 				self.weight, self.bias, training=False,
# 				momentum=0.0, eps=self.eps
# 			)

# 		return super().forward(x)

# 		# end

# 	# end class

#	####################################################################	#
#	Definizione degli estrattori di feature

class _DenseFeatureExtractor(nn.Module):

	def __init__(self, pool_size=None):
		super().__init__()

		self.pool = (
			nn.AdaptiveAvgPool2d(pool_size)
			if pool_size is not None
			else nn.Identity()
		)

		self.flatten = nn.Flatten()

		# end

	def forward(self, input, lengths=None):

		out = self.pool(input)
		out = self.flatten(out)

		return out

		# end

	# end class

class _CNNLSTMFeatureExtractor(nn.Module):
	"""Due Conv2d + LSTM + Linear, uscita (B, 100)."""

	output_dim = 100

	def __init__(self, input_height, input_width, input_kind, encoder_type):

		super().__init__()

		self.input_kind = input_kind
		self.encoder_type = encoder_type

		#	############################################################	#
		#	Convoluzione 2D simmetrica + MaxPool + LSTM + media/max pooling.

		if self.encoder_type == "cnn2d_lstm" and input_kind == "flowpic":

			# Riduce l'asse delle dimensioni pacchetto (es. da 150 a 8 bin macroscopici)
			pool_size = 8
			lstm_size = 64 * pool_size

			self.pad2d = nn.Identity()
			self.conv1 = nn.Conv2d(1, 32, kernel_size=5, padding=2, bias=False)
			self.bn1 = nn.GroupNorm(8, 32)
			self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False)
			self.bn2 = nn.GroupNorm(8, 64)
			self.pool2d = nn.MaxPool2d(kernel_size=2, stride=2)
			self.spatial_pool = nn.AdaptiveMaxPool2d((None, pool_size))
			self.dropout = nn.Dropout(0.2)
			self.lstm = nn.LSTM(lstm_size, 100, batch_first=True)
			self.fc1 = nn.Linear(100, self.output_dim)

		#	############################################################	#
		#	Convoluzione 2D + LSTM + selezione ultimo pacchetto.

		elif self.encoder_type == "cnn2d_lstm" and input_kind == "mirage":

			lstm_size = 64 * input_width

			# Using padding='same' with even kernel lengths and odd dilation may require a zero-padded copy of the input be created.
			self.pad2d = nn.ZeroPad2d((0, 1, 1, 2))

			self.conv1 = nn.Conv2d(1, 32, (4, 2), bias=True)
			self.bn1 = nn.GroupNorm(8, 32)
			self.conv2 = nn.Conv2d(32, 64, (4, 2), bias=False)
			self.bn2 = nn.GroupNorm(8, 64)
			self.pool2d = nn.Identity()
			self.spatial_pool = nn.Identity()
			self.dropout = nn.Identity()
			self.lstm = nn.LSTM(lstm_size, 100, batch_first=True)
			self.fc1 = nn.Linear(100, self.output_dim)

		#	############################################################	#
		#	Convoluzione 1D + media temporale mascherata.

		elif self.encoder_type == "cnn1d":

			self.conv1 = nn.Conv1d(input_width, 32, 5, padding=2, bias=False)
			self.bn1 = _SafeBatchNorm1d(32)
			self.conv2 = nn.Conv1d(32, 64, 3, padding=1, bias=False)
			self.bn2 = _SafeBatchNorm1d(64)
			self.fc1 = nn.Linear(64, self.output_dim)

		#	############################################################	#

		self.relu = nn.ReLU()

		# Evita di applicare Kaiming anche al classificatore finale e alle proiezioni verso gli embedding.
		self.fc1._init_nonlinearity = "relu"

		# end

	def forward(self, input, lengths=None):

		#	############################################################	#
		#	Inizializzazione.

		# Trasformazione dell'input in base al tipo di input e al numero di dimensioni (1D o 2D).
		if self.encoder_type == "cnn1d":
			out = input[:, 0].transpose(1, 2)
		elif self.input_kind == "flowpic":
			out = input.transpose(-1, -2).contiguous()
		else:
			out = input

		#	############################################################	#
		#	Esecuzione del forward pass.

		for conv, bn in ((self.conv1, self.bn1), (self.conv2, self.bn2)):

			# Applica il padding solo per convoluzioni 2D.
			if self.encoder_type == "cnn2d_lstm":
				out = self.pad2d(out)

			out = conv(out)
			out = bn(out)
			out = self.relu(out)

			# Applica il pooling solo per dataset 2D.
			if self.encoder_type == "cnn2d_lstm":
				out = self.pool2d(out)

			# Dopo l'esecuzione di ogni blocco convoluzionale, applica la maschera per azzerare i valori di padding.
			# if mask is not None:
			# 	out = out.masked_fill(~mask, 0.0)
			out = mask_rows(out, lengths)

			# end for conv, bn

		# Esecuzione del blocco LSTM per convoluzioni 2D o aggregazione per convoluzioni 1D.
		if self.encoder_type == "cnn2d_lstm":
			out = self.spatial_pool(out)
			out = out.permute(0, 2, 1, 3).flatten(start_dim=2)

			# Se è disponibile il vettore delle lunghezze, taglia l'output alla lunghezza effettiva di ciascuna sequenza.
			# Migliora l'efficienza evitando di considerare i pacchetti di padding per la classificazione finale.
			# if lengths is not None:
			# 	packed = nn.utils.rnn.pack_padded_sequence(
			# 		out, lengths.to(device="cpu", dtype=torch.long),
			# 		batch_first=True,
			# 		enforce_sorted=False
			# 	)

			# 	# L'elaborazione con LSTM restituisce l'ultimo hidden state per ciascuna sequenza.
			# 	# Contiene per ogni sequenza, lo stato nascosto dopo l'ultimo timestep valido, senza elaborare i timestep di padding.
			# 	_, (h_n, _) = self.lstm(packed)
			# 	out = h_n[-1]
			if lengths is not None:
				out, _ = self.lstm(out)
				batch_indices = torch.arange(out.size(0), device=out.device)
				out = out[batch_indices, lengths - 1]

			else:
				# Per FlowPic (lengths=None), aggrega l'intera sequenza.
				out, _ = self.lstm(out)

				# Combina il picco massimo di attivazione nel tempo con la media globale.
				out = 0.5 * (out.mean(dim=1) + out.amax(dim=1))

				# end if lengths
			
			out = self.dropout(out)

		else:
			out = out.sum(dim=-1) / lengths.to(out.dtype).unsqueeze(1)

			# end if encoder_type

		out = self.relu(self.fc1(out))

		return out

		# end

	# end class

class _ResidualBlock2D(nn.Module):
	"""Due Conv2D 3x3 + ReLU. Utilizza una shortcut 1x1 se cambia la shape dell'input."""

	def __init__(self, in_channels, out_channels, stride=1):

		super().__init__()

		self.stride = stride

		self.conv1 = nn.Conv2d(in_channels, out_channels, 3, stride=stride, padding=1, bias=False)
		self.norm1 = nn.GroupNorm(8, out_channels)
		self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False)
		self.norm2 = nn.GroupNorm(8, out_channels)

		self.shortcut = (
			nn.Identity() if stride == 1 and in_channels == out_channels
			else nn.Sequential(
				nn.Conv2d(in_channels, out_channels, 1, stride=stride, bias=False),
				nn.GroupNorm(8, out_channels)
			)
		)

		self.relu = nn.ReLU()

		# end

	def forward(self, x, lengths=None):

		next_lengths = (lengths + self.stride - 1) // self.stride if lengths is not None else None

		out = self.conv1(x)
		out = self.norm1(out)
		out = self.relu(out)
		out = mask_rows(out, next_lengths)

		out = self.conv2(out)
		out = self.norm2(out)
		out = self.relu(out + self.shortcut(x))
		out = mask_rows(out, next_lengths)

		return out, next_lengths

		# end

	# end class

class _ResNetFeatureExtractor(nn.Module):
	"""ResNet18 adattata: un canale, stem 3x3/s1, no maxpool, GroupNorm."""

	output_dim = 512

	def __init__(self):
		super().__init__()

		self.stem = nn.Sequential(
			nn.Conv2d(1, 64, 3, padding=1, bias=False),
			nn.GroupNorm(8, 64), nn.ReLU()
		)

		blocks = []
		current = 64
		for stage, channels in enumerate((64, 128, 256, 512)):
			for block_index in range(2):

				is_first_block = stage > 0 and block_index == 0
				stride = 2 if is_first_block else 1

				blocks.append(_ResidualBlock2D(current, channels, stride))
				current = channels

				# end for

		self.blocks = nn.ModuleList(blocks)
		self.pool = nn.AdaptiveAvgPool2d((1, 1))

		# end

	def forward(self, input, lengths=None):

		out = self.stem(input)
		out = mask_rows(out, lengths)

		for block in self.blocks:
			out, lengths = block(out, lengths)

		if lengths is None:
			return self.pool(out).flatten(start_dim=1)

		# Media solo sulle righe valide e su tutta la larghezza finale.
		spatial_width = out.shape[3]
		out = out.sum(dim=(2, 3))
		valid_counts = lengths.to(out.dtype) * spatial_width
		return out / valid_counts[:, None]

		# end

	# end class

#	####################################################################	#
#	Definizione del blocco di elaborazione quantistico

class QuantumBlock(nn.Module):
	"""Il blocco codifica un vettore classico in uno stato quantistico, applica un ansatz parametrico e restituisce le probabilità di misura sulla base computazionale, riscalate da un fattore apprendibile.

	## Struttura:
	x -> Embedding(x) -> StronglyEntanglingLayers(weights) -> probs -> probs * logit_scale
	"""

	def __init__(
			self, embedding, diff_method,
			q_layers, n_qubits, n_shots,
			random_seed, dev_name
		):

		#	############################################################	#
		#	Inizializzazione degli attributi di classe.

		super().__init__()

		if embedding not in ['amplitude', 'angle']:
			raise ValueError("Il tipo di embedding deve essere 'amplitude' o 'angle'.")
		self.embedding = embedding

		# Controllo già eseguito in configuration.py
		self.diff_method = diff_method

		self.q_layers = q_layers
		self.n_qubits = n_qubits
		self.n_shots = n_shots

		self.input_dim = 2 ** self.n_qubits if embedding == 'amplitude' else self.n_qubits
		self.output_dim = 2 ** self.n_qubits

		# Fattore di scala apprendibile applicato alle probabilità in uscita dal circuito.
		self.logit_scale = nn.Parameter(torch.tensor(float(self.output_dim)))

		#	############################################################	#
		#	Definizione del QNode.

		q_dev = select_quantum_device(dev_name, self.n_qubits, random_seed)
		wires = tuple(range(self.n_qubits))

		@qml.qnode(q_dev, interface='torch', diff_method=self.diff_method)
		def qnode(inputs, weights):

			# Feature map
			if embedding == 'amplitude':
				qml.AmplitudeEmbedding(inputs, wires=wires, normalize=True, pad_with=0.0)
			else:
				qml.AngleEmbedding(inputs, wires=wires, rotation='X')

			# Ansatz (circuito parametrico)
			qml.StronglyEntanglingLayers(weights, wires=wires)

			# Measurement process
			return qml.probs(wires=wires)

			# end

		#	############################################################	#
		#	Definizione del circuito quantistico.

		self.qnode = qnode

		if dev_name.startswith("fake"):
			self.qnode = qml.set_shots(self.qnode, shots=self.n_shots)
		if diff_method == 'parameter-shift':
			self.qnode = qml.transforms.broadcast_expand(self.qnode)

		weight_shapes = {'weights': qml.StronglyEntanglingLayers.shape(
			n_layers=self.q_layers, n_wires=self.n_qubits
		)}

		self.torch_layer = qml.qnn.TorchLayer(self.qnode, weight_shapes)

		# end

	def extra_repr(self) -> str:

		def _format_op(op):
			args = []
			for p in getattr(op, "parameters", []):
				if hasattr(p, "shape"):
					args.append(f"shape={tuple(p.shape)}")
				else:
					args.append(repr(p))

			wires = list(op.wires)
			args.append(f"wires={wires}")

			# Aggiunge eventuali iperparametri (es. rotation='X' in AngleEmbedding)
			for k, v in getattr(op, "hyperparameters", {}).items():
				if k != "wires":
					args.append(f"{k}='{v}'" if isinstance(v, str) else f"{k}={v}")

			join_str = ', \n    '
			return f"{op.name}(" \
				"\n    " \
				f"{join_str.join(args)}" \
				"\n  )"

			# end

		# 1. Recupero parametri registrati in PyTorch (weight_shapes)
		shapes = {name: tuple(p.shape) for name, p in self.torch_layer.named_parameters()}

		# 2. Ispezione dinamica del QNode tramite QuantumTape
		dev = self.qnode.device

		# Costruisce il tape usando dummy tensor per ispezionare il circuito reale
		dummy_inputs = torch.full(
			(self.input_dim,),
			self.input_dim ** -0.5,
			dtype=self.logit_scale.dtype,
			device=self.logit_scale.device,
		)
		dummy_weights = {
			k: torch.zeros_like(p)
			for k, p in self.torch_layer.named_parameters()
		}

		try:
			tape = self.qnode.construct((dummy_inputs,), dummy_weights)
		except Exception as e:
			return f"<repr non disponibile: {e}>"

		# Estrae la feature map (prima operazione) e l'ansatz (operazioni successive)
		ops = tape.operations
		feature_map_str = _format_op(ops[0]) if ops else "None"
		ansatz_ops = [_format_op(op) for op in ops[1:]]
		ansatz_str = ", ".join(ansatz_ops) if ansatz_ops else "None"

		# Estrae il processo di misurazione
		meas_str = ", ".join(repr(m) for m in tape.measurements)

		dev_name = dev.short_name if hasattr(dev, "short_name") else getattr(dev, "name", str(dev))
		shots = tape.shots
		diff_method = getattr(self.qnode, "diff_method", self.diff_method)

		return (
			f"device='{dev_name}', "
			f"diff_method='{diff_method}', "
			f"shots={shots}, \n"
			f"  feature_map={feature_map_str}, \n"
			f"  ansatz={ansatz_str}, \n"
			f"  measurement={meas_str}, \n"
			f"  weight_shapes={shapes}"
		)

		# end

	def forward(self, x):
		if x.ndim != 2 or x.shape[-1] != self.input_dim:
			raise ValueError(
				"Errore in QuantumBlock: \n"
				f"Atteso: (B,{self.input_dim}) "
				f"Ricevuto: {tuple(x.shape)}."
			)

		output_device, output_dtype = x.device, x.dtype

		parameter = next(self.torch_layer.parameters())
		logit_scale_configuration = (self.logit_scale.device, self.logit_scale.dtype)
		quantum_layer_configuration = (parameter.device, parameter.dtype)

		if logit_scale_configuration != quantum_layer_configuration:
			raise RuntimeError(
				"Errore in QuantumBlock: \n"
				"Fattore di scala (logit_scale) e circuito quantistico (TorchLayer) non sono compatibili. \n"
				f"Logit scale: {logit_scale_configuration}, Quantum layer: {quantum_layer_configuration}"
			)

		# Sposta l'input sullo stesso device e dtype del circuito quantistico.
		x = x.to(device=parameter.device)
		x = x.to(dtype=parameter.dtype)

		# Con AmplitudeEmbedding, utilizzare la Sigmoid potrebbe causare underflow o divisioni per zero.
		# Per ovviare a questo problema, si applica una soglia inferiore pari all'epsilon macchina del dtype (the difference between 1.0 and the next smallest representable float larger than 1.0).
		if self.embedding == "amplitude":
			min_positive_val = torch.finfo(output_dtype).eps
			x = x.clamp_min(min_positive_val)

		# Dato che le probabilità di uscita dal blocco quantistico sommano a 1 (media 1 / 2^n_qubits), senza riscalamento il classificatore lineare successivo riceve ingressi molto piccoli e i logit iniziali restano quasi uguali tra le classi.
		# Per ovviare a questo problema, moltiplichiamo le probabilità di uscita per un fattore di scala apprendibile (logit_scale), cioè che può poi essere adattato dall'ottimizzatore.
		out = self.torch_layer(x)
		out = out.to(device=parameter.device, dtype=parameter.dtype)
		out = out * self.logit_scale

		# Questa conversione finale garantisce che l'output abbia lo stesso device e dtype dell'input originale.
		out = out.to(dtype=output_dtype)
		out = out.to(device=output_device)

		return out

	# end class

class AngleActivation(nn.Module):
	"""Map classical features to angles in (-pi, pi)."""

	def forward(self, x):
		from math import pi

		return pi * torch.tanh(x)

		# end

	# end class

#	####################################################################	#
#	Definizione dei modelli classici

class TrafficCNN(_FeatureClassifier):
	"""Baseline CNN1D. Supporta solo dataset di tipo Mirage."""

	supported_inputs = frozenset({"mirage"})

	def __init__(self, input_height, input_width, input_kind, num_classes):

		super().__init__(input_height, input_width, input_kind, num_classes, encoder_type="cnn1d")

		self.feature_extractor = _CNNLSTMFeatureExtractor(
			self.input_height, self.input_width,
			self.input_kind, self.encoder_type
		)

		self.input_adapter = nn.Identity()
		self.processing_block = nn.Identity()
		self.classifier = nn.Linear(
			self.feature_extractor.output_dim,
			self.num_classes
		)

		# end

	# end class

class CNNLSTMModel(_FeatureClassifier):
	"""Baseline CNN2D. Funziona sia per dataset di tipo Mirage sia per dataset di tipo FlowPic."""

	def __init__(self, input_height, input_width, input_kind, num_classes):

		super().__init__(input_height, input_width, input_kind, num_classes, encoder_type="cnn2d_lstm")

		self.feature_extractor = _CNNLSTMFeatureExtractor(
			self.input_height, self.input_width,
			self.input_kind, self.encoder_type
		)

		self.input_adapter = nn.Identity()
		self.processing_block = nn.Identity()
		self.classifier = nn.Linear(
			self.feature_extractor.output_dim,
			self.num_classes
		)

		# end

	# end class

class ResNetModel(_FeatureClassifier):
	""" Classificatore per traffico di rete basato su backbone ResNet + Linear."""

	def __init__(self, input_height, input_width, input_kind, num_classes):

		super().__init__(input_height, input_width, input_kind, num_classes, encoder_type="resnet")

		self.feature_extractor = _ResNetFeatureExtractor()
		self.input_adapter = nn.Identity()
		self.processing_block = nn.Identity()
		self.classifier = nn.Linear(
			self.feature_extractor.output_dim,
			self.num_classes
		)

		# end

	# end class

#	####################################################################	#
#	Definizione dei modelli quantistici

class _QuantumModel(_FeatureClassifier):
	"""Encoder classico -> proiezione -> QNN -> classificatore classico."""

	is_quantum : bool = True
	embedding: str

	def __init__(self, input_height, input_width, input_kind, num_classes,
			q_layers, n_qubits, n_shots,
			random_seed, dev_name, diff_method,
		):

		super().__init__(input_height, input_width, input_kind, num_classes, self.encoder_type)

		if self.encoder_type == "dense":
			pool_size = getattr(self, "flowpic_pool_size", None) if self.input_kind == "flowpic" else None
			self.feature_extractor = _DenseFeatureExtractor(pool_size=pool_size)

			feature_dim = \
				pool_size[0] * pool_size[1] \
				if pool_size is not None \
				else self.input_height * self.input_width

		elif self.encoder_type == "cnn1d":
			pass

		elif self.encoder_type == "cnn2d_lstm":
			self.feature_extractor = _CNNLSTMFeatureExtractor(
				self.input_height, self.input_width,
				self.input_kind, self.encoder_type
			)

			feature_dim = self.feature_extractor.output_dim

		block = QuantumBlock(
			self.embedding,
			diff_method, q_layers, n_qubits,
			n_shots, random_seed, dev_name
		)

		self.input_adapter = nn.Sequential(
			nn.Linear(feature_dim, block.input_dim),
			self.input_activation()
		)

		self.processing_block = block

		self.classifier = nn.Linear(block.output_dim, self.num_classes)

		# end
	
	@property
	def qnode(self):
		return self.processing_block.qnode

		# end
	
	@property
	def torch_layer(self):
		return self.processing_block.torch_layer

		# end

	# end class

class AmpeDenseModel(_QuantumModel):
	"""Flatten -> Linear -> Sigmoid -> Amplitude/QNN/probs -> Linear."""

	embedding = "amplitude"
	encoder_type = "dense"
	input_activation = nn.Sigmoid

	# end class

class AmpeCNNLSTMModel(_QuantumModel):
	"""CNNLSTM -> Linear -> Sigmoid -> Amplitude/QNN/probs -> Linear."""

	embedding = "amplitude"
	encoder_type = "cnn2d_lstm"
	input_activation = nn.Sigmoid

	# end class

class AngeDenseModel(_QuantumModel):
	"""Flatten -> Linear -> pi*tanh -> Angle(X)/QNN/probs -> Linear."""

	embedding = "angle"
	encoder_type = "dense"
	input_activation = AngleActivation
	flowpic_pool_size = None

	# end class

class AngeCNNLSTMModel(_QuantumModel):
	"""CNNLSTM -> Linear -> pi*tanh -> Angle(X)/QNN/probs -> Linear."""

	embedding = "angle"
	encoder_type = "cnn2d_lstm"
	input_activation = AngleActivation

	# end class

#	####################################################################	#
#	Selezione dinamica del modello

from Source.extra_models.mimetic_models import \
	MIMETICPayloadModel, \
	MIMETICHeaderModel, \
	MIMETICModel

MODEL_REGISTRY = {
	"traffic": TrafficCNN,
	"baseline": CNNLSTMModel,
	"resnet": ResNetModel,
	"ampe_fixed_probs": AmpeDenseModel,
	"hybrid_ampe_fixed_probs": AmpeCNNLSTMModel,
	"ange_probs": AngeDenseModel,
	"hybrid_ange_probs": AngeCNNLSTMModel,
	"mimetic_payload": MIMETICPayloadModel,
	"mimetic_header": MIMETICHeaderModel,
	"mimetic": MIMETICModel,
}

def select_model(
		num_classes: int,
		random_seed: int,
		input_shape: tuple,
		sc: "SessionConfig",
		rc: "RuntimeConfig",
	) -> nn.Module:
	"""Seleziona e restituisce il modello specificato.

	Args:
		num_classes (int): Numero di classi per la classificazione.
		random_seed (int): Il seme casuale da utilizzare per la riproducibilità.
		input_shape (tuple): La forma dell'input del modello (height, width).
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Raises:
		NotImplementedError: Se il modello specificato non è supportato.

	Returns:
		nn.Module: Il modello selezionato.
	"""

	try:
		model_class : _BaseModel = MODEL_REGISTRY[sc.model.name]
	except KeyError as exc:
		raise NotImplementedError(
			f'Modello {sc.model.name} non supportato.\n'
			f'Modelli disponibili: {", ".join(tuple(MODEL_REGISTRY))}.') from exc

	height, width, num_bytes = get_input_dimensions(
		input_shape,
		uses_payload= model_class in (MIMETICModel, MIMETICPayloadModel)
	)
	
	params = dict(
		input_height= height,
		input_width= width,
		num_classes= num_classes,
		input_kind= sc.model.input_kind,
	)

	if num_bytes is not None:
		params["num_bytes"] = num_bytes

	if model_class.is_quantum:
		params.update(
			random_seed= random_seed,
			n_qubits= sc.model.quantum.n_qubits,
			q_layers= sc.model.quantum.q_layers,
			n_shots= sc.model.quantum.n_shots,
			dev_name= sc.model.quantum.simulator,
			diff_method= sc.model.quantum.diff_method,
		)

	return model_class(**params)

	# end
