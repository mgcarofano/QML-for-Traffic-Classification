"""
	## configuration.py \n
	*di Mario Gabriele Carofano*

	---

	Questo modulo definisce le classi di configurazione dove vengono centralizzati tutti i parametri di sessione. Tali parametri contengono le impostazioni specifiche per una sessione di esecuzione del progetto. Sono presenti funzioni di salvataggio e caricamento in file JSON, in modo da poter riprodurre gli esperimenti e confrontare i risultati.
"""

#	####################################################################	#
#	Librerie

from dataclasses import dataclass, field, fields, is_dataclass, replace
from argparse import ArgumentParser, Namespace, SUPPRESS, BooleanOptionalAction
from typing import get_args, get_origin, get_type_hints

from Source.models import MODEL_REGISTRY
from Source.utils import check_positive_int

from pathlib import Path
import json
import torch

#	####################################################################	#
#	Funzioni di utilità

def _overrides(
		config_class,
		args: Namespace,
		prefix: str = "",
	) -> dict:
	"""Restituisce un dizionario con i valori degli argomenti della CLI che sovrascrivono i campi della classe di configurazione.

	Args:
		config_class: La classe di configurazione da cui estrarre i campi.
		args (Namespace): Gli argomenti della CLI passati al programma.
		prefix (str, optional): Prefisso da aggiungere ai nomi degli argomenti. Defaults to "".

	Returns:
		dict
	"""
	values = vars(args)
	overrides = {}

	for field in fields(config_class):
		if not field.init:
			continue

		argument_name = (
			f"{prefix}.{field.name}"
			if prefix
			else field.name
		)

		if argument_name in values:
			overrides[field.name] = values[argument_name]

	return overrides

	# end

def parse_args(argv= None) -> Namespace:
	"""Analizza gli argomenti della CLI. Utilizza la funzione add_fields() per aggiungere gli argomenti in base alle classi di configurazione definite.

	Args:
		argv (list, optional): Lista degli argomenti della CLI da analizzare. Defaults to None.

	Raises:
		TypeError: Se il tipo del campo non è supportato dalla CLI.
		TypeError: Se il tipo opzionale contiene più di un tipo non nullo.
		TypeError: Se il tipo di tuple non è supportato.

	Returns:
		Namespace: oggetto contenente i valori analizzati della CLI.
	"""
	parser = ArgumentParser(
		description="Configurazione degli esperimenti QML.",
		argument_default=SUPPRESS,
		allow_abbrev=False,
	)

	def add_fields(config_class, prefix: str = "") -> None:
		"""Aggiunge gli argomenti della CLI per i campi della classe di configurazione.

		Args:
			config_class: La classe di configurazione da cui estrarre i campi.
			prefix (str, optional): Prefisso da aggiungere ai nomi degli argomenti. Defaults to "".

		Raises:
			TypeError: Se il tipo del campo non è supportato dalla CLI.
			TypeError: Se il tipo opzionale contiene più di un tipo non nullo.
			TypeError: Se il tipo di tuple non è supportato.
		"""
		type_hints = get_type_hints(config_class)

		for field in fields(config_class):
			if not field.init:
				continue

			argument_name = (
				f"{prefix}.{field.name}"
				if prefix
				else field.name
			)

			value_type = type_hints[field.name]

			# Le sezioni composte vengono visitate ricorsivamente.
			if is_dataclass(value_type):
				add_fields(value_type, argument_name)
				continue

			# Gestione dei tipi opzionali: int | None, ecc.
			nullable = type(None) in get_args(value_type)

			if nullable:
				non_null_types = [
					item
					for item in get_args(value_type)
					if item is not type(None)
				]

				if len(non_null_types) != 1:
					raise TypeError(
						"Tipo CLI non supportato per "
						f"'{argument_name}': {value_type}"
					)

				value_type = non_null_types[0]

			options = {
				"dest": argument_name,
				"default": SUPPRESS,
			}

			if argument_name == "save_output":
				options["help"] = (
					"Salva gli output accessori e stampa il riepilogo CV/holdout. "
					"I checkpoint sono elaborati e salvati solo durante il training. "
					"File di configurazione e log da terminale sono sempre salvati."
				)

			# Booleani: --debug / --no-debug.
			if value_type is bool:
				parser.add_argument(
					f"--{argument_name}",
					action=BooleanOptionalAction,
					**options,
				)

			# Caso attuale: flows_to_inspect.
			elif get_origin(value_type) is tuple:
				if get_args(value_type) != (int, Ellipsis):
					raise TypeError(
						"Tipo di tuple non supportato per "
						f"'{argument_name}'."
					)

				parser.add_argument(
					f"--{argument_name}",
					type=int,
					nargs="+",
					**options,
				)

			# Tipi scalari.
			elif value_type in (str, int, float):
				converter = value_type

				if nullable:
					def optional_value(
						value,
						convert=value_type,
					):
						if value.lower() in ("none", "null"):
							return None

						return convert(value)

					converter = optional_value

				parser.add_argument(
					f"--{argument_name}",
					type=converter,
					**options,
				)

			else:
				raise TypeError(
					"Tipo CLI non supportato per "
					f"'{argument_name}': {value_type}"
				)

			# end

	# Runtime
	# Non registriamo ExecutionConfig ed EnvironmentConfig nel parser: session ID corrente, device effettivo e versioni installate devono descrivere ciò che è stato realmente rilevato, non essere metadati arbitrariamente sovrascrivibili.
	add_fields(LaunchConfig)
	add_fields(FlagsConfig)

	# Session
	add_fields(SessionConfig)

	return parser.parse_args(argv)

	# end

def find_session_config(
		source_session_id: str,
		results_dir = "Results",
	) -> Path:
	"""Trova config.json nella cartella della sessione, cercando anche nelle sottocartelle.

	Args:
		source_session_id (str): Identificatore della sessione da cercare.
		results_dir (str, optional): Directory dei risultati in cui cercare. Defaults to "Results".

	Raises:
		FileNotFoundError: Se non viene trovata alcuna configurazione per la sessione specificata.
		ValueError: Se vengono trovate più configurazioni per la stessa sessione.

	Returns:
		Path: Percorso al file config.json della sessione trovata.
	"""
	
	results_dir = Path(results_dir)

	matches = [
		path
		for path in results_dir.rglob("config.json")
		if path.parent.name == source_session_id and path.is_file()
	]

	if not matches:
		raise FileNotFoundError(f"Configurazione della sessione '{source_session_id}' non trovata in '{results_dir}'.")

	if len(matches) > 1:
		paths = "\n".join(f"  - {path}" for path in matches)
		raise ValueError(
			f"Sono state trovate più configurazioni per la sessione '{source_session_id}':\n"
			f"{paths}"
		)

	return matches[0]

	# end

def _apply_cli(config, args: Namespace, prefix: str = ""):
	"""Applica gli override della riga di comando a una configurazione già esistente, attraversandone anche le dataclass annidate. Non modifica direttamente l’oggetto sorgente, ma utilizza replace() per creare una nuova istanza aggiornata, verificandone i valori con l'implementazione di __post_init__(), se previsto.

	Args:
		config: Istanza della dataclass da aggiornare.
		args (Namespace): Risultato del parsing della CLI, contenente gli override.
		prefix (str, optional): Prefisso da utilizzare per i campi annidati. Defaults to "".

	Raises:
		TypeError: Se viene incontrata una sezione CLI non supportata.

	Returns:
		Any: La configurazione aggiornata con gli override della riga di comando.
	"""

	#	################################################################	#
	#	Raccoglie gli argomenti della CLI da sovrascrivere nella configurazione esistente.

	changes = _overrides(type(config), args, prefix)

	#	################################################################	#
	#	Visita tutti i campi della dataclass corrente.

	for field in fields(config):

		# Ignora i campi con init=False che non possono essere passati come modifiche a replace().
		if not field.init:
			continue

		# Costruisce il nome completo del campo, includendo il prefisso se presente.
		name = f"{prefix}.{field.name}" if prefix else field.name
		value = getattr(config, field.name)

		# Applica ricorsivamente gli override della CLI se il campo è una dataclass annidata.
		if is_dataclass(value):
			changes[field.name] = _apply_cli(value, args, name)

		# Se il campo non è una dataclass, verifica se ci sono override della CLI per i suoi sotto-campi.
		elif any(key.startswith(name + ".") for key in vars(args)):

			# Se il sotto-campo non è una dataclass, solleva un errore.
			# Utilizza la funzione get_type_hints() per trattare correttamente i campi con valore None.
			field_type = get_type_hints(type(config))[field.name]
			if not is_dataclass(field_type):
				raise TypeError(f"Sezione CLI non supportata: {name}")

			# Altrimenti, applica ricorsivamente gli override della CLI al sotto-campo.
			base_section = field_type.from_defaults()
			changes[field.name] = _apply_cli(base_section, args, name)

			# end if
		
		# end for

	#	################################################################	#
	#	Restituisce la configurazione aggiornata con gli override della CLI applicati.

	return replace(config, **changes)

	# end

#	####################################################################	#
#	Configurazione dei parametri di sessione.

@dataclass(frozen=True)
class DatasetConfig:
	path: str
	""" Path to the dataset file. """
	
	name: str
	""" Name of the dataset file. """
	
	n_packets: int
	""" Number of packets to consider in each flow. This is used to limit the number of packets when processing the dataset. This do not represent an actual dimension of the dataset for the input to the model. """
	
	n_features: int
	""" Number of features for each packet in the dataset. This do not represent an actual dimension of the dataset for the input to the model. """

	@classmethod
	def from_defaults(cls) -> "DatasetConfig":
		return cls(
			path= "mirage/2019",
			name= "mirage2019_LOPEZ_lopez_lopez_100P_4F_APP_xST_PAD_metadata",
			n_packets= 100,
			n_features= 4,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "DatasetConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "dataset"),
		)

	def __post_init__(self) -> None:
		object.__setattr__(self, "n_packets", check_positive_int(self.n_packets, "n_packets"))
		object.__setattr__(self, "n_features", check_positive_int(self.n_features, "n_features"))

		if not self.path:
			raise ValueError("Percorso del dataset non definito.")
		if not self.name:
			raise ValueError("Nome del dataset non definito.")

		# end

	def __repr__(self) -> str:
		return \
			f"[DATASET] Path: {self.path}/{self.name}\n" \
			f"          Limit: {self.n_packets} packets, {self.n_features} features"

		# end

	# end class

@dataclass(frozen=True)
class PreprocessingConfig:
	strategy: str
	""" Strategy for preprocessing the dataset. Default is 'MinMax'. """

	apply_length_mask: bool
	""" Whether to apply length mask during preprocessing. """

	@classmethod
	def from_defaults(cls) -> "PreprocessingConfig":
		return cls(
			strategy= "MinMax",
			apply_length_mask= True,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "PreprocessingConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "preprocessing"),
		)

	def __post_init__(self) -> None:
		if not self.strategy:
			raise ValueError("Strategia di preprocessing non definita.")

		if self.strategy not in ["MinMax", "Log1p"]:
			raise NotImplementedError(
				f"Strategia di preprocessing non supportata: {self.strategy}\n"
				"Strategie disponibili: ['MinMax', 'Log1p']."
			)

		# end

	def __repr__(self) -> str:
		return f"[PREPROCESSING] Strategy: {self.strategy} | Apply length mask? {self.apply_length_mask}"

		# end

	# end class

@dataclass(frozen=True)
class TrafficFiltersConfig:
	min_duration: int | None
	""" Minimum duration of a session in milliseconds. Sessions shorter than this will be discarded. Default is 50 if not specified. """
	
	min_packets: int | None
	""" Minimum number of packets in a session. Sessions with fewer packets will be discarded. Default is 3 if not specified. """
	
	min_dim: int | None
	""" Minimum flow dimension (payload) in bytes. Flows smaller than this will be discarded. Default is 10000 if not specified. """

	@classmethod
	def from_defaults(cls) -> "TrafficFiltersConfig":
		return cls(
			min_duration= None,
			min_packets= None,
			min_dim= None,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "TrafficFiltersConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "traffic.filters"),
		)

	def __post_init__(self) -> None:
		object.__setattr__(self, "min_duration", check_positive_int(self.min_duration, 'min_duration', allow_none=True))
		object.__setattr__(self, "min_packets", check_positive_int(self.min_packets, 'min_packets', allow_none=True))
		object.__setattr__(self, "min_dim", check_positive_int(self.min_dim, 'min_dim', allow_none=True))

		# end

	def __repr__(self) -> str:
		return f"min_duration={self.min_duration}, min_packets={self.min_packets}, min_dim={self.min_dim}"

		# end

	# end class

@dataclass(frozen=True)
class TrafficConfig:
	mtu: int
	""" Maximum Transmission Unit (Ethernet). """
	
	bin_size: int
	""" Dimension in byte of each bin on the Y-axis of the 2D histogram. Default is 10.
	This means that the Y-axis will be divided into 150 bins, each representing a range of 10 bytes. """

	filters: TrafficFiltersConfig
	""" A custom object containing the filtering criteria for traffic flows. """

	@classmethod
	def from_defaults(cls) -> "TrafficConfig":
		return cls(
			mtu= 1500,
			bin_size= 10,
			filters=TrafficFiltersConfig.from_defaults(),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "TrafficConfig":
		changes = _overrides(cls, args, "traffic")
		changes["filters"] = TrafficFiltersConfig.from_args(args)
		return replace(
			cls.from_defaults(),
			**changes,
		)

	def __post_init__(self) -> None:
		object.__setattr__(self, "mtu", check_positive_int(self.mtu, 'mtu'))
		object.__setattr__(self, "bin_size", check_positive_int(self.bin_size, 'bin_size'))

		if self.bin_size > self.mtu:
			raise ValueError("La dimensione dei bin non può essere maggiore di MTU.")

		if self.mtu % self.bin_size != 0:
			raise ValueError("La dimensione dei bin deve dividere esattamente l'MTU.")

		# end

	def __repr__(self) -> str:
		return "[TRAFFIC] " \
		       f"MTU: {self.mtu}" \
		       f" | Bin size: {self.bin_size}" \
		       f" | Filters: {self.filters} \n"

		# end

	# end class

@dataclass(frozen=True)
class CrossValidationConfig:
	train_ratio: float
	""" Proportion of the dataset not used for testing to be used for training. Default is 0.8. """
	
	val_ratio: float
	""" Proportion of the dataset not used for testing to be used for validation. Default is 0.2. """
	
	test_folds: int
	""" Number of folds for cross-validation. """
	
	test_ratio: float | None
	""" Proportion of the entire dataset to be used for testing. Default is 0.2 if not specified. """
	
	sub_sample_ratio: float
	""" Ratio of the dataset to be used for sub-sampling. For example, 0.5 means using 50% of the dataset. Default should be 1.0, meaning the entire dataset is used. """

	@classmethod
	def from_defaults(cls) -> "CrossValidationConfig":
		return cls(
			train_ratio= 0.8,
			val_ratio= 0.2,
			test_folds= 5,
			test_ratio= None,
			sub_sample_ratio= 1.0,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "CrossValidationConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "kfold"),
		)

		# end

	def __post_init__(self) -> None:
		from math import isclose

		if not 0 < self.train_ratio < 1:
			raise ValueError(f"La percentuale di campioni per il Train set ({self.train_ratio}) deve essere compresa tra 0 e 1.")

		if not 0 < self.val_ratio < 1:
			raise ValueError(f"La percentuale di campioni per il Validation set ({self.val_ratio}) deve essere compresa tra 0 e 1.")

		if not isclose(
			self.train_ratio + self.val_ratio, 1.0,
			rel_tol=0.0, abs_tol=1e-9
		):
			raise ValueError(
				"Le percentuali di campioni per Train e Validation set devono sommare a 1.\n" \
				f"Train: {self.train_ratio:.4f}, " \
				f"Val: {self.val_ratio:.4f}, " \
				f"Total: {(self.train_ratio + self.val_ratio):.4f}"
			)

		object.__setattr__(self, "test_folds", check_positive_int(self.test_folds, 'test_folds'))

		if self.test_folds == 1:
			if self.test_ratio is None or not 0 < self.test_ratio < 1:
				raise ValueError("Il valore di 'test_ratio' deve essere compreso tra 0 e 1, se specificato, quando la K-fold cross-validation è disabilitata.")

		if not 0 < self.sub_sample_ratio <= 1:
			raise ValueError("La percentuale di campioni per il sub-sampling deve essere compresa tra 0 e 1.")

		# end

	def __repr__(self) -> str:
		if self.test_folds == 1:
			test_str = f"Test ratio: {self.test_ratio}"
		else:
			test_str = f"Test folds: {self.test_folds}"

		return "[CROSS-VALIDATION] " \
			f"Sub-sample ratio: {self.sub_sample_ratio}" \
			f" | Train ratio: {self.train_ratio}" \
			f" | Val ratio: {self.val_ratio}" \
			f" | {test_str}"

		# end

	# end class

@dataclass(frozen=True)
class TrainingConfig:
	epochs: int
	""" Number of training epochs. Default is 40. """
	
	batch_size: int
	""" Size of the mini-batches used during training. Default is 50. """
	
	early_stopping: bool
	""" Whether to use early stopping during training. Default is True. """

	monitored_metric: str
	""" Name of the metric to monitor for early stopping. """
	
	patience: int
	""" Number of epochs to wait for improvement before stopping training. Default is None, meaning it will be automatically calculated based on the total number of epochs. """

	min_delta: float
	""" Minimum change in the monitored metric to qualify as an improvement. Default is 0.001. """

	@classmethod
	def from_defaults(cls, epochs = 40, patience = None) -> "TrainingConfig":

		patience = \
			patience if patience is not None \
			else max(5, epochs // 10) if epochs <= 100 else 10

		return cls(
			epochs= epochs,
			batch_size= 50,
			early_stopping= True,
			monitored_metric= "val_macrof1",
			patience= patience,
			min_delta= 0.001,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "TrainingConfig":
		changes = _overrides(cls, args, "training")

		derived_inputs = {
			name: changes[name]
			for name in ("epochs", "patience")
			if name in changes
		}

		return replace(
			cls.from_defaults(**derived_inputs),
			**changes,
		)

		# end

	def __post_init__(self) -> None:
		import numpy as np

		object.__setattr__(self, "epochs", check_positive_int(self.epochs, 'epochs'))
		object.__setattr__(self, "batch_size", check_positive_int(self.batch_size, 'batch_size'))

		object.__setattr__(self, "patience", check_positive_int(
			self.patience, 'patience',
			allow_none= not self.early_stopping,
			allow_zero= not self.early_stopping
		))

		if self.monitored_metric not in ["val_loss", "val_accuracy", "val_macrof1"]:
			raise ValueError(
				f"Metrica di valutazione non valida: {self.monitored_metric}. "
				"Opzioni disponibili: ['val_loss', 'val_accuracy', 'val_macrof1']."
			)

		if not np.isfinite(self.min_delta) or self.min_delta < 0:
			raise ValueError("La soglia di miglioramento deve essere finita e non negativa.")

		# end
	
	def __repr__(self) -> str:
		es_str = \
			f"{self.early_stopping}" \
			f" | Monitored metric: {self.monitored_metric}" \
			f" | Patience: {self.patience}" \
			f" | Min delta: {self.min_delta}" \
			if self.early_stopping else "disabled"

		return \
			f"[TRAINING] " \
			f"Epochs: {self.epochs} | Batch size: {self.batch_size}\n" \
			f"           Early stopping: {es_str}"

	# end class

@dataclass(frozen=True)
class OptimizerConfig:
	name: str
	""" Selected optimizer for training. Default is "AdamW". """
	
	learning_rate: float
	""" Learning rate for the optimizer. """
	
	weight_decay: float
	""" Weight decay coefficient; AdamW applies decoupled weight decay. """

	epsilon: float
	""" Numerical stability term for Adam, AdamW and RMSprop. """

	momentum: float
	""" Momentum factor for SGD and RMSprop. """

	beta1: float
	""" Exponential decay rate for the first moment in Adam and AdamW. """

	beta2: float
	""" Exponential decay rate for the second moment in Adam and AdamW. """

	alpha: float
	""" Smoothing coefficient for the moving average of squared gradients in RMSprop. Default is 0.99. """

	@classmethod
	def from_defaults(cls) -> "OptimizerConfig":
		return cls(
			name= "AdamW",
			learning_rate= 1e-3,
			weight_decay= 1e-4,
			epsilon= 1e-8,
			momentum= 0.9,
			beta1= 0.9, beta2= 0.999,
			alpha= 0.99
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "OptimizerConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "optimizer"),
		)

	def __post_init__(self) -> None:
		if self.name not in ['Adam', 'AdamW', 'SGD', 'RMSprop']:
			raise NotImplementedError(
				f"Tipo di optimizer non supportato: {self.name}. "
				"Optimizer disponibili: ['Adam', 'AdamW', 'SGD', 'RMSprop']."
			)

		if self.learning_rate <= 0:
			raise ValueError("Il learning rate deve essere maggiore di zero.")

		if self.weight_decay < 0:
			raise ValueError("Il weight decay non può essere negativo.")

		if self.epsilon <= 0:
			raise ValueError("Il valore di epsilon deve essere maggiore di zero.")

		if self.momentum < 0 or self.momentum > 1:
			raise ValueError("Il valore di momentum deve essere compreso tra 0 e 1 esclusi.")

		if (not 0.0 <= self.beta1 < 1.0) or (not 0.0 <= self.beta2 < 1.0):
			raise ValueError("Il valore dei parametri Beta devono essere compresi tra 0 e 1 escluso.")

		# end

	def __repr__(self) -> str:
		return f"[OPTIMIZER] {self.name} | Learning rate: {self.learning_rate}"

		# end

	# end class

@dataclass(frozen=True)
class SchedulerConfig:
	name: str
	""" Selected scheduler for the learning rate. Default is "OneCycleSched". """
	
	max_lr: float
	""" Maximum learning rate for the OneCycleLR scheduler. If None, it will be automatically calculated based on the selected learning rate. """
	
	start_factor: float
	""" Starting factor for the learning rate scheduler. """
	
	step_size: int
	""" Step size for the StepLR scheduler. """
	
	gamma: float
	""" Multiplicative factor of learning rate decay for the StepLR scheduler. """

	@classmethod
	def from_defaults(cls, learning_rate: float) -> "SchedulerConfig":
		return cls(
			name= "OneCycleSched",
			max_lr= (learning_rate * 3),
			start_factor= 0.1,
			step_size= 5,
			gamma= 0.1,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace, learning_rate: float) -> "SchedulerConfig":
		return replace(
			cls.from_defaults(learning_rate),
			**_overrides(cls, args, "scheduler"),
		)

		# end

	def __post_init__(self) -> None:
		if self.name not in ['OneCycleSched', 'LinearSched', 'StepSched', 'NoSched']:
			raise NotImplementedError(
				f"Tipo di scheduler non supportato: {self.name}. "
				"Scheduler disponibili: ['OneCycleSched', 'LinearSched', 'StepSched', 'NoSched']."
			)

		if self.name == "OneCycleSched" and self.max_lr <= 0:
			raise ValueError("Il valore di 'max_lr' deve essere positivo per OneCycleSched.")
			
		if self.start_factor <= 0 or self.start_factor > 1:
			raise ValueError("Il valore di start_factor deve essere compreso tra 0 e 1.")

		object.__setattr__(self, "step_size", check_positive_int(
			self.step_size,'step_size',
			allow_none= self.name != "StepSched",
			allow_zero= self.name != "StepSched"
		))

		if self.gamma <= 0 or self.gamma > 1:
			raise ValueError("Il valore di gamma deve essere compreso tra 0 e 1.")

		# end

	def __repr__(self) -> str:
		return f"[SCHEDULER] {self.name}"

		# end

	# end class

@dataclass(frozen=True)
class LossConfig:
	name: str
	""" Selected loss function for training. Default is "WeightedCrossEntropy". """
	
	focal_alpha: str | None
	""" Alpha parameter for the Focal Loss. Default is "class_weights". """
	
	focal_gamma: float | None
	""" Gamma parameter for the Focal Loss, typically between 1 and 5. Default is 2.0. """

	@classmethod
	def from_defaults(cls) -> "LossConfig":
		return cls(
			name= "WeightedCrossEntropy",
			focal_alpha= "class_weights",
			focal_gamma= 2.0,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "LossConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "loss"),
		)

	def __post_init__(self) -> None:
		# if self.name not in ['CrossEntropy', 'WeightedCrossEntropy', 'Focal']:
		if self.name not in ['CrossEntropy', 'WeightedCrossEntropy']:
			raise NotImplementedError(
				f"Loss {self.name} non supportata. "
				"Loss disponibili: ['CrossEntropy', 'WeightedCrossEntropy']."
			)

		# # FOCAL LOSS: disabilitata
		if self.name == "Focal":
			if self.focal_alpha is None:
				raise ValueError("Il parametro 'focal_alpha' deve essere specificato per la Focal Loss.")
			
			if self.focal_alpha not in ["class_weights", "uniform"]:
				raise NotImplementedError(
					f"Parametro focal_alpha '{self.focal_alpha}' non supportato. \n"
					"Opzioni disponibili: ['class_weights', 'uniform']."
				)
		
			if self.focal_gamma is None:
				raise ValueError("Il parametro 'focal_gamma' deve essere specificato per la Focal Loss.")
			
			if self.focal_gamma <= 0:
				raise ValueError("Il valore di focal_gamma deve essere maggiore di zero per la Focal Loss.")

		# end

	def __repr__(self) -> str:
		return f"[LOSS] {self.name}"

		# end

	# end class

@dataclass(frozen=True)
class QuantumConfig:
	simulator: str
	""" Name of the quantum simulator used by PennyLane. """
	
	n_qubits: int
	""" Number of qubits in the quantum circuit. """
	
	n_shots: int | None
	""" Number of shots for the quantum circuit execution. Default is 20 if not specified. """

	q_layers: int
	""" Represents the depth of the StronglyEntanglingLayers ansatz. Default is 3. """

	diff_method: str
	""" Differentiation method supported by QuantumBlock. """

	@classmethod
	def from_defaults(cls) -> "QuantumConfig":
		return cls(
			simulator= "default.qubit",
			n_qubits= 5,
			n_shots= None,
			q_layers= 3,
			diff_method= "backprop",
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "QuantumConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "model.quantum"),
		)

		# end

	def __post_init__(self) -> None:
		if self.simulator not in ["default.qubit"]:
			raise NotImplementedError(
				f"Simulatore {self.simulator} non supportato. "
				"Simulatori disponibili: ['default.qubit']."
			)

		object.__setattr__(self, "n_qubits", check_positive_int(self.n_qubits, 'n_qubits'))
		object.__setattr__(self, "q_layers", check_positive_int(self.q_layers, 'q_layers'))

		if self.n_shots is not None:
			raise NotImplementedError(
				"Parametro 'n_shots' non supportato. \n"
				"Utilizza n_shots=None."
			)
			# check_positive_int('n_shots', self.n_shots)

		if self.diff_method not in ("backprop", "parameter-shift"):
			raise NotImplementedError(
				f"Metodo di differenziazione '{self.diff_method}' non supportato. \n"
				"Opzioni disponibili: ['backprop', 'parameter-shift']."
			)

		if self.diff_method == "backprop" and self.n_shots is not None:
			raise ValueError(
				"Per il metodo di differenziazione 'backprop', "
				"il valore di 'n_shots' deve essere None. "
				"Utilizzare 'parameter-shift'."
			)

		# end

	def __repr__(self) -> str:
		return \
			f"[QUANTUM] Layers: {self.q_layers}" \
			f" | Simulator: {self.simulator}" \
			f" | Qubits: {self.n_qubits}" \
			f" | Shots: {self.n_shots}"

		# end

@dataclass(frozen=True)
class ModelConfig:
	name: str
	""" Selected model. Default is 'baseline'. """

	is_legacy: bool
	""" Whether to enable legacy mode for backward compatibility. """

	quantum: QuantumConfig
	""" A custom object containing the quantum configuration for the model. Whether the model uses a quantum configuration or not is determined by "is_quantum" property. """

	@classmethod
	def from_defaults(cls) -> "ModelConfig":
		return cls(
			name= "baseline",
			is_legacy= False,
			quantum= None
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "ModelConfig":
		changes = _overrides(cls, args, "model")
		changes["quantum"] = QuantumConfig.from_args(args)

		return replace(
			cls.from_defaults(),
			**changes,
		)

		# end

	@property
	def is_quantum(self) -> bool:
		return MODEL_REGISTRY[self.name].is_quantum

	def __post_init__(self) -> None:
		if self.name not in MODEL_REGISTRY:
			raise NotImplementedError(
				f"Modello '{self.name}' non supportato. "
				f"Modelli disponibili: {sorted(MODEL_REGISTRY)}"
			)

		if self.is_quantum:
			if self.quantum is None:
				raise ValueError("È richiesto un oggetto QuantumConfig per i modelli quantistici.")

			is_amplitude = getattr(MODEL_REGISTRY[self.name], "embedding", None) == "amplitude"

			if is_amplitude and self.quantum.diff_method != "backprop":
				raise NotImplementedError(
					f"Il modello '{self.name}' usa AmplitudeEmbedding con un encoder classico addestrabile. \n"
					"La combinazione con parameter-shift non è supportata. "
					"Prova a utilizzare diff_method='backprop' con n_shots=None."
				)

		# end

	def __repr__(self) -> str:
		legacy_str = "legacy" if self.is_legacy else "current"
		model_type = "quantum" if self.is_quantum else "classic"
		model_params = f"\n{self.quantum!r}" if self.is_quantum else ""

		return \
			f"[MODEL] {self.name} ({model_type}) | Mode: {legacy_str}" \
			f"{model_params}"

		# end

	# end class

#	####################################################################	#
#	Configurazione dei parametri di runtime.

@dataclass(frozen=True)
class FlagsConfig:
	debug: bool
	""" Whether to enable debug mode. """
	
	debug_cycle: bool
	""" Whether to enable debug mode inside each cycle of the execution loop in mirage_pickle_converter(). """

	is_flowpic: bool
	""" Whether to use the FlowPic dataset or the original Mirage dataset. If True, generate the FlowPic dataset from raw data using the `traffic_converter` module. """
	
	save_output: bool
	""" Whether to save optional outputs and the final CV/holdout summary. Config/log and training checkpoint artifacts remain independent of this flag. """

	@classmethod
	def from_defaults(cls) -> "FlagsConfig":
		return cls(
			debug= False,
			debug_cycle= False,
			is_flowpic= False,
			save_output= True,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "FlagsConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args),
		)

	def __repr__(self) -> str:
		return \
			f"[FLAGS] " \
			f"Print debug? {self.debug} | Print debug in traffic converter? {self.debug_cycle} \n" \
			f"        Is FlowPic? {self.is_flowpic} | Save output? {self.save_output}"
	
		# end

	# end class

@dataclass(frozen=True)
class LaunchConfig:
	source_session_id: str | None
	""" Identifier for the 'config.json' file to load. Successive evaluation will resolve checkpoint ancestry at runtime. """

	exec_mode_train: bool
	""" Whether to execute the training loop (True) or only run validation on a pre-saved model (False). """

	requested_device: str
	""" Name of the requested device for classical computation. Can be 'auto', 'cpu', 'cuda[:index]', or 'mps'. Default is 'auto'. """

	requested_dtype: str
	""" Precision for classical computation. Can be 'float32' or 'float64'. MPS requires 'float32'. """

	random_seed: int
	""" Random seed for reproducibility. """
	
	flows_to_inspect: tuple[int, ...] | None
	""" List of flows to inspect during debugging in mirage_pickle_converter(). """

	@classmethod
	def from_defaults(cls) -> "LaunchConfig":
		import time

		return cls(
			source_session_id= None,
			exec_mode_train= True,
			requested_device= "auto",
			requested_dtype= "float32",
			random_seed= int(time.time()),
			flows_to_inspect= None,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "LaunchConfig":
		changes = _overrides(cls, args)

		if changes.get("flows_to_inspect") is not None:
			changes["flows_to_inspect"] = tuple(changes["flows_to_inspect"])

		return replace(
			cls.from_defaults(),
			**changes,
		)

		# end

	def resolve_device(self) -> torch.device:
		"""Calcola il dispositivo da utilizzare, risolvendo automaticamente in base alla configurazione della macchina corrente o validando un dispositivo esplicito.

		Raises:
			RuntimeError: Se il dispositivo richiesto non è disponibile.
			NotImplementedError: Se il tipo di dispositivo richiesto non è supportato.

		Returns:
			torch.device: Il dispositivo da utilizzare per il calcolo.
		"""

		#	################################################################	#
		#	CASO SPECIALE: risoluzione automatica del dispositivo.
		#	Seleziona automaticamente il dispositivo disponibile più appropriato secondo l'ordine di preferenza: MPS, CUDA, CPU.

		if self.requested_device == "auto":
			if torch.backends.mps.is_available():
				return torch.device("mps")
			if torch.cuda.is_available():
				return torch.device("cuda", torch.cuda.current_device())
			
			return torch.device("cpu")

			# end if
		
		#	################################################################	#
		#	Validazione del dispositivo richiesto.

		device = torch.device(self.requested_device)

		if device.type == "mps":
			if not torch.backends.mps.is_available():
				raise RuntimeError("Dispositivo MPS non è disponibile sulla macchina corrente.")

		elif device.type == "cuda":
			if not torch.cuda.is_available():
				raise RuntimeError("CUDA non è disponibile sulla macchina corrente.")

			index = \
				device.index \
				if device.index is not None \
				else torch.cuda.current_device()

			count = torch.cuda.device_count()
			if not 0 <= index < count:
				raise RuntimeError(
					f"Dispositivo CUDA {index} non disponibile: "
					f"la macchina espone {count} GPU CUDA."
				)

			device = torch.device("cuda", index)

		elif device.type != "cpu":
			raise NotImplementedError(
				f"Dispositivo {self.requested_device} non supportato. \n"
				f"Dispositivi validi: ['auto', 'cpu', 'cuda[:index]', 'mps']."
			)

		return device

		# end

	def resolve_dtype(self) -> torch.dtype:
		"""Risoluzione del tipo di dato richiesto.

		Raises:
			NotImplementedError: Se il tipo di dato richiesto non è supportato.

		Returns:
			torch.dtype: Il tipo di dato da utilizzare per il calcolo.
		"""

		if self.requested_dtype == "float32":
			return torch.float32
		elif self.requested_dtype == "float64":
			return torch.float64
		else:
			raise NotImplementedError(
				f"Tipo di dato '{self.requested_dtype}' non supportato. \n"
				f"Opzioni disponibili: ['float32', 'float64']."
			)

		# end

	def __post_init__(self) -> None:
		if self.source_session_id is not None:
			if not isinstance(self.source_session_id, str) or not self.source_session_id.strip():
				raise ValueError("Il 'source_session_id' deve essere una stringa non vuota.")

		if not self.exec_mode_train and self.source_session_id is None:
			raise ValueError("La modalità di sola valutazione richiede una sessione sorgente specificata tramite 'source_session_id'.")

		if self.requested_device == "mps" and self.requested_dtype != "float32":
			raise ValueError("Il dispositivo MPS supporta solo il tipo di dato float32.")

		if self.random_seed < 0:
			raise ValueError("Il 'random_seed' non può essere negativo.")

		# end

	def __repr__(self) -> str:

		mode_str = "Training" if self.exec_mode_train else "Evaluation"
		session_id_str = f" | Esperimento sorgente: {self.source_session_id}" if self.source_session_id is not None else ""
		flows_str = f"\n[FLOWS TO INSPECT] {', '.join(map(str, self.flows_to_inspect))}" if self.flows_to_inspect is not None else ""

		return \
			"[LAUNCH] " \
			f"{mode_str}" \
			f"{session_id_str}" \
			"\n[REQUESTED] " \
			f"Device: {self.requested_device} | " \
			f"Data type: {self.requested_dtype} | " \
			f"Random seed: {self.random_seed} " \
			f"{flows_str}"
			

		# end

	# end class

@dataclass(frozen=True)
class EnvironmentConfig:
	python_version: str | None
	platform: str | None
	torch_version: str | None
	numpy_version: str | None
	pandas_version: str | None
	scipy_version: str | None
	sklearn_version: str | None
	matplotlib_version: str | None
	seaborn_version: str | None
	pennylane_version: str | None

	@classmethod
	def from_environment(cls) -> "EnvironmentConfig":
		import platform

		def _get_package_version(package_name: str) -> str | None:
			from importlib.metadata import PackageNotFoundError, version

			try:
				return version(package_name)
			except PackageNotFoundError:
				return None

			# end
		
		return cls(
			python_version=platform.python_version(),
			platform=platform.platform(),
			torch_version=_get_package_version('torch'),
			numpy_version=_get_package_version('numpy'),
			pandas_version=_get_package_version('pandas'),
			scipy_version=_get_package_version('scipy'),
			sklearn_version=_get_package_version('scikit-learn'),
			matplotlib_version=_get_package_version('matplotlib'),
			seaborn_version=_get_package_version('seaborn'),
			pennylane_version=_get_package_version('pennylane'),
		)

		# end
	
	@classmethod
	def from_args(cls) -> "EnvironmentConfig":
		raise NotImplementedError("La classe EnvironmentConfig non supporta la creazione da argomenti.")

		# end

	def __repr__(self) -> str:
		return \
			f"[ENVIRONMENT] \n" \
			f"\ttorch_version = {self.torch_version} \n" \
			f"\tnumpy_version = {self.numpy_version} \n" \
			f"\tpandas_version = {self.pandas_version} \n" \
			f"\tscipy_version = {self.scipy_version} \n" \
			f"\tsklearn_version = {self.sklearn_version} \n" \
			f"\tmatplotlib_version = {self.matplotlib_version} \n" \
			f"\tseaborn_version = {self.seaborn_version} \n" \
			f"\tpennylane_version = {self.pennylane_version}"

		# end

	# end class

#	####################################################################	#
#	Classi principali

@dataclass(frozen=True)
class SessionConfig:
	dataset: DatasetConfig
	preprocessing: PreprocessingConfig
	traffic: TrafficConfig
	kfold: CrossValidationConfig
	training: TrainingConfig
	optimizer: OptimizerConfig
	scheduler: SchedulerConfig
	loss: LossConfig
	model: ModelConfig

	@classmethod
	def from_defaults(cls) -> "SessionConfig":
		optimizer = OptimizerConfig.from_defaults()

		return cls(
			dataset=DatasetConfig.from_defaults(),
			preprocessing=PreprocessingConfig.from_defaults(),
			traffic=TrafficConfig.from_defaults(),
			kfold=CrossValidationConfig.from_defaults(),
			training=TrainingConfig.from_defaults(),
			optimizer= optimizer,

			scheduler = SchedulerConfig.from_defaults(
				learning_rate=optimizer.learning_rate,
			),

			loss=LossConfig.from_defaults(),
			model=ModelConfig.from_defaults(),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "SessionConfig":
		source_session_id = getattr(args, "source_session_id", None)

		#	-------------------------------------------------------------	#
		#	Scenario 1 (caricamento da default)
		#	Scenario 2 (caricamento da argomenti con override)

		if source_session_id is None:
			optimizer = OptimizerConfig.from_args(args)

			return cls(
				dataset=DatasetConfig.from_args(args),
				preprocessing=PreprocessingConfig.from_args(args),
				traffic=TrafficConfig.from_args(args),
				kfold=CrossValidationConfig.from_args(args),
				training=TrainingConfig.from_args(args),
				optimizer=optimizer,
				scheduler=SchedulerConfig.from_args(args, optimizer.learning_rate),
				loss=LossConfig.from_args(args),
				model=ModelConfig.from_args(args),
			)

		#	-------------------------------------------------------------	#
		#	Scenario 3 (caricamento da sessione esistente)

		elif source_session_id is not None:
			base = cls.from_json(find_session_config(source_session_id))
			return _apply_cli(base, args)

		# end

	@classmethod
	def from_json(cls, session_path) -> "SessionConfig":

		def _from_dict(session_dict) -> "SessionConfig":

			if not isinstance(session_dict, dict):
				raise ValueError("La configurazione deve essere rappresentata da un oggetto JSON.")

			required_sections = {
				"dataset", "preprocessing",
				"traffic", "kfold", "training",
				"optimizer", "scheduler", "loss", "model",
			}

			missing_sections = required_sections - session_dict.keys()
			if missing_sections:
				raise ValueError(
					"Sezioni mancanti nel file di configurazione: "
					f"{sorted(missing_sections)}"
				)

			try:

				traffic_dict = dict(session_dict["traffic"])
				traffic_filters = TrafficFiltersConfig(**traffic_dict["filters"])
				traffic = TrafficConfig(
					mtu=traffic_dict["mtu"],
					bin_size=traffic_dict["bin_size"],
					filters=traffic_filters,
				)

				model_dict = dict(session_dict["model"])
				quantum_dict = model_dict.get("quantum")
				model_dict["quantum"] = QuantumConfig(**quantum_dict) if quantum_dict is not None else None

				dataset = DatasetConfig(**session_dict["dataset"])
				preprocessing = PreprocessingConfig(**session_dict["preprocessing"])
				kfold = CrossValidationConfig(**session_dict["kfold"])
				training = TrainingConfig(**session_dict["training"])
				optimizer = OptimizerConfig(**session_dict["optimizer"])
				scheduler = SchedulerConfig(**session_dict["scheduler"])
				loss = LossConfig(**session_dict["loss"])
				model = ModelConfig(**model_dict)

			except KeyError as e:
				raise ValueError(f"Chiave mancante nel file di configurazione: {e}") from e
			except TypeError as e:
				raise ValueError(f"Struttura del file di configurazione non valida: {e}") from e

			return cls(
				dataset=dataset,
				preprocessing=preprocessing,
				traffic=traffic,
				kfold=kfold,
				training=training,
				optimizer=optimizer,
				scheduler=scheduler,
				loss=loss,
				model=model,
			)

			# end

		session_path = Path(session_path)

		if not session_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {session_path}")

		try:
			with open(session_path, "r", encoding="utf-8") as f:
				session_dict = json.load(f)
		except json.JSONDecodeError as error:
			raise ValueError(
				f"JSON non valido in '{session_path}': "
				f"riga {error.lineno}, colonna {error.colno}."
			) from error

		return _from_dict(session_dict)

		# end

	def __repr__(self) -> str:
		return \
			"[SESSION INFORMATION]\n" \
			f"{self.dataset!r}\n" \
			f"{self.preprocessing!r}\n" \
			f"{self.kfold!r}\n" \
			f"{self.training!r}\n" \
			f"{self.optimizer!r} | {self.scheduler!r} | {self.loss!r}\n" \
			f"{self.model!r}"

		# end

	# end class

@dataclass(frozen=True)
class RuntimeConfig:
	flags: FlagsConfig
	""" Configuration of the flags for the current session. """

	launch: LaunchConfig
	""" Configuration of the launch parameters for the current session. """

	environment: EnvironmentConfig = field(
		init=False,
		default_factory=EnvironmentConfig.from_environment,
	)
	""" Configuration of the environment detected for the current session. It cannot be overridden by command-line arguments or 'config.json' files. """

	@classmethod
	def from_defaults(cls) -> "RuntimeConfig":
		return cls(
			flags=FlagsConfig.from_defaults(),
			launch=LaunchConfig.from_defaults(),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "RuntimeConfig":

		runtime_types = get_type_hints(cls)
		source_session_id = getattr(args, "source_session_id", None)
		
		#	-------------------------------------------------------------	#
		#	Scenario 1 (caricamento da default)
		#	Scenario 3 (caricamento da sessione esistente)

		if source_session_id is None:
			base_config = cls.from_defaults()
		elif source_session_id is not None:
			base_config = cls.from_json(find_session_config(source_session_id))
		
		#	-------------------------------------------------------------	#
		#	Scenario 2 (caricamento da argomenti con override)
		
		changes = {}
		derived_inputs = {
			field.name: runtime_types[field.name]
			for field in fields(cls)

			# La sezione 'environment' viene automaticamente esclusa dalle sezioni aggiornabili tramite override.
			if field.init
		}

		for section_name, section_class in derived_inputs.items():
			section_overrides = _overrides(section_class, args)
			if section_overrides:
				changes[section_name] = replace(
					getattr(base_config, section_name),
					**section_overrides,
				)

		return replace(base_config, **changes)

		# end

	@classmethod
	def from_json(cls, runtime_path) -> "RuntimeConfig":

		def _from_dict(runtime_dict) -> "RuntimeConfig":

			if not isinstance(runtime_dict, dict):
				raise ValueError("La configurazione deve essere rappresentata da un oggetto JSON.")

			required_sections = {"flags", "launch"}

			missing_sections = required_sections - runtime_dict.keys()
			if missing_sections:
				raise ValueError(
					"Chiavi mancanti nel file di configurazione: "
					f"{sorted(missing_sections)}"
				)

			try:
				launch_dict = dict(runtime_dict["launch"])
				flows_to_inspect = launch_dict.get("flows_to_inspect")
				if flows_to_inspect is not None:
					launch_dict["flows_to_inspect"] = tuple(flows_to_inspect)

				flags = FlagsConfig(**runtime_dict["flags"])
				launch = LaunchConfig(**launch_dict)

			except KeyError as e:
				raise ValueError(f"Chiave mancante nel file di configurazione: {e}") from e
			except TypeError as e:
				raise ValueError(f"Struttura del file di configurazione non valida: {e}") from e

			return cls(
				flags=flags,
				launch=launch,
			)

			# end

		runtime_path = Path(runtime_path)

		if not runtime_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {runtime_path}")

		try:
			with open(runtime_path, "r", encoding="utf-8") as f:
				runtime_dict = json.load(f)
		except json.JSONDecodeError as error:
			raise ValueError(
				f"JSON non valido in '{runtime_path}': "
				f"riga {error.lineno}, colonna {error.colno}."
			) from error

		return _from_dict(runtime_dict)

		# end
	
	def __post_init__(self) -> None:
		if self.launch.flows_to_inspect is not None:
			object.__setattr__(self.flags, "debug", True)
			object.__setattr__(self.flags, "debug_cycle", True)

		# end

	def use_config_file(self) -> bool:
		return self.launch.source_session_id is not None

		# end

	def print_exec_mode(self) -> None:
		print(f"\nModalità di {'addestramento' if self.launch.exec_mode_train else 'valutazione'}.")

	def debug_print(self, message: str) -> None:
		"""Stampa un messaggio di debug se la modalità di debug è abilitata.

		Args:
			message (str): Messaggio da stampare.
		"""

		if self.flags.debug:
			print(
				"\n[DEBUG]\n"
				f"{message}"
			)

		# end

	def __repr__(self) -> str:

		env_str = f"\n{self.environment!r}" if self.flags.debug else ""

		return \
			f"[RUNTIME INFORMATION]\n" \
			f"{self.flags!r}\n" \
			f"{self.launch!r}" \
			f"{env_str}"

		# end

	# end class

@dataclass(frozen=True)
class ExecutionConfig:
	session_id: str
	""" Unique identifier for the session. """

	classical_device: str
	""" Name of the device used for classical computation. """

	classical_dtype: str
	""" Data type used for classical computation. """

	quantum_device: str
	""" Name of the device used for quantum computation. """

	quantum_dtype: str
	""" Data type used for quantum computation. """

	@classmethod
	def from_args(cls, session_id, device, dtype) -> "ExecutionConfig":

		dev_str = str(device)
		if device.type == "cuda":
			dev_str += f" ({torch.cuda.get_device_name(device)})"

		return cls(
			session_id= str(session_id),
			classical_device= dev_str,
			classical_dtype= str(dtype),
			quantum_device= "cpu",
			quantum_dtype= "torch.float64",
		)

		# end

	@classmethod
	def from_json(cls, execution_path) -> "ExecutionConfig":

		def _from_dict(execution_dict) -> "ExecutionConfig":

			required_keys = {"session_id", "classical_device", "classical_dtype"}

			missing_keys = required_keys - execution_dict.keys()
			if missing_keys:
				raise ValueError(
					"Chiavi mancanti nel file di configurazione: "
					f"{sorted(missing_keys)}"
				)

			try:
				session_id = execution_dict["session_id"]
				device = execution_dict["classical_device"]
				dtype = execution_dict["classical_dtype"]

			except KeyError as e:
				raise ValueError(f"Chiave mancante nel file di configurazione: {e}") from e
			except TypeError as e:
				raise ValueError(f"Struttura del file di configurazione non valida: {e}") from e

			return cls(
				session_id=session_id,
				classical_device=device,
				classical_dtype=dtype,
				quantum_device="cpu",
				quantum_dtype="torch.float64",
			)

			# end

		execution_path = Path(execution_path)

		if not execution_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {execution_path}")

		try:
			with execution_path.open("r", encoding="utf-8") as stream:
				root = json.load(stream)
				if not isinstance(root, dict) or not isinstance(root.get("execution"), dict):
					raise ValueError("La configurazione deve contenere un oggetto 'execution'.")
				execution_dict = root["execution"]
		except json.JSONDecodeError as error:
			raise ValueError(
				f"JSON non valido in '{execution_path}': "
				f"riga {error.lineno}, colonna {error.colno}."
			) from error
		except KeyError as e:
			raise ValueError(f"Chiave mancante nel file di configurazione: {e}") from e
		except TypeError as e:
			raise ValueError(f"Struttura del file di configurazione non valida: {e}") from e

		return _from_dict(execution_dict)

		# end

	def __post_init__(self) -> None:
		for name in ("session_id", "classical_device", "classical_dtype"):
			value = getattr(self, name)
			if not isinstance(value, str) or not value.strip():
				raise ValueError(f"Valore mancante o non valido: {name}.")

		if self.classical_dtype not in ("torch.float32", "torch.float64"):
			raise ValueError(
				f"Tipo di precisione '{self.classical_dtype}' non valido. \n"
				f"Opzioni disponibili: ['torch.float32', 'torch.float64']."
			)

		if self.classical_device.split(":")[0] == "mps" and self.classical_dtype != "torch.float32":
			raise ValueError("Il dispositivo MPS supporta solo il tipo di dato torch.float32.")

		# end

	def __repr__(self) -> str:
		return \
			"[EXECUTION INFORMATION] \n" \
			f"[ID] {self.session_id} \n" \
			f"[CLASSIC BRANCH] {self.classical_device} | {self.classical_dtype} \n" \
			f"[QUANTUM BRANCH] {self.quantum_device} | {self.quantum_dtype}"

		# end

	# end class
