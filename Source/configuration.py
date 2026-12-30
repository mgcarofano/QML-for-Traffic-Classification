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
from Source.utils import check_positive_int, check_option, format_block
from Source.constants import (
    AVAILABLE_CLASSICAL_DTYPES,
    AVAILABLE_DIFF_METHODS,
    AVAILABLE_FEATURE_NORMALIZATIONS,
    AVAILABLE_FOCAL_ALPHAS,
    AVAILABLE_FUSION_STRATEGIES,
    AVAILABLE_INPUT_KINDS,
    AVAILABLE_LOSSES,
    AVAILABLE_MONITORED_METRICS,
    AVAILABLE_OPTIMIZERS,
    AVAILABLE_PREPROCESSING_STRATEGIES,
    AVAILABLE_QUANTUM_SIMULATORS,
    AVAILABLE_SCHEDULERS,
)

from math import isclose
import numpy as np
import torch

from pathlib import Path
import json
import keyword
import platform
import time
import re

#	####################################################################	#
#	Funzioni di utilità per la lettura da CLI.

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

			# Gestione dei tipi opzionali: int | None, QuantumConfig | None, ecc.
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

			# Le sezioni composte (anche opzionali) vengono visitate ricorsivamente.
			if is_dataclass(value_type):
				# I sotto-campi della sezione 'fit' usano direttamente 'model.training.*', ecc.
				next_prefix = prefix if field.name == "fit" else argument_name
				add_fields(value_type, next_prefix)
				continue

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

				# Gestione dei tipi opzionali: int | None, ecc.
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

	#	----------------------------------------------------------------	#
	#	Opzioni del parser da mantenere accessibili da terminale.

	# Opzioni CLI per RuntimeConfig
	# Non registriamo ExecutionConfig ed EnvironmentConfig nel parser: session ID corrente, device effettivo e versioni installate devono descrivere ciò che è stato realmente rilevato, non essere metadati arbitrariamente sovrascrivibili.
	add_fields(LaunchConfig)
	add_fields(FlagsConfig)

	# Opzioni CLI per SessionConfig
	# La ricorsione di add_fields() sa scendere in una dataclass, ma non sa trasformare tuple[BranchConfig, ...] in opzioni CLI. Per questo si registrano le sezioni separatamente. La ricorsione su SessionConfig e ModelConfig rimane, ma parte da radici scelte esplicitamente.
	# In questo modo, inoltre, per descrivere i singoli branch si può usare solo la struttura del JSON, non una famiglia di flag generati automaticamente per ciascun branch.
	add_fields(TrafficConfig, "traffic")
	add_fields(CrossValidationConfig, "kfold")
	add_fields(BranchConfig, "model")

	return parser.parse_args(argv)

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

		#	------------------------------------------------------------	#
		#	Gestione della sezione 'quantum'.

		if isinstance(config, BranchConfig) and field.name == "quantum":
			target_arch = changes.get("architecture", config.architecture)
			model_class = (
				MODEL_REGISTRY.get(target_arch)
				if isinstance(target_arch, str)
				else None
			)

			if model_class is not None:

				# Se l’architettura finale è classica, scarta la configurazione quantistica ereditata e ignora gli override quantistici da CLI.
				if not model_class.is_quantum:
					changes[field.name] = None

				# Se l’architettura finale è quantistica, il blocco conserva la configurazione JSON già caricata oppure parte dai default, poi applica soltanto i flag presenti.
				else:
					changes[field.name] = _apply_cli(
						value if value is not None else QuantumConfig.from_defaults(),
						args, name
					)

			# Si evita che il ramo generico elabori di nuovo 'quantum'.
			continue

		#	------------------------------------------------------------	#
		#	Gestione della sezione 'scheduler' (opzionale in FitConfig).

		if isinstance(config, FitConfig) and field.name == "scheduler":
			has_scheduler = any(key.startswith(name + ".") for key in vars(args))

			if has_scheduler:
				target_opt = changes.get("optimizer", config.optimizer)
				base_sched = (
					value
					if value is not None
					else SchedulerConfig.from_defaults(target_opt.learning_rate)
				)

				changes[field.name] = _apply_cli(base_sched, args, name)

			continue

		#	------------------------------------------------------------	#
		#	Ricorsione per dataclass annidate.

		if is_dataclass(value):
			# I sotto-campi della sezione 'fit' usano direttamente 'model.training.*', ecc.
			next_prefix = prefix if isinstance(config, BranchConfig) and field.name == "fit" else name
			changes[field.name] = _apply_cli(value, args, next_prefix)

		#	------------------------------------------------------------	#
		#	Applicazione degli override per campi non-dataclass.
		#	Verifica se ci sono override della CLI per i suoi sotto-campi.

		elif any(key.startswith(name + ".") for key in vars(args)):

			# Utilizza la funzione get_type_hints() per estrarre il tipo di dato corretto dei campi (int, str, None, ...) e gestire anche il tipo dataclass da annotazioni opzionali (es. FusionConfig | None).
			field_type = get_type_hints(type(config))[field.name]
			non_null = [t for t in get_args(field_type) if t is not type(None)]
			target_type = non_null[0] if len(non_null) == 1 else field_type

			# Se il sotto-campo non è una dataclass, solleva un errore.
			if not is_dataclass(target_type):
				raise TypeError(f"Sezione CLI non supportata: {name}")

			# Altrimenti, applica ricorsivamente gli override della CLI al sotto-campo.
			base_section = target_type.from_defaults()
			changes[field.name] = _apply_cli(base_section, args, name)

			# end if

		# end for

	#	################################################################	#
	#	Restituisce la configurazione aggiornata con gli override della CLI applicati.

	return replace(config, **changes)

	# end

#	####################################################################	#
#	Funzioni di utilità per la validazione e costruzione da JSON.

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

def _validate_config_source(
		source_session_id: str | None = None,
		requested_config: str = "",
		check_mutual_exclusion: bool = True,
	) -> None:
	"""Valida i campi 'source_session_id' e 'requested_config' e la loro mutua esclusività.

	Args:
		source_session_id (str | None, optional): Identificatore della sessione sorgente. Defaults to None.
		requested_config (str, optional): Percorso al file JSON di configurazione ("" se assente). Defaults to "".
		check_mutual_exclusion (bool, optional): Se True, impedisce che entrambi i parametri siano valorizzati contemporaneamente. Defaults to True.

	Raises:
		ValueError: Se i parametri sono mutuamente esclusivi o contengono valori non validi/vuoti.
	"""

	if not isinstance(requested_config, str) or (requested_config and not requested_config.strip()):
		raise ValueError(
			"Errore sul parametro 'requested_config'. \n"
			"Percorso non valido: atteso stringa vuota '' o percorso non vuoto."
		)

	if source_session_id is not None:
		if not isinstance(source_session_id, str) or not source_session_id.strip():
			raise ValueError(
				"Errore sul parametro 'source_session_id'. \n"
				"Stringa non valida."
			)

	if check_mutual_exclusion and requested_config and source_session_id is not None:
		raise ValueError(
			"I parametri 'requested_config' e 'source_session_id' sono mutuamente esclusivi."
		)

	# end

def _instantiate(config_class, data: dict, section_name: str):
	"""Istanzia una dataclass da un dizionario JSON intercettando solo errori di struttura."""

	try:
		return config_class(**data)
	except TypeError as e:
		raise ValueError(
			f"Struttura non valida nella sezione '{section_name}': {e}"
		) from e

	# end

def _apply_overrides(defaults, overrides: dict, section_name: str):
	"""Applica override JSON a una dataclass esistente intercettando solo chiavi sconosciute."""

	try:
		return replace(defaults, **overrides)
	except TypeError as e:
		raise ValueError(
			f"Campi non validi nella sezione '{section_name}': {e}"
		) from e

	# end

#	####################################################################	#
#	Configurazione dei parametri di campionamento e splitting

@dataclass(frozen=True)
class TrafficFiltersConfig:
	min_duration: int | None
	""" Minimum flow duration in milliseconds. Flows shorter than this threshold are discarded. If None, no duration-based filtering is applied. """

	min_packets: int | None
	""" Minimum number of packets in a flow. Flows containing fewer packets are discarded. If None, no packet-count filtering is applied. """

	min_dim: int | None
	""" Minimum flow payload size in bytes. Flows smaller than this threshold are discarded. If None, no payload-size filtering is applied. """

	@classmethod
	def from_defaults(cls) -> "TrafficFiltersConfig":
		return cls(
			min_duration= None, # 50
			min_packets= None, # 3
			min_dim= None, # 10000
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
		return format_block("[FILTERS]", [
			f"Min duration: {self.min_duration}",
			f"Min packets: {self.min_packets}",
			f"Min dim: {self.min_dim}",
		])

		# end

	# end class

@dataclass(frozen=True)
class TrafficConfig:
	mtu: int
	""" Maximum Transmission Unit (Ethernet). """

	bin_size: int
	""" Dimension in byte of each bin on the Y-axis of the 2D histogram. Default is 10.
	This means that the Y-axis will be divided into 150 bins, each representing a range of 10 bytes. """

	filters: TrafficFiltersConfig | None
	""" Optional filtering criteria for traffic flows. Default is None (no filtering applied).
	In partial JSON: omitted or `null` disables filtering (`None`); `{}` or a JSON object enables `TrafficFiltersConfig` from defaults with overrides. """

	@classmethod
	def from_defaults(cls) -> "TrafficConfig":
		return cls(
			mtu= 1500,
			bin_size= 10,
			filters= None,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "TrafficConfig":
		changes = _overrides(cls, args, "traffic")
		has_filters = any(key.startswith("traffic.filters.") for key in vars(args))

		changes["filters"] = (
			TrafficFiltersConfig.from_args(args)
			if has_filters
			else None
		)

		return replace(
			cls.from_defaults(),
			**changes,
		)

		# end

	def __post_init__(self) -> None:
		object.__setattr__(self, "mtu", check_positive_int(self.mtu, 'mtu'))
		object.__setattr__(self, "bin_size", check_positive_int(self.bin_size, 'bin_size'))

		if self.bin_size > self.mtu:
			raise ValueError("La dimensione dei bin non può essere maggiore di MTU.")

		if self.filters is not None and not isinstance(self.filters, TrafficFiltersConfig):
			raise ValueError("Il campo 'filters' di TrafficConfig deve essere un oggetto TrafficFiltersConfig o None.")

		# end

	def __repr__(self) -> str:
		filters_repr = (
			repr(self.filters)
			if self.filters is not None
			else format_block("[FILTERS]", ["None"])
		)

		return format_block("[TRAFFIC]", [
			f"MTU: {self.mtu}",
			f"Bin size: {self.bin_size}",
			filters_repr,
		])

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
	""" Proportion of the dataset allocated to the test set when using a single train/test split. Required when test_folds is 1 and ignored otherwise. Default is None. """

	sub_sample_ratio: float
	""" Ratio of the dataset to be used for sub-sampling. For example, 0.5 means using 50% of the dataset. Default should be 1.0, meaning the entire dataset is used. """

	@classmethod
	def from_defaults(cls) -> "CrossValidationConfig":
		return cls(
			train_ratio= 0.8,
			val_ratio= 0.2,
			test_folds= 5,
			test_ratio= None, # 0.2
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
				raise ValueError("Il valore di 'test_ratio' deve essere compreso tra 0 e 1 quando si utilizza un unico fold.")

		if not 0 < self.sub_sample_ratio <= 1:
			raise ValueError("La percentuale di campioni per il sub-sampling deve essere compresa tra 0 e 1.")

		# end

	def __repr__(self) -> str:
		test_str = \
			f"Test ratio: {self.test_ratio}" \
			if self.test_folds == 1 \
			else f"Test folds: {self.test_folds}"

		return format_block("[CROSS-VALIDATION]", [
			f"Sub-sample ratio: {self.sub_sample_ratio}",
			f"Train ratio: {self.train_ratio}",
			f"Val ratio: {self.val_ratio}",
			test_str,
		])

		# end

	# end class

#	####################################################################	#
#	Configurazione dei parametri dell'architettura

@dataclass(frozen=True)
class PreprocessingConfig:
	strategy: str
	""" Strategy for preprocessing the dataset. Default is 'min_max'. """

	apply_length_mask: bool
	""" Whether to apply length mask during preprocessing. """

	@classmethod
	def from_defaults(cls) -> "PreprocessingConfig":
		return cls(
			strategy= "min_max",
			apply_length_mask= True,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "PreprocessingConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "model.preprocessing"),
		)

		# end

	def __post_init__(self) -> None:
		check_option(self.strategy, AVAILABLE_PREPROCESSING_STRATEGIES, "strategy", error_type=NotImplementedError)

		# end

	def __repr__(self) -> str:
		return format_block("[PREPROCESSING]", [
			f"Strategy: {self.strategy}",
			f"Apply length mask? {self.apply_length_mask}",
		])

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

	patience: int | None
	""" Number of epochs to wait for improvement before stopping training. Automatically derived in `from_defaults()` from `epochs`. Can be `None` or `0` only when `early_stopping=False`. """

	min_delta: float
	""" Minimum change in the monitored metric to qualify as an improvement. Default is 0.001. """

	@classmethod
	def from_defaults(cls, epochs = 40) -> "TrainingConfig":
		return cls(
			epochs= epochs,
			batch_size= 50,
			early_stopping= True,
			monitored_metric= "val_macrof1",
			patience= max(5, epochs // 10) if epochs <= 100 else 10,
			min_delta= 0.001,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "TrainingConfig":
		changes = _overrides(cls, args, "model.training")
		return replace(
			cls.from_defaults(),
			**changes,
		)

		# end

	def __post_init__(self) -> None:
		object.__setattr__(self, "epochs", check_positive_int(self.epochs, 'epochs'))
		object.__setattr__(self, "batch_size", check_positive_int(self.batch_size, 'batch_size'))

		object.__setattr__(self, "patience", check_positive_int(
			self.patience, 'patience',
			allow_none= not self.early_stopping,
			allow_zero= not self.early_stopping
		))

		check_option(self.monitored_metric, AVAILABLE_MONITORED_METRICS, "monitored_metric")

		if not np.isfinite(self.min_delta) or self.min_delta < 0:
			raise ValueError("La soglia di miglioramento deve essere finita e non negativa.")

		# end

	def __repr__(self) -> str:
		items = [
			f"Epochs: {self.epochs}",
			f"Batch size: {self.batch_size}",
			f"Early stopping: {self.early_stopping}" if self.early_stopping else "Early stopping: disabled",
		]

		if self.early_stopping:
			items.extend([
				f"Monitored metric: {self.monitored_metric}",
				f"Patience: {self.patience}",
				f"Min delta: {self.min_delta}",
			])

		return format_block("[TRAINING]", items)

		# end

	# end class

@dataclass(frozen=True)
class OptimizerConfig:
	name: str
	""" Selected optimizer for training. Default is "adamw". """

	learning_rate: float
	""" Learning rate for the optimizer. """

	weight_decay: float
	""" Weight decay coefficient; adamw applies decoupled weight decay. """

	epsilon: float
	""" Numerical stability term for Adam, AdamW and RMSprop. """

	momentum: float
	""" Momentum factor for SGD and RMSprop. """

	beta1: float
	""" Exponential decay rate for the first moment in Adam and adamw. """

	beta2: float
	""" Exponential decay rate for the second moment in Adam and adamw. """

	alpha: float
	""" Smoothing coefficient for the moving average of squared gradients in RMSprop. Default is 0.99. """

	@classmethod
	def from_defaults(cls) -> "OptimizerConfig":
		return cls(
			name= "adamw",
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
			**_overrides(cls, args, "model.optimizer"),
		)

	def __post_init__(self) -> None:
		check_option(self.name, AVAILABLE_OPTIMIZERS, "name", error_type=NotImplementedError)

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
		items = [
			f"Name: {self.name}",
			f"Learning rate: {self.learning_rate}",
			f"Weight decay: {self.weight_decay}",
		]

		if self.name in ("adam", "adamw"):
			items.extend([
				f"Beta1: {self.beta1}",
				f"Beta2: {self.beta2}",
				f"Epsilon: {self.epsilon}",
			])

		elif self.name == "sgd":
			items.append(f"Momentum: {self.momentum}")

		elif self.name == "rmsprop":
			items.extend([
				f"Alpha: {self.alpha}",
				f"Momentum: {self.momentum}",
				f"Epsilon: {self.epsilon}",
			])

		return format_block("[OPTIMIZER]", items)

		# end

	# end class

@dataclass(frozen=True)
class SchedulerConfig:
	name: str
	""" Selected scheduler for the learning rate. Default is "one_cycle". """

	max_lr: float | None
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
			name= "one_cycle",
			max_lr= learning_rate * 3,
			start_factor= 0.1,
			step_size= 5,
			gamma= 0.1,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "SchedulerConfig":
		# Per evitare un override silenzioso del 'max_lr', si utilizza from_defaults().
		lr = OptimizerConfig.from_defaults().learning_rate

		return replace(
			cls.from_defaults(lr),
			**_overrides(cls, args, "model.scheduler"),
		)

		# end

	def __post_init__(self) -> None:
		check_option(self.name, AVAILABLE_SCHEDULERS, "name")

		if self.name == "one_cycle" and (self.max_lr is None or self.max_lr <= 0):
			raise ValueError("Il valore di 'max_lr' deve essere un float positivo per 'one_cycle'.")

		if self.start_factor <= 0 or self.start_factor > 1:
			raise ValueError("Il valore di start_factor deve essere compreso tra 0 e 1.")

		object.__setattr__(self, "step_size", check_positive_int(
			self.step_size,'step_size',
			allow_none= self.name != "step",
			allow_zero= self.name != "step"
		))

		if self.gamma <= 0 or self.gamma > 1:
			raise ValueError("Il valore di gamma deve essere compreso tra 0 e 1.")

		# end

	def __repr__(self) -> str:
		items = [f"Name: {self.name}"]

		if self.name == "one_cycle":
			items.append(f"Max LR: {self.max_lr}")

		elif self.name == "linear":
			items.append(f"Start factor: {self.start_factor}")

		elif self.name == "step":
			items.extend([
				f"Step size: {self.step_size}",
				f"Gamma: {self.gamma}",
			])

		return format_block("[SCHEDULER]", items)

		# end

	# end class

@dataclass(frozen=True)
class FocalLossConfig:
	""" Parametri specifici per la Focal Loss. """

	focal_alpha: str
	""" Alpha parameter for the Focal Loss. Default is "class_weights". """

	focal_gamma: float
	""" Gamma parameter for the Focal Loss, typically between 1 and 5. Default is 2.0. """

	@classmethod
	def from_defaults(cls) -> "FocalLossConfig":
		return cls(
			focal_alpha="class_weights",
			focal_gamma=2.0,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "FocalLossConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args, "model.loss.focal"),
		)

		# end

	def __post_init__(self) -> None:
		check_option(self.focal_alpha, AVAILABLE_FOCAL_ALPHAS, "focal_alpha", error_type=NotImplementedError)

		if not np.isfinite(self.focal_gamma) or self.focal_gamma <= 0:
			raise ValueError(
				"Il valore di 'focal_gamma' deve essere finito e maggiore di zero per la Focal Loss."
			)

		# end

	def __repr__(self) -> str:
		return format_block("[FOCAL]", [
			f"Alpha: {self.focal_alpha}",
			f"Gamma: {self.focal_gamma}",
		])

		# end

	# end class

@dataclass(frozen=True)
class LossConfig:
	name: str
	""" Selected loss function for training. Default is "weighted_cross_entropy". """

	focal: FocalLossConfig | None
	""" Optional parameters for the Focal Loss (currently disabled: must be None).
	In partial JSON: omitted or `null` keeps it disabled (`None`); `{}` or a JSON object instantiates `FocalLossConfig` (currently rejected in `__post_init__`). """

	@classmethod
	def from_defaults(cls) -> "LossConfig":
		return cls(
			name= "weighted_cross_entropy",
			focal= None
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "LossConfig":
		changes = _overrides(cls, args, "model.loss")
		has_focal = any(key.startswith("model.loss.focal.") for key in vars(args))

		changes["focal"] = (
			FocalLossConfig.from_args(args)
			if has_focal
			else None
		)

		return replace(
			cls.from_defaults(),
			**changes,
		)

		# end

	def __post_init__(self) -> None:
		check_option(self.name, AVAILABLE_LOSSES, "name", error_type=NotImplementedError)

		# FOCAL LOSS: disabilitata
		if self.focal is not None:
			raise NotImplementedError(
				"La Focal Loss non è attualmente supportata. \n"
				f"Loss disponibili: {sorted(AVAILABLE_LOSSES)}."
			)
		elif self.name == "focal":
			raise ValueError("La loss 'focal' richiede una configurazione 'FocalLossConfig'.")

		# end

	def __repr__(self) -> str:
		items = [f"Name: {self.name}"]

		if self.focal is not None:
			items.append(repr(self.focal))

		return format_block("[LOSS]", items)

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
		check_option(self.simulator, AVAILABLE_QUANTUM_SIMULATORS, "simulator", error_type=NotImplementedError)

		object.__setattr__(self, "n_qubits", check_positive_int(self.n_qubits, 'n_qubits'))
		object.__setattr__(self, "q_layers", check_positive_int(self.q_layers, 'q_layers'))

		if self.n_shots is not None:
			raise NotImplementedError(
				"Parametro 'n_shots' non supportato. \n"
				"Utilizza n_shots=None."
			)
			# check_positive_int('n_shots', self.n_shots)

		check_option(self.diff_method, AVAILABLE_DIFF_METHODS, "diff_method", error_type=NotImplementedError)

		if self.diff_method == "backprop" and self.n_shots is not None:
			raise ValueError(
				"Per il metodo di differenziazione 'backprop', il valore di 'n_shots' deve essere None. "
				"Prova a utilizzare 'parameter-shift'."
			)

		# end

	def __repr__(self) -> str:
		return format_block("[QUANTUM]", [
			f"Layers: {self.q_layers}",
			f"Simulator: {self.simulator}",
			f"Qubits: {self.n_qubits}",
			f"Shots: {self.n_shots}",
		])

		# end

@dataclass(frozen=True)
class FitConfig:
	training: TrainingConfig
	""" Training loop parameters (epochs, batch size, and early stopping settings). """

	optimizer: OptimizerConfig
	""" Optimizer choice and its hyperparameters. """

	scheduler: SchedulerConfig | None
	""" Learning rate scheduler choice and its hyperparameters. Default is None (disabled).
	In partial JSON: omitted or `null` disables the scheduler (`None`); `{}` or a JSON object enables `SchedulerConfig` from defaults (deriving `max_lr` from `optimizer.learning_rate`) with overrides. """

	loss: LossConfig
	""" Loss function choice and its specific parameters. """

	@classmethod
	def from_defaults(cls) -> "FitConfig":
		return cls(
			training= TrainingConfig.from_defaults(),
			optimizer= OptimizerConfig.from_defaults(),
			scheduler= None,
			loss= LossConfig.from_defaults(),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "FitConfig":
		has_scheduler = any(key.startswith("model.scheduler.") for key in vars(args))

		return cls(
			training= TrainingConfig.from_args(args),
			optimizer= OptimizerConfig.from_args(args),
			scheduler= (
				SchedulerConfig.from_args(args)
				if has_scheduler
				else None
			),
			loss= LossConfig.from_args(args),
		)

	def __repr__(self) -> str:
		sched_repr = (
			repr(self.scheduler)
			if self.scheduler is not None
			else format_block("[SCHEDULER]", ["None"])
		)

		return format_block("[FIT]", [
			repr(self.training),
			repr(self.optimizer),
			sched_repr,
			repr(self.loss),
		])

		# end

	# end class

@dataclass(frozen=True)
class BranchConfig:
	""" Descrive un singolo componente elaborativo del modello. """

	name: str
	""" Identificativo univoco del branch all'interno del modello. """

	architecture: str
	""" Selected model. Default is 'baseline' (chiave del MODEL_REGISTRY). """

	input_kind: str
	""" Whether to use the histograms dataset or the original Mirage dataset. Possible values are `histograms` or `packets`: if `histograms`, generate the histograms dataset from raw data using the `traffic_converter` module; if `packets`, use the original Mirage dataset. """

	preprocessing: PreprocessingConfig
	""" Input preprocessing strategy and masking settings for this branch. """

	fit: FitConfig | None
	""" Training, optimizer, scheduler, and loss configuration for unimodal training or branch pre-training in multimodal mode.
	In partial JSON:
	- Unimodal: omitted uses `FitConfig.from_defaults()`; `null` is rejected; `{}` or a JSON object applies overrides to defaults.
	- Multimodal: omitted or `null` sets `fit=None` (no pre-training); `{}` or a JSON object instantiates `FitConfig` (currently rejected in `ModelConfig.__post_init__` because pre-training is disabled). """

	quantum: QuantumConfig | None
	""" Quantum circuit configuration for quantum models (determined by `is_quantum`).
	In partial JSON:
	- Classical branch: omitted or `null` keeps `None`; a JSON object is rejected.
	- Quantum branch: omitted or `null` uses `QuantumConfig.from_defaults()`; `{}` or a JSON object applies overrides to defaults. """

	@classmethod
	def from_defaults(cls) -> "BranchConfig":
		arch = "baseline"

		return cls(
			name ="branch_0",
			architecture= arch,
			input_kind= "packets",
			preprocessing= PreprocessingConfig.from_defaults(),
			fit= FitConfig.from_defaults(),
			quantum= (
				QuantumConfig.from_defaults()
				if MODEL_REGISTRY[arch].is_quantum
				else None
			),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "BranchConfig":

		#	-------------------------------------------------------------	#
		#	Costruzione delle istanze delle dataclass.

		changes = _overrides(cls, args, "model")

		changes["preprocessing"] = PreprocessingConfig.from_args(args)
		changes["fit"] = FitConfig.from_args(args)

		#	-------------------------------------------------------------	#
		#	Costruzione dell'istanza QuantumConfig.

		# Lettura dell'architettura selezionata.
		base = cls.from_defaults()
		target_arch = changes.get("architecture", base.architecture)

		is_quantum = \
			isinstance(target_arch, str) \
			and target_arch in MODEL_REGISTRY \
			and MODEL_REGISTRY[target_arch].is_quantum

		changes["quantum"] = \
			QuantumConfig.from_args(args) \
			if is_quantum \
			else None

		#	-------------------------------------------------------------	#

		return replace(base, **changes)

		# end

	@property
	def is_quantum(self) -> bool:
		return MODEL_REGISTRY[self.architecture].is_quantum

		# end

	def __post_init__(self) -> None:
		if self.fit is not None and not isinstance(self.fit, FitConfig):
			raise ValueError("Il campo 'fit' del branch deve essere un oggetto FitConfig o None.")

		check_option(self.input_kind, AVAILABLE_INPUT_KINDS, "input_kind")

		if not isinstance(self.name, str):
			raise ValueError(
				"Campo 'name' del branch non valido. \n"
				"Atteso: stringa. "
				f"Ricevuto: type='{type(self.name).__name__}'"
			)

		if not re.fullmatch(r"^[A-Za-z][A-Za-z0-9_]*$", self.name) or keyword.iskeyword(self.name):
			raise ValueError(
				"Campo 'name' del branch non valido. \n"
				"Atteso: identificativo ASCII privo di spazi o punti (lettera iniziale, poi lettere, cifre o underscore), escluse le parole chiave Python. \n"
				f"Ricevuto: name='{self.name}'"
			)

		if not isinstance(self.architecture, str) or self.architecture not in MODEL_REGISTRY:
			raise NotImplementedError(
				f"Architettura '{self.architecture}' non supportata. "
				f"Architetture disponibili: {sorted(MODEL_REGISTRY)}"
			)

		model_class = MODEL_REGISTRY[self.architecture]

		if self.input_kind not in model_class.supported_inputs:
			raise ValueError(
				f"Tipo di input '{self.input_kind}' incompatibile con '{self.architecture}'. "
				f"Opzioni disponibili: {sorted(model_class.supported_inputs)}"
			)

		if self.is_quantum:
			if not isinstance(self.quantum, QuantumConfig):
				raise ValueError("È richiesto un oggetto QuantumConfig per i modelli quantistici.")

			if getattr(model_class, "embedding", None) == "amplitude" and self.quantum.diff_method != "backprop":
				raise NotImplementedError(
					f"Il modello '{self.architecture}' usa AmplitudeEmbedding con un encoder classico addestrabile. \n"
					"La combinazione con 'parameter-shift' non è supportata. "
					"Prova a utilizzare diff_method='backprop' con n_shots=None."
				)

		elif self.quantum is not None:
			raise ValueError("Oggetto 'QuantumConfig' non ammesso per un branch classico.")

		# end

	def __repr__(self) -> str:
		items = [
			f"Input kind: {self.input_kind}",
			f"Architecture: {self.architecture}",
			repr(self.preprocessing),
		]
		if self.fit is not None:
			items.append(repr(self.fit))
		if self.is_quantum:
			items.append(repr(self.quantum))

		return format_block(f"[BRANCH: {self.name}]", items)

		# end

	# end class

@dataclass(frozen=True)
class FusionConfig:
	""" Configura la strategia di fusione multimodale e l'eventuale fine-tuning. """

	strategy: str
	""" Strategy used to combine the feature vectors produced by the branches. Default is 'concat'. """

	hidden_dim: int | None
	""" Size of the hidden layer in the fusion head. If None, a linear classifier is applied directly to the features; otherwise, a hidden layer of this dimension is inserted. """

	dropout: float
	""" Dropout probability applied after the hidden layer in the fusion head (must be in [0, 1)). Requires 'hidden_dim' to be set. """

	feature_normalization: str | None
	""" Strategy used to independently normalize each branch's feature vector before applying fusion strategy. """

	fine_tuning: FitConfig | None
	""" Configuration for the optional fine-tuning stage performed after joint multimodal training. During this stage, all branch encoders are frozen and only the fusion classifier is further trained on the latent features extracted from the branches.
	In partial JSON: omitted or `null` disables fine-tuning (`None`); `{}` or a JSON object enables it using `FitConfig.from_defaults()` with overrides. """

	@classmethod
	def from_defaults(cls) -> "FusionConfig":
		return cls(
			strategy= "concat",
			hidden_dim= None,
			dropout= 0.0,
			feature_normalization= None,
			fine_tuning= None
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "FusionConfig":
		raise NotImplementedError("La classe FusionConfig non supporta la creazione da argomenti.")

		# end

	def __post_init__(self) -> None:
		if self.fine_tuning is not None and not isinstance(self.fine_tuning, FitConfig):
			raise ValueError("Il campo 'fine_tuning' della fusione deve essere un oggetto FitConfig o None.")

		check_option(self.strategy, AVAILABLE_FUSION_STRATEGIES, "strategy", error_type=NotImplementedError)

		object.__setattr__(self, "hidden_dim", check_positive_int(self.hidden_dim, "hidden_dim", allow_none=True))

		if self.dropout and self.hidden_dim is None:
			raise ValueError(
				"Il parametro 'dropout' richiede anche il parametro 'hidden_dim'."
			)

		if not 0 <= self.dropout < 1:
			raise ValueError(
				"Parametro 'dropout' non valido. \n"
				"Atteso: [0, 1). "
				f"Ricevuto: {self.dropout}"
			)

		check_option(self.feature_normalization, AVAILABLE_FEATURE_NORMALIZATIONS, "feature_normalization", allow_none=True)

		# end

	def __repr__(self) -> str:
		items = [f"Strategy: {self.strategy}"]

		if self.hidden_dim is not None:
			items.extend([
				f"Hidden dim: {self.hidden_dim}",
				f"Dropout: {self.dropout}",
			])
		else:
			items.append("Head: Linear head")

		norm_str = self.feature_normalization if self.feature_normalization is not None else "None"
		items.append(f"Feature normalization: {norm_str}")

		if self.fine_tuning is not None:
			items.append(format_block(
				"[FINE TUNING]",
				[repr(self.fine_tuning)]
			))

		return format_block("[FUSION]", items)

		# end

	# end class

@dataclass(frozen=True)
class ModelConfig:
	""" Descrive la configurazione del modello completo. La configurazione delle componenti è demandata alle istanze BranchConfig e FusionConfig. """

	#	----------------------------------------------------------------	#
	#	Definizione e inizializzazione dei campi.

	branches: tuple[BranchConfig, ...]
	""" Non-empty tuple of BranchConfig instances representing the input-processing branches of the model. """

	joint: FitConfig | None
	""" Training, optimizer, scheduler, and loss configuration for the joint multimodal training stage.
	In partial JSON:
	- Unimodal: omitted or `null` keeps `None`; a JSON object is rejected.
	- Multimodal: omitted uses `FitConfig.from_defaults()`; `null` is rejected; `{}` or a JSON object applies overrides to defaults. """

	fusion: FusionConfig | None
	""" Configuration of the fusion head and optional fine-tuning stage for multimodal models.
	In partial JSON:
	- Unimodal: omitted or `null` keeps `None`; a JSON object is rejected.
	- Multimodal: omitted uses `FusionConfig.from_defaults()`; `null` is rejected; `{}` or a JSON object applies overrides to defaults. """

	@classmethod
	def from_defaults(cls) -> "ModelConfig":
		return cls(
			branches= (
				BranchConfig.from_defaults(),
			),
			joint= None,
			fusion= None,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "ModelConfig":
		changes = _overrides(cls, args, "model")
		changes["branches"] = (BranchConfig.from_args(args),)
		return replace(
			cls.from_defaults(),
			**changes
		)

		# end

	#	----------------------------------------------------------------	#
	#	Proprietà sul numero di branch del modello.

	@property
	def num_branches(self) -> int:
		return len(self.branches)

		# end

	@property
	def is_unimodal(self) -> bool:
		return self.num_branches == 1

		# end

	@property
	def is_multimodal(self) -> bool:
		return self.num_branches > 1

		# end

	#	----------------------------------------------------------------	#
	#	Proprietà SOLO per modelli unimodali.

	@property
	def branch(self) -> BranchConfig:
		""" Proprietà di convenienza utile per lavorare esplicitamente con il caso unimodale. """
		if self.is_multimodal:
			raise AttributeError(
				"Errore nella lettura di 'branch'. \n"
				"Questo attributo è disponibile esclusivamente per i modelli unimodali."
			)

		return self.branches[0]

		# end

	@property
	def input_kind(self) -> str:
		if self.is_multimodal:
			raise AttributeError(
				"Errore nella lettura di 'input_kind'. \n"
				"L'attributo è disponibile esclusivamente per i modelli unimodali."
			)

		return self.branch.input_kind

		# end

	#	----------------------------------------------------------------	#
	#	Proprietà sulla struttura del modello.

	@property
	def input_kinds(self) -> tuple[str, ...]:
		"""Tipologie di input richieste dal modello, senza duplicati e in ordine di apparizione."""

		input_kinds_list = [branch.input_kind for branch in self.branches]

		# La costruzione delle rappresentazioni grezze in traffic_dataset.py avviene una sola volta per tipologia, prima della diramazione verso i preprocessing specifici dei branch. Questa proprietà risponde alla domanda "quali rappresentazioni grezze deve costruire il framework?"
		# L'utilizzo di dict.fromkeys() permette di mantenere l'ordine di inserimento, consentendo una migliore stabilità e riproducibilità tra esecuzioni diverse.
		input_kinds_set = dict.fromkeys(input_kinds_list)

		return tuple(input_kinds_set)

		# end

	@property
	def uses_histograms(self) -> bool:
		""" Indica se almeno un branch del modello richiede il dataset di istogrammi (tipo FlowPic). """
		return any(b.input_kind == "histograms" for b in self.branches)

		# end

	@property
	def uses_packets(self) -> bool:
		""" Indica se almeno un branch del modello richiede la sequenza di pacchetti (tipo Mirage). """
		return any(b.input_kind == "packets" for b in self.branches)

		# end

	@property
	def uses_quantum(self) -> bool:
		""" Indica se almeno un branch del modello utilizza l'elaborazione quantistica. """
		return any(b.is_quantum for b in self.branches)

		# end
	
	@property
	def has_pretraining(self) -> bool:
		"""Indica se è previsto il pre-training dei branch."""
		return self.is_multimodal and any(
			branch.fit is not None
			for branch in self.branches
		)

		# end

	@property
	def has_fine_tuning(self) -> bool:
		"""Indica se è prevista la fase di fine-tuning."""
		return (
			self.fusion is not None
			and self.fusion.fine_tuning is not None
		)

		# end

	#	----------------------------------------------------------------	#

	def __post_init__(self) -> None:
		if not isinstance(self.branches, tuple) or not self.branches or not all(isinstance(b, BranchConfig) for b in self.branches):
			raise ValueError(
				"Errore nell'istanziazione di ModelConfig: "
				"è richiesta una tupla non vuota di BranchConfig."
			)

		if len({b.name for b in self.branches}) != len(self.branches):
			raise ValueError(
				"Errore nell'istanziazione di ModelConfig: \n"
				"Non sono ammessi branch con lo stesso 'name'."
			)

		if self.is_unimodal:
			if self.branch.fit is None:
				raise ValueError(
					"Errore nell'istanziazione di ModelConfig: \n"
					"Parametri di addestramento (FitConfig) nel branch mancanti."
				)

			if self.joint is not None:
				raise ValueError(
					"Errore nell'istanziazione di ModelConfig: \n"
					"Parametri di addestramento congiunto (FitConfig) non ammessi per modelli unimodali."
				)

			if self.fusion is not None:
				raise ValueError(
					"Errore nell'istanziazione di ModelConfig: \n"
					"FusionConfig non ammessa per modelli unimodali."
				)

		else:
			if not isinstance(self.joint, FitConfig):
				raise ValueError(
					"Errore nell'istanziazione di ModelConfig: \n"
					"La sezione 'joint' deve essere un oggetto FitConfig."
				)

			if not isinstance(self.fusion, FusionConfig):
				raise ValueError(
					"Errore nell'istanziazione di ModelConfig: \n"
					"La sezione 'fusion' deve essere un oggetto FusionConfig."
				)

			# Pre-training sui branch: disabilitato
			pretrained_branches = [
				branch.name
				for branch in self.branches
				if branch.fit is not None
			]

			if pretrained_branches:
				raise NotImplementedError(
					"Pre-training dei singoli branch non ancora supportato. \n"
					"Per i modelli multimodali, il campo 'fit' di ciascun branch deve essere None. \n"
					f"Ricevuto FitConfig su: {pretrained_branches}"
				)

		# end

	def __repr__(self) -> str:
		items = [repr(branch) for branch in self.branches]

		if self.joint is not None:
			items.append(format_block("[JOINT]", [repr(self.joint)]))

		if self.fusion is not None:
			items.append(repr(self.fusion))

		return format_block("[MODEL]", items)

		# end

	# end class

#	####################################################################	#
#	Configurazione dei parametri di runtime

@dataclass(frozen=True)
class FlagsConfig:
	debug: bool
	""" Whether to enable debug mode. """

	debug_cycle: bool
	""" Whether to enable debug mode inside each cycle of the execution loop in mirage_pickle_converter(). """

	save_output: bool
	""" Whether to save optional outputs and the final CV/holdout summary. Config/log and training checkpoint artifacts remain independent of this flag. """

	allow_artifact_rebuild: bool
	""" In evaluation mode, whether to allow rebuilding missing artifacts (scaler, split_indices, labels_map) instead of raising FileNotFoundError. """

	@classmethod
	def from_defaults(cls) -> "FlagsConfig":
		return cls(
			debug= False,
			debug_cycle= False,
			save_output= True,
			allow_artifact_rebuild= True,
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "FlagsConfig":
		return replace(
			cls.from_defaults(),
			**_overrides(cls, args),
		)

		# end

	def __post_init__(self) -> None:
		for field in fields(self):
			actual_type = type(getattr(self, field.name))
			if actual_type is not bool:
				raise ValueError(
					f"Errore nell'istanziazione di FlagsConfig sul valore di '{field.name}': \n"
					f"Atteso: bool. Ricevuto: {actual_type}")

		# end

	def __repr__(self) -> str:
		return format_block("[FLAGS]", [
			f"Print debug? {self.debug}",
			f"Print debug in traffic converter? {self.debug_cycle}",
			f"Save output? {self.save_output}",
			f"Allow artifact rebuild? {self.allow_artifact_rebuild}",
		])

		# end

	# end class

@dataclass(frozen=True)
class LaunchConfig:
	source_session_id: str | None
	""" Identifier for the 'config.json' file to load. Successive evaluation will resolve checkpoint ancestry at runtime. """

	dataset: str
	""" Relative path to the dataset directory. """

	exec_mode_train: bool
	""" Whether to execute the training loop (True) or only run validation on a pre-saved model (False). """

	requested_device: str
	""" Name of the requested device for classical computation. Can be 'auto', 'cpu', 'cuda[:index]', or 'mps'. Default is 'auto'. """

	requested_dtype: str
	""" Precision for classical computation. Can be 'float32' or 'float64'. MPS requires 'float32'. """

	requested_config: str
	""" Path to a JSON configuration file used to initialize the session (mutually exclusive with 'source_session_id'). """

	random_seed: int
	""" Random seed for reproducibility. """

	flows_to_inspect: tuple[int, ...] | None
	""" List of flows to inspect during debugging in mirage_pickle_converter(). """

	@classmethod
	def from_defaults(cls) -> "LaunchConfig":
		return cls(
			source_session_id= None,
			dataset= "Dataset/originals/2019/app/mirage2019_LOPEZ_lopez_lopez_100P_4F_APP_xST_PAD_metadata.pickle",
			exec_mode_train= True,
			requested_device= "auto",
			requested_dtype= "float32",
			requested_config= "",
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
		_validate_config_source(
			source_session_id= self.source_session_id,
			requested_config= self.requested_config,
			check_mutual_exclusion= True
		)

		if not isinstance(self.dataset, str) or not self.dataset.strip():
			raise ValueError("Il percorso del dataset deve essere una stringa non vuota.")

		if not self.exec_mode_train and self.source_session_id is None:
			raise ValueError("La modalità di sola valutazione richiede una sessione sorgente specificata tramite 'source_session_id'.")

		if self.requested_device == "mps" and self.requested_dtype != "float32":
			raise ValueError("Il dispositivo MPS supporta solo il tipo di dato float32.")

		if self.random_seed < 0:
			raise ValueError("Il 'random_seed' non può essere negativo.")

		# end

	def __repr__(self) -> str:
		mode_str = "Training" if self.exec_mode_train else "Evaluation"
		items = [f"Mode: {mode_str}"]

		if self.source_session_id is not None:
			items.append(f"Esperimento sorgente: {self.source_session_id}")

		if self.requested_config:
			items.append(f"Config: {self.requested_config}")

		items.extend([
			f"Dataset: {self.dataset}",
			f"Device: {self.requested_device}",
			f"Data type: {self.requested_dtype}",
			f"Random seed: {self.random_seed}",
		])

		if self.flows_to_inspect is not None:
			items.append(f"Flows to inspect: {', '.join(map(str, self.flows_to_inspect))}")

		return format_block("[LAUNCH]", items)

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
	def from_args(cls, args: Namespace) -> "EnvironmentConfig":
		raise NotImplementedError("La classe EnvironmentConfig non supporta la creazione da argomenti.")

		# end

	def __repr__(self) -> str:
		return format_block("[ENVIRONMENT]", [
			f"torch_version = {self.torch_version}",
			f"numpy_version = {self.numpy_version}",
			f"pandas_version = {self.pandas_version}",
			f"scipy_version = {self.scipy_version}",
			f"sklearn_version = {self.sklearn_version}",
			f"matplotlib_version = {self.matplotlib_version}",
			f"seaborn_version = {self.seaborn_version}",
			f"pennylane_version = {self.pennylane_version}",
		])

		# end

	# end class

#	####################################################################	#
#	Classi principali

@dataclass(frozen=True)
class SessionConfig:

	traffic: TrafficConfig
	kfold: CrossValidationConfig
	model: ModelConfig

	@classmethod
	def from_defaults(cls) -> "SessionConfig":
		return cls(
			traffic=TrafficConfig.from_defaults(),
			kfold=CrossValidationConfig.from_defaults(),
			model=ModelConfig.from_defaults(),
		)

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "SessionConfig":

		#	-------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		source_session_id = getattr(args, "source_session_id", None)
		requested_config = getattr(args, "requested_config", "")

		_validate_config_source(
			source_session_id= source_session_id,
			requested_config= requested_config,
			check_mutual_exclusion= True
		)

		#	-------------------------------------------------------------	#
		#	Costruzione dell'istanza.

		# Scenario 1 (caricamento da default)
		if source_session_id is None and not requested_config:
			base_config = cls.from_defaults()

		# Scenario 3 (caricamento da sessione esistente)
		elif source_session_id is not None:
			base_config = cls.from_json(find_session_config(source_session_id), partial=False)

		# Scenario 4 (caricamento da configurazione JSON parziale)
		elif requested_config:
			base_config = cls.from_json(requested_config, partial=True)

		cli_multimodal_check = (
			base_config.model.is_multimodal
			and any(key.startswith("model.") for key in vars(args))
		)

		if cli_multimodal_check:
			raise ValueError(
				"Errore nell'istanziazione di SessionConfig: \n"
				"Gli override CLI del modello sono ammessi solo per modelli unimodali. "
				"Configura il modello multimodale da un esperimento JSON o una sessione esistente."
			)

		#	-------------------------------------------------------------	#
		#	Scenario 2 (caricamento da argomenti con override)

		updated_traffic = _apply_cli(base_config.traffic, args, "traffic")
		updated_kfold = _apply_cli(base_config.kfold, args, "kfold")
		updated_model = _apply_cli(base_config.model, args, "model")

		if updated_model.is_unimodal:
			# Questa chiamata inoltra già automaticamente tutti i parametri di configurazione presenti in BranchConfig. L'inizializzazione di QuantumConfig è demandata a _apply_cli(), prima della validazione dell'architettura finale.
			branch = _apply_cli(updated_model.branch, args, "model")
			updated_model = replace(updated_model, branches=(branch,))

		#	-------------------------------------------------------------	#

		return replace(
			base_config,
			traffic=updated_traffic,
			kfold=updated_kfold,
			model=updated_model,
		)

		# end

	@classmethod
	def from_json(cls, session_path, partial = False) -> "SessionConfig":

		#	-------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		session_path = Path(session_path)
		if not session_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {session_path}")

		#	------------------------------------------------------------	#
		#	Costruzione dell'istanza.

		def _build_fit(fit_dict: dict, name: str) -> FitConfig:

			#	--------------------------------------------------------	#
			#	Helper locale per costruire LossConfig (in entrambi i rami).

			def _build_loss(loss_dict: dict) -> LossConfig:
				if not isinstance(loss_dict, dict):
					raise ValueError(f"La sezione '{name}.loss' deve essere un oggetto JSON.")

				focal_dict = loss_dict.get("focal")
				if not partial:
					if "focal" not in loss_dict:
						raise ValueError(f"Chiave mancante nella sezione '{name}.loss': ['focal']")

					if focal_dict is None:
						focal = None
					elif isinstance(focal_dict, dict):
						focal = _instantiate(FocalLossConfig, focal_dict, f"{name}.loss.focal")
					else:
						raise ValueError(f"La sezione '{name}.loss.focal' deve essere un oggetto JSON o null.")

					loss_overrides = {k: v for k, v in loss_dict.items() if k != "focal"}
					return _instantiate(LossConfig, {**loss_overrides, "focal": focal}, f"{name}.loss")

				# partial=True: omesso -> default (None), null -> None, dict -> FocalLossConfig.
				if "focal" not in loss_dict or focal_dict is None:
					focal = None
				elif isinstance(focal_dict, dict):
					focal = _apply_overrides(FocalLossConfig.from_defaults(), focal_dict, f"{name}.loss.focal")
				else:
					raise ValueError(f"La sezione '{name}.loss.focal' deve essere un oggetto JSON o null.")

				loss_overrides = {k: v for k, v in loss_dict.items() if k != "focal"}
				return _apply_overrides(
					fit_defaults.loss,
					{**loss_overrides, "focal": focal},
					f"{name}.loss",
				)

				# end _build_loss

			#	--------------------------------------------------------	#
			#	Validazione dell'input.

			if not isinstance(fit_dict, dict):
				raise ValueError(f"La sezione '{name}' deve essere rappresentata da un oggetto JSON.")

			required_sections = {"training", "optimizer", "scheduler", "loss"}
			unknown_sections = fit_dict.keys() - required_sections
			if unknown_sections:
				raise ValueError(
					f"Sezioni sconosciute in '{name}': "
					f"{sorted(unknown_sections)}"
				)

			#	--------------------------------------------------------	#
			#	Costruzione di FitConfig da sessione esistente.

			if not partial:
				missing_sections = required_sections - fit_dict.keys()
				if missing_sections:
					raise ValueError(
						f"Chiavi mancanti nella sezione '{name}': "
						f"{sorted(missing_sections)}"
					)

				scheduler_dict = fit_dict["scheduler"]
				if scheduler_dict is None:
					scheduler = None
				elif isinstance(scheduler_dict, dict):
					scheduler = _instantiate(SchedulerConfig, scheduler_dict, f"{name}.scheduler")
				else:
					raise ValueError(f"La sezione '{name}.scheduler' deve essere un oggetto JSON o null.")

				return FitConfig(
					training= _instantiate(TrainingConfig, fit_dict["training"], f"{name}.training"),
					optimizer= _instantiate(OptimizerConfig, fit_dict["optimizer"], f"{name}.optimizer"),
					scheduler= scheduler,
					loss= _build_loss(fit_dict["loss"]),
				)

			#	--------------------------------------------------------	#
			#	Costruzione di FitConfig da configurazione parziale.

			# Recupera la configurazione base predefinita per FitConfig
			fit_defaults = FitConfig.from_defaults()

			# Recupera e convalida i dizionari JSON provenienti dalla configurazione in input.
			training_dict = fit_dict.get("training", {})
			optimizer_dict = fit_dict.get("optimizer", {})
			loss_dict = fit_dict.get("loss", {})

			if not all(isinstance(d, dict) for d in (training_dict, optimizer_dict, loss_dict)):
				raise ValueError(f"Le sotto-sezioni di '{name}' devono essere oggetti JSON.")

			# Aggiorna i dizionari con gli eventuali override specificati.
			# Gestione esplicita di 'optimizer':
			optimizer = _apply_overrides(fit_defaults.optimizer, optimizer_dict, f"{name}.optimizer")

			# Gestione esplicita di 'scheduler':
			# omesso -> default (None), null -> None, dict -> SchedulerConfig.
			if "scheduler" not in fit_dict or fit_dict["scheduler"] is None:
				scheduler = None
			elif isinstance(fit_dict["scheduler"], dict):
				scheduler = _apply_overrides(
					SchedulerConfig.from_defaults(optimizer.learning_rate),
					fit_dict["scheduler"],
					f"{name}.scheduler",
				)
			else:
				raise ValueError(f"La sezione '{name}.scheduler' deve essere un oggetto JSON o null.")

			# Ritorna l'istanza finale.
			return FitConfig(
				training= _apply_overrides(
					TrainingConfig.from_defaults(
						epochs=training_dict.get("epochs", fit_defaults.training.epochs),
					),
					training_dict,
					f"{name}.training",
				),
				optimizer= optimizer,
				scheduler= scheduler,
				loss= _build_loss(loss_dict),
			)

			# end _build_fit

		def _build_branch(branch_dict: dict, is_multimodal: bool) -> BranchConfig:

			if not isinstance(branch_dict, dict):
				raise ValueError("La sezione 'branches' deve contenere oggetti JSON.")

			required_sections = {
				"name", "architecture", "input_kind",
				"preprocessing", "fit",
			}

			#	--------------------------------------------------------	#
			#	Costruzione di BranchConfig da sessione esistente.

			if not partial:
				missing_sections = required_sections - branch_dict.keys()
				if missing_sections:
					raise ValueError(
						"Chiavi mancanti nella configurazione del branch: "
						f"{sorted(missing_sections)}"
					)

				fit_dict = branch_dict["fit"]
				fit = _build_fit(fit_dict, name="fit") if fit_dict is not None else None

				quantum_dict = branch_dict.get("quantum")
				if quantum_dict is not None and not isinstance(quantum_dict, dict):
					raise ValueError("La sezione 'quantum' deve essere un oggetto JSON o null.")

				return BranchConfig(
					name= branch_dict["name"],
					architecture= branch_dict["architecture"],
					input_kind= branch_dict["input_kind"],
					preprocessing= _instantiate(
						PreprocessingConfig, branch_dict["preprocessing"], "branch.preprocessing"
					),
					fit= fit,
					quantum= (
						_instantiate(QuantumConfig, quantum_dict, "branch.quantum")
						if quantum_dict is not None
						else None
					),
				)

			#	--------------------------------------------------------	#
			#	Costruzione di BranchConfig da configurazione parziale.

			# Verifica l'assenza di chiavi non riconosciute nel dizionario del branch.
			required_sections.add("quantum")
			unknown_sections = branch_dict.keys() - required_sections
			if unknown_sections:
				raise ValueError(
					"Sezioni sconosciute nella configurazione del branch: "
					f"{sorted(unknown_sections)}"
				)

			# Recupera la configurazione base predefinita per BranchConfig.
			branch_defaults = BranchConfig.from_defaults()

			# Costruisce le singole sotto-configurazioni combinando i default con gli override.
			# Preprocessing
			preprocessing_dict = branch_dict.get("preprocessing", {})
			if not isinstance(preprocessing_dict, dict):
				raise ValueError("La sotto-sezione 'preprocessing' del branch deve essere un oggetto JSON.")

			preprocessing = _apply_overrides(
				branch_defaults.preprocessing, preprocessing_dict, "branch.preprocessing"
			)

			# Fit
			fit_dict = branch_dict.get("fit", None)

			# Per i modelli multimodali, omettere 'fit' o usare 'fit: null' significa nessun pre-training. Invece, 'fit: {}' abilita il pre-training con i valori di default.
			# Per i modelli unimodali, omettere 'fit' continua a usare i valori di default e 'fit: null' non consente l'istanziazione di ModelConfig.
			if "fit" not in branch_dict:
				fit = None if is_multimodal else branch_defaults.fit
			elif fit_dict is None:
				fit = None
			elif isinstance(fit_dict, dict):
				fit = _build_fit(fit_dict, name="fit")
			else:
				raise ValueError("La sotto-sezione 'fit' del branch deve essere un oggetto JSON o null.")

			# Quantum
			# Risolve l'architettura per determinare se istanziare o escludere QuantumConfig.
			quantum_dict = branch_dict.get("quantum")
			architecture = branch_dict.get("architecture", branch_defaults.architecture)
			is_quantum = (
				isinstance(architecture, str)
				and architecture in MODEL_REGISTRY
				and MODEL_REGISTRY[architecture].is_quantum
			)

			if not is_quantum:
				if quantum_dict is not None:
					raise ValueError("Oggetto 'QuantumConfig' non ammesso per un branch classico.")
				quantum = None

			else:
				if quantum_dict is None:
					quantum = QuantumConfig.from_defaults()
				elif isinstance(quantum_dict, dict):
					quantum = _apply_overrides(
						QuantumConfig.from_defaults(), quantum_dict, "branch.quantum"
					)
				else:
					raise ValueError("La sezione 'quantum' deve essere un oggetto JSON o null.")

			# Esclude le sotto-sezioni già costruite per evitare conflitti di argomenti nel replace() successivo.
			branch_overrides = {
				k: v
				for k, v in branch_dict.items()
				if k not in {"preprocessing", "fit", "quantum"}
			}

			# Costruisce l'istanza finale combinando i default, le sotto-configurazioni e gli override scalari.
			return _apply_overrides(
				branch_defaults,
				{**branch_overrides, "preprocessing": preprocessing, "fit": fit, "quantum": quantum},
				"branch",
			)

			# end _build_branch

		def _from_dict(session_dict) -> "SessionConfig":

			if not isinstance(session_dict, dict):
				raise ValueError("La configurazione deve essere rappresentata da un oggetto JSON.")

			required_sections = {"traffic", "kfold", "model"}

			if not partial:
				missing_sections = required_sections - session_dict.keys()
				if missing_sections:
					raise ValueError(
						"Sezioni mancanti nel file di configurazione: "
						f"{sorted(missing_sections)}"
					)

			else:
				unknown_sections = session_dict.keys() - required_sections
				if unknown_sections:
					raise ValueError(
						"Sezioni sconosciute nel file di configurazione: "
						f"{sorted(unknown_sections)}"
					)

			#	--------------------------------------------------------	#
			#	Costruzione dell'oggetto TrafficConfig

			# Elabora la sezione se la configurazione è completa oppure se è presente nel JSON parziale.
			if not partial or "traffic" in session_dict:
				traffic_dict = session_dict["traffic"]
				if not isinstance(traffic_dict, dict):
					raise ValueError("La sezione 'traffic' deve essere un oggetto JSON.")

				# Caricamento completo: tutte le chiavi obbligatorie devono essere presenti.
				if not partial:
					required_sections = {"mtu", "bin_size", "filters"}
					missing_sections = required_sections - traffic_dict.keys()
					if missing_sections:
						raise ValueError(
							"Chiavi mancanti nella sezione 'traffic': "
							f"{sorted(missing_sections)}"
						)

					filters_dict = traffic_dict["filters"]
					if filters_dict is None:
						traffic_filters = None
					elif isinstance(filters_dict, dict):
						traffic_filters = _instantiate(
							TrafficFiltersConfig, filters_dict, "traffic.filters"
						)
					else:
						raise ValueError("La sezione 'traffic.filters' deve essere un oggetto JSON o null.")

					traffic = TrafficConfig(
						mtu= traffic_dict["mtu"],
						bin_size= traffic_dict["bin_size"],
						filters= traffic_filters,
					)

				# Caricamento parziale: integra i valori mancanti partendo dai default.
				else:

					# Recupera la configurazione base predefinita per TrafficConfig e TrafficFiltersConfig.
					traffic_defaults = TrafficConfig.from_defaults()

					# Estrae e convalida i valori dei filtri dal dizionario.
					filters_dict = traffic_dict.get("filters", None)

					# Aggiorna i filtri di traffico con gli eventuali override specificati.
					if "filters" not in traffic_dict or filters_dict is None:
						traffic_filters = None
					elif isinstance(filters_dict, dict):
						traffic_filters = _apply_overrides(
							TrafficFiltersConfig.from_defaults(),
							filters_dict,
							"traffic.filters",
						)
					else:
						raise ValueError("La sezione 'traffic.filters' deve essere un oggetto JSON o null.")

					# Esclude 'filters' dal dizionario per evitare conflitti di argomenti nel replace() successivo.
					traffic_overrides = {k: v for k, v in traffic_dict.items() if k != "filters"}

					# Costruisce l'istanza finale combinando i default con gli override.
					traffic = _apply_overrides(
						traffic_defaults,
						{**traffic_overrides, "filters": traffic_filters},
						"traffic",
					)

			else:
				traffic = TrafficConfig.from_defaults()

			#	--------------------------------------------------------	#
			#	Costruzione dell'oggetto CrossValidationConfig

			if not partial or "kfold" in session_dict:
				kfold_dict = session_dict["kfold"]
				if not isinstance(kfold_dict, dict):
					raise ValueError("La sezione 'kfold' deve essere un oggetto JSON.")

				if not partial:
					kfold = _instantiate(CrossValidationConfig, kfold_dict, "kfold")
				else:
					kfold = _apply_overrides(
						CrossValidationConfig.from_defaults(), kfold_dict, "kfold"
					)

			else:
				kfold = CrossValidationConfig.from_defaults()

			#	--------------------------------------------------------	#
			#	Costruzione dell'oggetto ModelConfig.

			if not partial or "model" in session_dict:
				model_dict = session_dict["model"]
				if not isinstance(model_dict, dict):
					raise ValueError("La sezione 'model' deve essere rappresentata da un oggetto JSON.")

				unknown_model_sections = model_dict.keys() - {"branches", "joint", "fusion"}
				if unknown_model_sections:
					raise ValueError(
						"Sezioni sconosciute in 'model': "
						f"{sorted(unknown_model_sections)}"
					)

				branches_list = model_dict.get("branches")
				if not isinstance(branches_list, list) or not branches_list:
					raise ValueError("La sezione 'model.branches' deve essere una lista JSON non vuota.")

				is_multimodal = len(branches_list) > 1
				branches = tuple(
					_build_branch(b, is_multimodal=is_multimodal)
					for b in branches_list
				)

				# Non si controlla isinstance(..., dict) perché il valore None è consentito.
				joint_dict = model_dict.get("joint", None)
				fusion_dict = model_dict.get("fusion", None)

				if not partial:
					joint = (
						_build_fit(joint_dict, name="joint")
						if joint_dict is not None
						else None
					)

					if fusion_dict is None:
						fusion = None

					else:
						if not isinstance(fusion_dict, dict):
							raise ValueError("La sezione 'model.fusion' deve essere un oggetto JSON o null.")

						if "fine_tuning" not in fusion_dict:
							raise ValueError("Chiave mancante nella sezione 'model.fusion': ['fine_tuning']")

						fine_tuning_dict = fusion_dict["fine_tuning"]
						fine_tuning = (
							_build_fit(fine_tuning_dict, name="fine_tuning")
							if fine_tuning_dict is not None
							else None
						)

						fusion_overrides = {k: v for k, v in fusion_dict.items() if k != "fine_tuning"}
						fusion = _instantiate(
							FusionConfig,
							{**fusion_overrides, "fine_tuning": fine_tuning},
							"model.fusion",
						)

				else:

					# Modello unimodale.
					if not is_multimodal:
						if joint_dict is not None:
							raise ValueError("La sezione 'model.joint' non è ammessa per modelli unimodali.")
						if fusion_dict is not None:
							raise ValueError("La sezione 'model.fusion' non è ammessa per modelli unimodali.")

						joint = None
						fusion = None

					# Modello multimodale: richiede la strategia di fusione (e il relativo blocco 'fine_tuning').
					# Costruzione di FusionConfig: se omessa nel JSON parziale usa i default, altrimenti integra gli override.
					else:
						if "joint" not in model_dict:
							joint = FitConfig.from_defaults()
						elif joint_dict is None:
							raise ValueError("La sezione 'model.joint' non può essere null per modelli multimodali.")
						else:
							joint = _build_fit(joint_dict, name="joint")

						if "fusion" not in model_dict:
							fusion = FusionConfig.from_defaults()
						elif fusion_dict is None:
							raise ValueError("La sezione 'model.fusion' non può essere null per modelli multimodali.")
						elif isinstance(fusion_dict, dict):
							fine_tuning_dict = fusion_dict.get("fine_tuning", None)
							if fine_tuning_dict is not None and not isinstance(fine_tuning_dict, dict):
								raise ValueError("La sezione 'model.fusion.fine_tuning' deve essere un oggetto JSON o null.")

							fine_tuning = (
								_build_fit(fine_tuning_dict, name="fine_tuning")
								if fine_tuning_dict is not None
								else None
							)

							fusion_overrides = {k: v for k, v in fusion_dict.items() if k != "fine_tuning"}
							fusion = _apply_overrides(
								FusionConfig.from_defaults(),
								{**fusion_overrides, "fine_tuning": fine_tuning},
								"model.fusion",
							)
						else:
							raise ValueError("La sezione 'model.fusion' deve essere un oggetto JSON o null.")

						# end if is_multimodal

				model = ModelConfig(branches=branches, joint=joint, fusion=fusion)

			else:
				model = ModelConfig.from_defaults()

			#	--------------------------------------------------------	#
			#	Ritorno dell'istanza.

			return cls(
				traffic=traffic,
				kfold=kfold,
				model=model,
			)

			# end _from_dict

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

	@property
	def fit(self) -> FitConfig:
		""" Restituisce la configurazione della fase principale di addestramento:
		- Per modelli unimodali: addestramento del singolo branch.
		- Per modelli multimodali: addestramento congiunto.
		NOTA: Non include il pre-training dei branch né il fine-tuning della fusione.
		"""

		if self.model.is_unimodal:
			return self.model.branch.fit

		return self.model.joint

		# end

	def __repr__(self) -> str:
		return format_block("[SESSION INFORMATION]", [
			repr(self.traffic),
			repr(self.kfold),
			repr(self.model),
		])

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

		#	-------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		source_session_id = getattr(args, "source_session_id", None)

		_validate_config_source(
			source_session_id=source_session_id,
			check_mutual_exclusion=False,
		)

		#	-------------------------------------------------------------	#
		#	Caricamento e ritorno della configurazione.

		if source_session_id is None:
			# Scenario 1 (caricamento da default)
			base_config = cls.from_defaults()

		else:
			# Scenario 3 (caricamento da sessione esistente)
			base_config = cls.from_json(find_session_config(source_session_id))

		# Scenario 2 (applicazione degli override)
		return _apply_cli(base_config, args)

		# end

	@classmethod
	def from_json(cls, runtime_path, partial = False) -> "RuntimeConfig":

		#	-------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		runtime_path = Path(runtime_path)
		if not runtime_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {runtime_path}")

		if partial:
			raise NotImplementedError("La classe RuntimeConfig non supporta il caricamento da configurazione parziale.") 

		#	-------------------------------------------------------------	#
		#	Costruzione dell'istanza.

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

			launch_dict = runtime_dict["launch"]
			if not isinstance(launch_dict, dict):
				raise ValueError("La sezione 'launch' deve essere un oggetto JSON.")

			flags_dict = runtime_dict["flags"]
			if not isinstance(flags_dict, dict):
				raise ValueError("La sezione 'flags' deve essere un oggetto JSON.")

			flows_to_inspect = launch_dict.get("flows_to_inspect")
			launch_dict = ({
					**launch_dict,
					"flows_to_inspect": tuple(flows_to_inspect)
				}
				if flows_to_inspect is not None
				else launch_dict
			)

			return cls(
				flags= _instantiate(FlagsConfig, flags_dict, "flags"),
				launch= _instantiate(LaunchConfig, launch_dict, "launch"),
			)

			# end _from_dict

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

	@property
	def is_diagnostic(self) -> bool:
		""" True quando l'esecuzione è in modalità diagnostica (ispezione di flussi specifici). """
		return self.launch.flows_to_inspect is not None

	def __post_init__(self) -> None:
		if self.is_diagnostic:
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
		items = [
			repr(self.flags),
			repr(self.launch),
		]

		if self.flags.debug:
			items.append(repr(self.environment))

		return format_block("[RUNTIME INFORMATION]", items)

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
	def from_defaults(cls) -> "ExecutionConfig":
		raise NotImplementedError("La classe ExecutionConfig non supporta la creazione da valori di default.")

		# end

	@classmethod
	def from_args(cls, args: Namespace) -> "ExecutionConfig":

		#	------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		def check_argument(name, value):
			""" Verifica la validità dell'argomento sollevando ValueError se l'argomento non è valido. """

			if value is None:
				raise ValueError(
					"Errore nell'istanziazione di ExecutionConfig: \n"
					f"Parametro '{name}' mancante."
				)
			else:
				if not isinstance(value, str) or not value.strip():
					raise ValueError(
						"Errore nell'istanziazione di ExecutionConfig: \n"
						f"Parametro '{name}' non valido."
					)

			# end

		session_id = getattr(args, "session_id", None)
		check_argument("session_id", session_id)

		device = getattr(args, "device", None)
		check_argument("device", device)

		dev_str = str(device)
		if device.type == "cuda":
			dev_str += f" ({torch.cuda.get_device_name(device)})"

		dtype = getattr(args, "dtype", None)
		check_argument("dtype", dtype)

		#	------------------------------------------------------------	#
		#	Ritorno dell'istanza.

		return cls(
			session_id= str(session_id),
			classical_device= dev_str,
			classical_dtype= str(dtype),
			quantum_device= "cpu",
			quantum_dtype= "torch.float64",
		)

		# end

	@classmethod
	def from_json(cls, execution_path, partial = False) -> "ExecutionConfig":

		#	-------------------------------------------------------------	#
		#	Inizializzazione e validazione.

		execution_path = Path(execution_path)
		if not execution_path.is_file():
			raise FileNotFoundError(f"File di configurazione non trovato: {execution_path}")

		if partial:
			raise NotImplementedError("La classe ExecutionConfig non supporta il caricamento da configurazione parziale.") 

		#	-------------------------------------------------------------	#
		#	Costruzione dell'istanza.

		def _from_dict(execution_dict) -> "ExecutionConfig":

			if not isinstance(execution_dict, dict):
				raise ValueError("La sezione 'execution' deve essere un oggetto JSON.")

			required_keys = {"session_id", "classical_device", "classical_dtype"}

			missing_keys = required_keys - execution_dict.keys()
			if missing_keys:
				raise ValueError(
					"Chiavi mancanti nel file di configurazione: "
					f"{sorted(missing_keys)}"
				)

			return _instantiate(
				cls,
				{
					"session_id": execution_dict["session_id"],
					"classical_device": execution_dict["classical_device"],
					"classical_dtype": execution_dict["classical_dtype"],
					"quantum_device": "cpu",
					"quantum_dtype": "torch.float64",
				},
				"execution",
			)

			# end _from_dict

		try:
			with execution_path.open("r", encoding="utf-8") as stream:
				root = json.load(stream)
		except json.JSONDecodeError as error:
			raise ValueError(
				f"JSON non valido in '{execution_path}': "
				f"riga {error.lineno}, colonna {error.colno}."
			) from error

		if not isinstance(root, dict) or not isinstance(root.get("execution"), dict):
			raise ValueError("La configurazione deve contenere un oggetto 'execution'.")

		return _from_dict(root["execution"])

		# end

	def __post_init__(self) -> None:
		for name in ("session_id", "classical_device", "classical_dtype"):
			value = getattr(self, name)
			if not isinstance(value, str) or not value.strip():
				raise ValueError(f"Valore mancante o non valido: {name}.")

		check_option(self.classical_dtype, AVAILABLE_CLASSICAL_DTYPES, "classical_dtype")

		if self.classical_device.split(":")[0] == "mps" and self.classical_dtype != "torch.float32":
			raise ValueError("Il dispositivo MPS supporta solo il tipo di dato torch.float32.")

		# end

	def __repr__(self) -> str:
		return format_block("[EXECUTION INFORMATION]", [
			f"ID: {self.session_id}",
			f"Classic branch: {self.classical_device} | {self.classical_dtype}",
			f"Quantum branch: {self.quantum_device} | {self.quantum_dtype}",
		])

		# end

	# end class
