"""
	## Main.py \n
	*di Mario Gabriele Carofano*

	---

	Modulo principale per l'esecuzione delle funzionalità implementate per il progetto QML-for-Traffic-Classification.
	
	Costituisce il punto di ingresso dell'applicazione e coordina le diverse fasi degli esperimenti di classificazione del traffico mediante modelli di machine learning classico e quantistico: dalla configurazione della sessione e dalla preparazione e selezione dei dati, fino all'addestramento e alla valutazione dei modelli.
	
	Gestisce inoltre l'esecuzione dei protocolli di cross-validation e holdout, l'utilizzo di checkpoint pre-addestrati e il salvataggio di risultati, report e artefatti nella directory dell'esperimento.
"""

#	####################################################################	#
#	Librerie

# Importing session parameters
from dataclasses import asdict
from Source.configuration import SessionConfig, RuntimeConfig, ExecutionConfig
from Source.configuration import \
	parse_args, \
	find_session_config
from Source.utils import TerminalLog
from Source.utils import atomic_dump_json

# Dataset loading and manipulation
import numpy as np
import pandas as pd
from pathlib import Path
from Source.traffic_dataset import prepare_data_pipeline

# Machine Learning and Quantum ML
import torch
import torch.nn as nn
from Source.cross_validation_report import CrossValidationReport
from Source.models import _BaseModel
from Source.models import \
	is_legacy_checkpoint, \
	migrate_legacy_weights, \
	add_missing_logit_scale, \
	swap_groupnorm_to_batchnorm, \
	select_model_legacy
from Source.models import \
	weight_init, \
	check_model_compatibility, \
	select_model
from Source.training_functions import \
	train_model, \
	test_model

# Visualization
import matplotlib.pyplot as plt
from Source.visualization_functions import \
	draw_quantum_circuit, \
	draw_train_val_plot, \
	draw_confusion_matrix
from sklearn.metrics import \
	confusion_matrix, \
	classification_report

# More libraries and utilities
from datetime import datetime
import random
import re
import time
import traceback
import warnings
from Source.utils import \
	parse_seconds, \
	check_positive_int, \
	check_seconds, \
	atomic_dump_command

#	####################################################################	#
#	Calcolo dei parametri di esecuzione e dei percorsi di output.

def get_flowpic_dir() -> Path:
	""" Sostituisce il nome 'flowpic' al posto di 'mirage' nel percorso del dataset. """

	from dataclasses import asdict

	dataset_relative_path = Path(runtime_config.launch.dataset)
	dataset_path = dataset_relative_path.parent

	parts = dataset_path.parts

	if "mirage" not in parts:
		raise ValueError(
			f"Il percorso '{dataset_path}' non contiene la cartella 'mirage'.\n"
			"Assicurati di fornire un percorso valido che contenga 'mirage'."
		)

	idx = parts.index("mirage")
	new_parts = list(parts)
	new_parts[idx] = "flowpic"

	filters_parts = "-".join(
		f"{k}{v}"
		for k, v
		in asdict(session_config.traffic.filters).items()
		if v is not None
	)

	geometry = f"mtu{session_config.traffic.mtu}-bin{session_config.traffic.bin_size}"

	return Path(*new_parts, geometry, filters_parts)

	# end

def get_fold_directory(output_dir: Path, fold_index: int) -> Path:
	"""Crea e restituisce il percorso della directory dei risultati per il fold selezionato in modalità di addestramento.

	Args:
		output_dir (Path): Directory di output principale.
		fold_index (int): Indice del fold selezionato.

	Returns:
		Path: Percorso della directory dei risultati per il fold selezionato.
	"""

	if not 0 <= fold_index < session_config.kfold.test_folds:
		raise ValueError(
			"Indice del fold non valido. \n"
			f"Atteso: [0, {session_config.kfold.test_folds -1}], "
			f"Ricevuto: {fold_index}"
		)

	return output_dir / f"fold{fold_index}"

	# end

def allocate_session(start_time: int, results_dir="Results") -> tuple[str, Path]:
	"""Determina il nome e il percorso dei risultati per la sessione corrente: a partire dall'orario di lancio, per iniziare un nuovo esperimento; oppure da una sessione esistente specificata nel file di configurazione, generando un nuovo identificativo con un suffisso di versione.

	Args:
		start_time (int): Timestamp di inizio della sessione utilizzato per generare l'identificativo della sessione.
		results_dir (str, optional): Directory principale dove salvare i risultati. Defaults to "Results".

	Raises:
		ValueError: Se l'identificativo generato già esiste.
		FileExistsError: Se la directory dei risultati per la sessione corrente esiste già.

	Returns:
		tuple[str, Path]: Una tupla contenente il nome e il percorso dei risultati per la sessione corrente.
	"""

	#	################################################################	#
	#	Inizializzazione

	# Nome del dataset da aggiungere al percorso dei risultati.
	dataset_dir_str = str(
		Path(runtime_config.launch.dataset).parent
		if not session_config.model.is_flowpic
		else get_flowpic_dir()
	).replace('/', '-')

	# Directory principale per i risultati.
	root = Path(results_dir)
	root.mkdir(parents=True, exist_ok=True)

	#	################################################################	#
	#	Scelta del nome della nuova sessione.

	# Raccoglie i nomi di tutte le directory esistenti dentro la cartella 'root'.
	# Esplora ricorsivamente il contenuto di root, includendo le sue sottodirectory.
	existing = {p.name for p in root.rglob("*") if p.is_dir()}

	#	################################################################	#
	#	Scelta del nome della nuova sessione.
	#	CASO 1: Uso del file di configurazione.
	#	Trova il numero di versione successivo della stessa famiglia.

	if runtime_config.use_config_file():
		# Recupera la base del nome della sessione, rimuovendo il suffisso di versione (_vX)
		base = re.sub(
			pattern = r"(?:_v[0-9]+)+$",
			repl= "",
			string= runtime_config.launch.source_session_id
		)

		# Costruisce un’espressione regolare per riconoscere le versioni esistenti per la sessione 'base'.
		# Si utilizza re.escape() per trattare correttamente eventuali caratteri speciali presenti in 'base'.
		pattern = re.compile(re.escape(base) + r"_v([0-9]+)$")

		versions = [
			# Estrae il numero di versione dal match trovato e lo converte in intero.
			int(m.group(1))

			# Esamina ogni nome raccolto dalle directory esistenti.
			for name in existing

			# Filtra solo i nomi che corrispondono al 'pattern' delle versioni.
			# Esempio: con base "abc_v1" OK, mentre "abc_v1_extra" "abc_backup_v2" NO.
			if (m := pattern.fullmatch(name))
		]

		# Determina il numero di versione successivo in base alla versione massima esistente.
		# Se non ci sono versioni esistenti, inizia da "v2" (default=1 + 1).
		# Inoltre, la logica non considera eventuali versioni mancanti nella sequenza; es. se esistono "v1" e "v3", sceglie "v4", e non "v2".
		session_id = f"{base}_v{max(versions, default=1) + 1}"

	#	################################################################	#
	#	Scelta del nome della nuova sessione.
	#	CASO 2: Nessun file di configurazione disponibile.
	#	Genera l’identificativo della nuova esecuzione a partire dal timestamp di inizio.

	else:
		session_id = datetime.fromtimestamp(start_time).strftime("%Y-%m-%d_%H-%M")

	#	################################################################	#
	#	Creazione della directory della nuova sessione.

	# L'identificativo della nuova sessione non deve essere già occupato.
	# Per il ramo che crea una nuova versione, questo controllo è ridondante.
	if session_id in existing:
		raise ValueError(
			f"L'esperimento '{session_id}' esiste già. \n"
			"Aspetta un minuto prima di eseguire un nuovo esperimento."
		)
	
	destination = root / Path(
		f"{dataset_dir_str}/"
		f"sample{session_config.kfold.sub_sample_ratio * 100:g}/"
		f"{session_config.model.name}/"
		f"{session_id}"
	)

	try:
		destination.mkdir(parents=True, exist_ok=False)
	except FileExistsError:
		raise FileExistsError(
			f"La directory dei risultati '{destination}' esiste già. \n"
			"Aspetta un minuto prima di eseguire un nuovo esperimento."
		)

	return session_id, destination

	# end

def resolve_checkpoint_session(execution_config: ExecutionConfig) -> tuple[Path, list]:
	"""Verifica la disponibilità dei checkpoint della sessione di training
	e confronta l'ambiente di esecuzione corrente con quello salvato nella configurazione.

	Args:
		execution_config (ExecutionConfig): Configurazione dei parametri di esecuzione per l'esperimento corrente.

	Raises:
		FileNotFoundError: Se uno o più checkpoint della sessione di training sono mancanti.
		UserWarning: Se l'ambiente di esecuzione corrente non è compatibile con quello salvato nella configurazione.

	Returns:
		Path: Percorso della directory contenente i checkpoint della sessione di training, o None se non applicabile.
	"""

	checkpoint_dir = find_session_config(runtime_config.launch.source_session_id).parent
	fold_metrics_path = checkpoint_dir / "cv_report" / "fold_metrics.csv"

	#	############################################################	#
	#	Recupera l'insieme dei fold saltati dal report dei fold della sessione originale di training.

	skipped_folds = set()

	if fold_metrics_path.is_file():
		report_df = pd.read_csv(
			fold_metrics_path,
			usecols=["fold_index", "status"],
		)

		skipped_folds = set(
			report_df.loc[
				report_df["status"] == "skipped",
				"fold_index",
			]
		)

		# end if

	#	############################################################	#
	#	Verifica la presenza dei checkpoint per ciascun fold del dataset.

	missing_indices = [
		checkpoint_dir / f"fold{i}" / "model.pth"
		for i in range(session_config.kfold.test_folds)
		if (
			not (checkpoint_dir / f"fold{i}" / "model.pth").is_file()
			and i not in skipped_folds
		)
	]

	if missing_indices:
		raise FileNotFoundError(
			"Checkpoint mancanti nella sessione di training: \n"
			+ "\n".join(f"{i+1}: \t{str(m)}" for i, m in enumerate(missing_indices))
		)
	
	#	############################################################	#
	#	Verifica la compatibilità dell'ambiente di esecuzione.

	checkpoint_execution = ExecutionConfig.from_json(checkpoint_dir / "config.json")
	source_environment = (
		checkpoint_execution.classical_device, checkpoint_execution.classical_dtype,
		checkpoint_execution.quantum_device, checkpoint_execution.quantum_dtype,
	)
	current_environment = (
		execution_config.classical_device, execution_config.classical_dtype,
		execution_config.quantum_device, execution_config.quantum_dtype,
	)

	if source_environment != current_environment:
		warnings.warn(
			"\nLa configurazione attuale della macchina non è compatibile con quella salvata nel file di configurazione: \n"
			f"Sorgente: {source_environment}. Corrente: {current_environment} \n"
			"Si procederà con il caricamento dei pesi su CPU e la copia nei moduli già collocati. \n"
			"Non è garantita l'equivalenza numerica bit-a-bit.",
			UserWarning, stacklevel=2,
		)

	# Restituisce la directory dei checkpoint se i controlli precedenti sono stati superati.
	return checkpoint_dir, list(skipped_folds)

	# end

#	####################################################################	#
#	Configurazione dei componenti di addestramento.

def init_model(device, dtype, fold_index: int, num_classes: int, input_shape: tuple):
	"""Inizializza e restituisce il modello selezionato. Il blocco classico utilizza il dispositivo e la precisione specificati, mentre il blocco quantum utilizza CPU/float64.

	Args:
		device: Dispositivo della parte classica (CPU, GPU o MPS).
		dtype: Precisione numerica per la parte classica.
		fold_index (int): Indice del fold corrente per la cross-validation.
		num_classes (int): Numero di classi per la classificazione.
		input_shape (tuple): La forma dell'input del modello (height, width).

	Returns:
		Il modello inizializzato.
	"""

	#	################################################################	#
	#	Configurazione del seed per la riproducibilità.

	import os
	os.environ['PYTHONHASHSEED'] = str(runtime_config.launch.random_seed)

	# Si calcola il seed specifico per il fold corrente.
	fold_seed = runtime_config.launch.random_seed + fold_index

	random.seed(fold_seed)
	np.random.seed(fold_seed)

	torch.manual_seed(fold_seed)
	torch.cuda.manual_seed(fold_seed)
	torch.cuda.manual_seed_all(fold_seed)

	torch.backends.cudnn.deterministic = True
	torch.backends.cudnn.benchmark = False

	#	################################################################	#
	#	Scelta e istanziazione del modello.

	height, width = input_shape

	if session_config.model.is_legacy and session_config.model.is_flowpic:
		raise NotImplementedError(
			"Errore nel caricamento del modello. \n"
			"I modelli legacy non supportano input di tipo 'flowpic'.",
		)

	if not session_config.model.is_legacy:
		model : _BaseModel = select_model(
			num_classes, fold_seed, input_shape,
			session_config, runtime_config
		)

	elif session_config.model.is_legacy:
		model = select_model_legacy(
			model_name=session_config.model.name,
			n_features=width,
			n_packets=height,
			num_classes=num_classes,
			n_layers=session_config.model.quantum.q_layers,
			n_qubits=session_config.model.quantum.n_qubits,
			n_shots=session_config.model.quantum.n_shots,
			dev_name=session_config.model.quantum.simulator,
			random_seed=runtime_config.launch.random_seed
		)

	# Inizializzazione classica su CPU nella precisione richiesta.
	model = model.to(device="cpu", dtype=dtype)

	# Inizializzazione dei pesi del modello.
	model.apply(weight_init)

	# Applica il mascheramento del padding, se richiesto e se supportato dal modello.
	if hasattr(model, "apply_length_mask"):
		model.apply_length_mask = session_config.preprocessing.apply_length_mask

	# Trasferimento dei blocchi del modello sul dispositivo selezionato.
	for name, block in model.named_children():
		if model.is_quantum and name == "processing_block":
			block.to(device="cpu", dtype=torch.float64)
		else:
			block.to(device=device, dtype=dtype)

	return model

	# end

def build_optimizer(model):
	"""Costruisce l'ottimizzatore in base alla selezione dell'utente.

	Args:
		model (nn.Module): Modello da ottimizzare.

	Raises:
		ValueError: Se il tipo di ottimizzatore selezionato non è supportato.

	Returns:
		L'ottimizzatore costruito in base alla selezione dell'utente.
	"""

	def get_optimizer_params(names: list):
		ret = {}

		if 'lr' in names:
			ret['lr'] = session_config.optimizer.learning_rate
		if 'weight_decay' in names:
			ret['weight_decay'] = session_config.optimizer.weight_decay
		if 'eps' in names:
			ret['eps'] = session_config.optimizer.epsilon
		if 'momentum' in names:
			ret['momentum'] = session_config.optimizer.momentum
		if 'betas' in names:
			ret['betas'] = (
				session_config.optimizer.beta1,
				session_config.optimizer.beta2
			)
		if 'alpha' in names:
			ret['alpha'] = session_config.optimizer.alpha

		return ret

		# end

	if session_config.optimizer.name == 'Adam':
		optimizer = torch.optim.Adam(
			model.parameters(),
			**get_optimizer_params(['lr', 'eps', 'betas']),
		)

	elif session_config.optimizer.name == 'AdamW':
		optimizer = torch.optim.AdamW(
			model.parameters(),
			**get_optimizer_params(['lr', 'weight_decay', 'eps', 'betas']),
		)

	elif session_config.optimizer.name == 'SGD':
		optimizer = torch.optim.SGD(
			model.parameters(),
			**get_optimizer_params(['lr', 'weight_decay', 'momentum'])
		)

	elif session_config.optimizer.name == 'RMSprop':
		optimizer = torch.optim.RMSprop(
			model.parameters(),
			**get_optimizer_params(['lr', 'weight_decay', 'eps', 'momentum', 'alpha'])
		)

	else:
		# Controllo già eseguito in configuration.py
		pass

	return optimizer

	# end

def build_scheduler(optimizer, train_loader):
	"""Costruisce lo scheduler di apprendimento in base alla selezione dell'utente.

	Args:
		optimizer (torch.optim.Optimizer): Ottimizzatore da associare allo scheduler.
		train_loader (torch.utils.data.DataLoader): DataLoader del set di addestramento.

	Raises:
		ValueError: Se il tipo di scheduler selezionato non è supportato.

	Returns:
		Lo scheduler di apprendimento costruito in base alla selezione dell'utente,
		oppure None se 'NoSched' è selezionato.
	"""

	lr_sched = None

	if session_config.scheduler.name == 'OneCycleSched':
		lr_sched = torch.optim.lr_scheduler.OneCycleLR(
			optimizer,
			max_lr=session_config.scheduler.max_lr,
			steps_per_epoch=len(train_loader),
			epochs=session_config.fit.training.epochs
		)

	elif session_config.scheduler.name == 'LinearSched':
		lr_sched = torch.optim.lr_scheduler.LinearLR(
			optimizer,
			start_factor=session_config.scheduler.start_factor,
			total_iters=session_config.fit.training.epochs
		)

	elif session_config.scheduler.name == 'StepSched':
		lr_sched = torch.optim.lr_scheduler.StepLR(
			optimizer,
			step_size=session_config.scheduler.step_size,
			gamma=session_config.scheduler.gamma
		)

	elif session_config.scheduler.name == 'NoSched':
		lr_sched = None

	else:
		# Controllo già eseguito in configuration.py
		pass

	return lr_sched

	# end

def build_loss_function(
		y_train : torch.Tensor,
		num_classes : int,
		device : torch.device,
		dtype: torch.dtype,
	) -> nn.Module:
	"""Costruisce la funzione di loss in base alla selezione dell'utente.

	Args:
		y_train (torch.Tensor): Tensor contenente le etichette di addestramento.
		num_classes (int): Numero totale di classi.
		device (torch.device): Il device su cui eseguire i calcoli.
		dtype (torch.dtype): Il tipo di dato da utilizzare per i tensori.

	Raises:
		ValueError: Se il tipo di loss selezionato non è supportato.
		ValueError: Se il tipo di alpha per la Focal Loss non è supportato.

	Returns:
		nn.Module: La funzione di loss costruita.
	"""

	def compute_class_weights() -> torch.FloatTensor:
		""" Calcola i pesi di classe per il bilanciamento del dataset. """

		y = np.asarray(y_train.cpu() if torch.is_tensor(y_train) else y_train).astype(int)
		counts = np.bincount(y, minlength=num_classes)
		weights = np.where(counts > 0, len(y) / (num_classes * np.maximum(counts, 1)), 1.0)

		return torch.tensor(
			weights,
			dtype=dtype,
			device=device
		)

		# end

	if session_config.fit.loss.name == "CrossEntropy":
		return nn.CrossEntropyLoss()

	elif session_config.fit.loss.name == "WeightedCrossEntropy":
		w = compute_class_weights().to(device)
		return nn.CrossEntropyLoss(weight=w)

	elif session_config.fit.loss.name == "Focal":
		if session_config.fit.loss.alpha == "class_weights":
			alpha_tensor = compute_class_weights()
		elif session_config.fit.loss.alpha == "uniform":
			alpha_tensor = torch.ones(
				num_classes,
				dtype=dtype,
				device=device
			)
		else:
			# Controllo già eseguito in configuration.py
			pass

		return torch.hub.load(
			'adeelh/pytorch-multi-class-focal-loss',
			model='FocalLoss',
			alpha=alpha_tensor, gamma=session_config.fit.loss.focal_gamma,
			reduction='mean',
			force_reload=False
		)

	else:
		# Controllo già eseguito in configuration.py
		pass

	# end

#	####################################################################	#
#	Stampa e recupero delle informazioni sul modello e sui parametri.

def get_model_info(model) -> str:
	"""Restituisce le informazioni sul modello, tra cui il nome della classe del modello, il numero di parametri addestrabili e la struttura interna dei suoi livelli.

	Args:
		model: Il modello di cui ottenere le informazioni.

	Returns:
		str: Le informazioni sul modello come stringa.
	"""

	params_df = pd.DataFrame([
		(name, tuple(p.shape), p.numel())
		for name, p in model.named_parameters()
	], columns=["Name", "Shape", "Params"])

	input_str = \
		f"{model.input_kind}, {model.input_height}x{model.input_width}" \
		if not model.is_legacy \
		else f"{session_config.model.input_kind}, {model.n_packets}x{model.n_features}"

	return (
		"Informazioni sul dataset: \n"
		f"[DATASET] {runtime_config.launch.dataset} | Classes: {model.num_classes} \n\n"

		"Modello selezionato: \n"
		f"{session_config.model!r} \n"
		f"[INPUT] {input_str} \n\n"

		"Struttura interna: \n"
		f"{str(model)} \n\n"

		f"Numero totale di parametri addestrabili: {params_df['Params'].sum():,} \n"
		"Parametri dei livelli: \n"
		f"{params_df.to_string(index=False)} \n"
	)

	# end

def load_source_history(checkpoint_dir, fold_index):
	"""Carica lo storico dell'addestramento da un file CSV, se disponibile, e determina l'epoca migliore in base alla metrica monitorata.

	Args:
		checkpoint_dir (Path): Directory dei checkpoint da cui caricare eventuali artefatti precedenti.
		fold_index (int): Indice del fold per cui caricare lo storico.

	Raises:
		ValueError: Se lo storico è incompleto o vuoto.
		ValueError: Se lo storico non è valido (epoche duplicate o valori non finiti).
		ValueError: Se le epoche non sono consecutive.

	Returns:
		tuple[pd.DataFrame | None, int | None, float | None, str]: Una tupla contenente lo storico dell'addestramento come DataFrame, l'epoca e il punteggio migliori, e la metrica monitorata. Se il CSV non esiste, i primi tre valori sono None.
	"""

	#	################################################################	#
	#	Inizializzazione

	best_epoch = None
	best_score = None

	checkpoint_session = SessionConfig.from_json(checkpoint_dir / "config.json")
	metric = checkpoint_session.fit.training.monitored_metric
	delta = checkpoint_session.fit.training.min_delta

	path = checkpoint_dir / f"fold{fold_index}" / "training_history.csv"

	#	################################################################	#
	#	CASO SPECIALE: storico di addestramento non disponibile.
	#	È il caso previsto quando il training originale era stato eseguito con save_output disabilitato.

	if not path.is_file():
		print(
			f"Storico non disponibile in {path}. \n"
			"Non è possibile rigenerare i grafici di addestramento."
		)
		return None, None, None, metric

	#	################################################################	#
	#	Caricamento e validazione dello storico di addestramento.

	history = pd.read_csv(path)
	required = {
		"epoch", "time",
		"train_loss", "train_accuracy",
		"val_loss", "val_accuracy"
	}

	checks_map = {
		history.empty: "Ricevuto storico vuoto.",
		history["epoch"].duplicated().any(): "Lo storico contiene epoche duplicate.",
		history["epoch"].tolist() != list(range(1, len(history) + 1)): "Lo storico contiene epoche non consecutive.",
		not required.issubset(history.columns): "Ricevuto storico incompleto.",
		not np.isfinite(history[list(required)].to_numpy(dtype=float)).all(): "Ricevuto storico non valido.",
		metric == "val_macrof1" and "val_macrof1" not in history.columns: "Lo storico non contiene la metrica 'val_macrof1'."
	}

	for test, message in checks_map.items():
		if test:
			raise ValueError(
				f"Errore nel caricamento dello storico di addestramento: {path} \n"
				f"{message}"
			)

	#	################################################################	#
	#	Selezione dell'epoca migliore in base alla metrica monitorata.

	for row in history.to_dict("records"):
		score = float(row[metric])
		if best_epoch is None or (score < best_score - delta if metric == "val_loss" else score > best_score + delta):
			best_epoch, best_score = int(row["epoch"]), score

	return history, best_epoch, best_score, metric

	# end

#	####################################################################	#
#	Main

def main(terminal_log: TerminalLog):

	#	-----------------------------------------------------------------	#
	#	Inizio dell'elaborazione.

	total_start_time = time.time()
	print(f"\nInizio elaborazione.")
	print(f"Orario corrente: {datetime.fromtimestamp(total_start_time).strftime('%Y-%m-%d_%H:%M:%S')}")

	#	-----------------------------------------------------------------	#
	# 	Calcolo dei parametri di esecuzione.

	# Identificatore della sessione corrente e directory di output corrispondente.
	session_id, output_dir = allocate_session(total_start_time)

	# Salvataggio del comando Python dell'esperimento.
	atomic_dump_command(output_dir / "command.log")

	device = runtime_config.launch.resolve_device()
	dtype = runtime_config.launch.resolve_dtype()

	execution_config = ExecutionConfig.from_args(session_id, device, dtype)

	# Percorso per il log del terminale.
	terminal_log_path = output_dir / "terminal.log"
	terminal_log.attach(terminal_log_path)

	# Percorso per i file di output relativi alle informazioni sul modello.
	model_info_path = output_dir / "model_info.txt"
	q_plot_path = output_dir / "quantum_circuit.png"

	# Percorso per il file di configurazione.
	config_path = output_dir / "config.json"

	# Percorso per il report della cross-validation.
	report_dir = output_dir / "cv_report"

	# Stampa le configurazioni correnti.
	print(
		f"\n{session_config!r}" + "\n\n"
		f"{runtime_config!r}" + "\n\n"
		f"{execution_config!r}"
	)

	#	-----------------------------------------------------------------	#
	#	Verifica e salvataggio dei parametri nel file di configurazione.

	if not runtime_config.launch.exec_mode_train and runtime_config.use_config_file():
		checkpoint_dir, skipped_folds = resolve_checkpoint_session(execution_config)
	else:
		checkpoint_dir = None
		skipped_folds = []

	atomic_dump_json(
		config_path,
		{
			"execution": asdict(execution_config),
			**asdict(runtime_config),
			**asdict(session_config),
		}
	)

	del execution_config

	print(f"\nDirectory dei risultati per la sessione corrente: {output_dir}")
	print(f"\nPercorso del file di configurazione per la sessione corrente: {config_path}")

	if runtime_config.flags.save_output:
		print(f"\nDirectory del report finale della cross-validation: {report_dir}")

	if checkpoint_dir is not None:
		print(f"\nDirectory dei checkpoint della sessione di origine: {checkpoint_dir}")

	#	-----------------------------------------------------------------	#
	#	Caricamento o generazione (opzionale) del dataset.
	#	Riduzione del dataset (opzionale).
	#	Generazione, verifica e salvataggio delle etichette per le classi del dataset.
	# 	Generazione e verifica degli split per la cross-validation.

	# Percorso del file di output per la mappatura delle etichette.
	labels_map_path = output_dir / "labels_map.json"

	# Percorso del file JSON contenente la mappatura di riferimento delle etichette, se disponibile.
	reference_labels_path = checkpoint_dir / "labels_map.json" if checkpoint_dir is not None else None

	# Percorso completo del dataset da caricare.
	dataset_path = Path(
		"Dataset",
		Path(runtime_config.launch.dataset).parent
		if not session_config.model.is_flowpic
		else get_flowpic_dir()
	)

	folds, class_names, input_shape, prepare_fold = prepare_data_pipeline(
		dataset_path, labels_map_path, reference_labels_path,
		device, dtype,
		session_config, runtime_config,
	)

	num_classes = len(class_names)
	class_ids = np.arange(num_classes)

	print(f"\nNumero di classi: {num_classes}")
	print(f"Etichette delle classi generate: {sorted(class_names)}\n")
	print(f"\nNumero di fold pianificati: {len(folds)}")

	#	-----------------------------------------------------------------	#
	#	Inizio del training / testing loop per ogni fold del dataset.

	print(f"\n#  {'-'*20}  #")

	# Crea un rapporto completo della cross-validation solo se save_output=True.
	cv_report = CrossValidationReport(folds, class_names, runtime_config.flags.save_output)

	for fold_index in range(len(folds)):

		#	-------------------------------------------------------------	#
		#	Verifica se il fold corrente deve essere saltato.

		if fold_index in skipped_folds:
			print(f"\nLo stato del 'fold{fold_index}' dal report originale è 'skipped'.")

			cv_report.skip_fold(
				fold_index, "skipped_in_source_session",
				activated=runtime_config.flags.save_output
			)
			
			print(f"\n#  {'-'*20}  #")

			continue

			# end if

		fold_start_time = time.time()
		print(f"\nInizio elaborazione del fold {fold_index + 1}/{len(folds)}")
		print(f"Orario corrente: {datetime.fromtimestamp(fold_start_time).strftime('%Y-%m-%d_%H:%M:%S')}")

		#	-------------------------------------------------------------	#
		#	Creazione dei percorsi dei file di output.

		fold_results_dir = get_fold_directory(output_dir, fold_index)

		#	Creazione della directory dei risultati per il fold selezionato.
		#	Vale solo per la modalità di addestramento o se è abilitato il salvataggio dell'output.
		#	Quando la modalità di valutazione è attiva ma non si vuole salvare l'output, la directory non viene creata.
		if runtime_config.launch.exec_mode_train or runtime_config.flags.save_output:
			fold_results_dir.mkdir(parents=True, exist_ok=False)

		print(f"Directory dei risultati per il fold selezionato: {fold_results_dir}")

		# Gli artefatti del modello sono scritti durante il training oppure letti dalla sessione sorgente durante la valutazione.
		artifact_dir = (
			fold_results_dir
			if runtime_config.launch.exec_mode_train
			else checkpoint_dir / f"fold{fold_index}"
		)

		# Creazione dei percorsi degli artefatti legati al modello.
		fold_model_path = artifact_dir / "model.pth"
		fold_scaler_path = artifact_dir / "scaler.pkl"
		fold_splits_path = artifact_dir / "split_indices.npz"

		# Creazione dei percorsi di grafici, tabelle e report.
		fold_confusion_matrix_path = fold_results_dir / "confusion_matrix.png"
		fold_history_path = fold_results_dir / "training_history.csv"
		fold_plots_path = fold_results_dir / "train_val_plots.png"
		fold_predictions_path = fold_results_dir / "predictions_test.csv"
		fold_report_path = fold_results_dir / "classification_report.txt"

		#	------------------------------------------------------------	#
		#	Calcolo degli indici di suddivisione del dataset in Train / Val / Test.
		#	Verifica e salvataggio degli indici di split.
		#	Costruzione dell'oggetto Dataset per PyTorch.
		#	Costruzione dei DataLoader per PyTorch.
		#	Verifica della lunghezza dei Loader.
		
		indices, loaders = prepare_fold(
			fold_index, artifact_dir,

			# Salva su disco gli artefatti del fold corrente solo se la cartella del fold esiste, cioè in training o con save_output=True.
			fold_results_dir \
			if not runtime_config.launch.exec_mode_train and runtime_config.flags.save_output
			else None
		)

		train_indices, val_indices, test_indices = indices
		train_loader, val_loader, test_loader = loaders

		# Inizio della registrazione del fold corrente nel report di cross-validation.
		cv_report.start_fold(
			fold_index, train_indices, val_indices, test_indices,
			activated=runtime_config.flags.save_output
		)

		#	------------------------------------------------------------	#
		#	Inizializzazione del modello.

		model = init_model(device, dtype, fold_index, num_classes, input_shape)

		# Stampa e salvataggio delle informazioni sul modello.
		if fold_index == 0:
			model_info = get_model_info(model)
			runtime_config.debug_print(model_info)

			if runtime_config.flags.save_output:
				with open(model_info_path, "w", encoding="utf-8") as f:
					f.write(model_info)

			# end if

		# Visualizzazione e salvataggio del circuito quantistico.
		if model.is_quantum and runtime_config.flags.save_output:
			q_plot = draw_quantum_circuit(model)
			
			q_plot.set_size_inches(6, 7.5)
			q_plot.suptitle("Quantum Circuit")
			
			q_plot.savefig(q_plot_path, bbox_inches='tight', pad_inches=0.2,)
			print(f"\nCircuito quantistico salvato in {q_plot_path}")

			if runtime_config.flags.debug:
				q_plot.show()

		#	------------------------------------------------------------	#
		#	Inizializzazione dei parametri di checkpoint.

		# Si recupera la metrica di checkpoint dai parametri di sessione.
		# Se è disponibile un checkpoint precedente, la metrica verrà aggiornata di conseguenza.
		checkpoint_metric = session_config.fit.training.monitored_metric

		# Si inizializzano a None per motivi di compatibilità.
		# Si aggiornano successivamente se la modalità di addestramento è abilitata.
		criterion = None
		train_history_df = None
		best_epoch = None
		best_score = None

		fold_training_seconds = None
		fold_training_interrupted = None
		fold_skip_reason = "no_completed_epoch"

		#	------------------------------------------------------------	#
		#	Valutazione del modello.

		if not runtime_config.launch.exec_mode_train:
			print(f"\nCaricamento pesi per il modello per la valutazione da: {fold_model_path}")
			print("Il modello non verrà addestrato, ma solo valutato sul test set.")

			# Si caricano i pesi salvati del modello dalla directory di output specificata.
			weights = torch.load(fold_model_path, map_location="cpu", weights_only=True)

			legacy_class = is_legacy_checkpoint(weights)
			# print(f"Legacy configuration: {legacy_class}, {session_config.model.is_legacy}")

			# Possibili combinazioni:
			# FALSE, FALSE -> FALSE
			# I pesi caricati non contengono layer legacy e il modello corrente non è in modalità legacy.
			# FALSE, TRUE -> ERRORE
			# I pesi caricati non contengono layer legacy e il modello corrente è in modalità legacy.
			# TRUE, FALSE -> TRUE
			# I pesi caricati contengono layer legacy e il modello corrente non è in modalità legacy.
			# TRUE, TRUE -> FALSE
			# I pesi caricati contengono layer legacy e il modello corrente è in modalità legacy.

			if not legacy_class and session_config.model.is_legacy:
				raise ValueError(
					"Errore nel caricamento dei pesi: \n"
					"I pesi non contengono layer legacy ma è stato selezionato un modello legacy. \n"
					"Riprova con --no-model.is_legacy."
				)

			# La migrazione dei pesi è necessaria solo se nel checkpoint ci sono layer non compatibili con il formato corrente.
			# La verifica viene eseguita direttamente all'interno di questa funzione.
			if legacy_class and not session_config.model.is_legacy:
				weights = migrate_legacy_weights(weights)

			# Nei checkpoint più recenti, il layer 'logit_scale' potrebbe essere mancante.
			# Si utilizza il valore 1.0 per preservare il comportamento originale del modello senza riscalamento.
			if not session_config.model.is_legacy:
				runtime_config.debug_print("Aggiunta del layer 'logit_scale' con valore 1.0.")
				weights = add_missing_logit_scale(model, weights, value=1.0)

			# Per checkpoint addestrati con BatchNorm2d al posto di GroupNorm.
			replaced = swap_groupnorm_to_batchnorm(model, weights)
			if replaced:
				runtime_config.debug_print(
					"Normalizzazione ripristinata a BatchNorm2d. \n"
					f"Layer sostituiti: {replaced}"
				)

			# Verifica la compatibilità tra il modello corrente e i pesi salvati.
			check_model_compatibility(model, weights)

			# Carica i pesi nel modello corrente e stampa l'esito del caricamento.
			load_result = model.load_state_dict(weights)
			print(f"\nEsito caricamento: {load_result}")
			print("Pesi del modello caricati correttamente.\n")

			# Si imposta il modello in modalità di valutazione.
			# Vedi training_functions.py per ulteriori dettagli.
			model.eval()

			# Se è abilitato il salvataggio dell'output, prova a caricare lo storico di addestramento dal checkpoint.
			if runtime_config.flags.save_output:

				train_history_df, \
				best_epoch, \
				best_score, \
				checkpoint_metric = load_source_history(checkpoint_dir, fold_index)

				# Verifica e salva lo storico delle metriche di addestramento nella cartella dell'esperimento corrente.
				if train_history_df is not None:
					train_history_df.to_csv(fold_history_path, index=False, float_format="%.8f")

				# end if

		#	------------------------------------------------------------	#
		#	Addestramento del modello.

		elif runtime_config.launch.exec_mode_train:

			#	--------------------------------------------------------	#
			#	Configurazione dei componenti di addestramento.

			optimizer = build_optimizer(model)
			if optimizer is None:
				raise ValueError("L'ottimizzatore non è stato creato correttamente.")

			lr_sched = build_scheduler(optimizer, train_loader)
			if lr_sched is None and session_config.scheduler.name != "NoSched":
				raise ValueError("Lo scheduler non è stato creato correttamente.")

			criterion = build_loss_function(
				train_loader.dataset.y, num_classes, device,
				model.classifier.weight.dtype,
			)
			if criterion is None:
				raise ValueError("La funzione di loss non è stata creata correttamente.")

			#	--------------------------------------------------------	#
			#	Esecuzione del loop di addestramento.

			print(f"\n#  {'+'*10}  #")

			training_start_time = time.time()
			print(
				f"\nAddestramento iniziato.\n"
				"Orario corrente: "
				f"{datetime.fromtimestamp(training_start_time).strftime('%Y-%m-%d_%H:%M:%S')}\n"
				f"[SAMPLES] Training: {len(train_loader.dataset)} in {len(train_loader)} batches"
				f" | Validation: {len(val_loader.dataset)} in {len(val_loader)} batches"
				f" | Classes: {model.num_classes}"
			)

			cv_training_start = time.perf_counter()

			try:
				model, train_history_df, \
				best_epoch, best_score, interrupted = train_model(
					model, device,
					train_loader, val_loader,
					optimizer, lr_sched, criterion,
					fold_model_path,
					session_config
				)

			except Exception as e:
				interrupted = True
				best_epoch = None
				best_score = None

				print(
					"Errore durante l'addestramento: \n"
					f"{traceback.format_exc()}"
				)
				fold_skip_reason = "training_error"

				# end try-except

			fold_training_seconds = check_seconds(time.perf_counter() - cv_training_start, "training")
			fold_training_interrupted = bool(interrupted)

			training_end_time = time.time()
			print(
				f"\nAddestramento {'interrotto' if interrupted else 'completato'}. \n"
				f"Orario corrente: "
				f"{datetime.fromtimestamp(training_end_time).strftime('%Y-%m-%d_%H:%M:%S')} \n"
				f"Tempo di elaborazione: "
				f"{parse_seconds(training_end_time - training_start_time)} \n"
			)

			print(f"\n#  {'+'*10}  # \n")

			#	--------------------------------------------------------	#
			#	Verifica dei risultati del fold corrente.

			# Se il fold corrente non ha prodotto un checkpoint valido, salta direttamente al fold successivo.
			# In caso contrario, continua l'esecuzione del fold corrente.
			if best_epoch is None:

				fold_end_time = time.time()
				fold_duration = check_seconds(fold_end_time - fold_start_time, "fold")

				print("Non è stata completata alcuna epoca. Il test del fold sarà saltato.")

				# Rimuove la directory dei risultati del fold se non è stato creato un checkpoint valido.
				# Rimuove i file eventualmente già presenti nella directory del fold.
				for path in [fold_model_path, fold_scaler_path, fold_splits_path]:
					path.unlink(missing_ok=True)
				fold_results_dir.rmdir()
				print(f"Directory dei risultati del 'fold{fold_index}' rimossa.")

				cv_report.skip_fold(
					fold_index, fold_skip_reason,
					training_time_seconds=fold_training_seconds,
					fold_time_seconds=fold_duration,
					training_interrupted=fold_training_interrupted,
					activated=runtime_config.flags.save_output
				)

				skipped_folds.append(fold_index)
				plt.close("all")

				print(f"\nFine elaborazione del fold {fold_index + 1}/{len(folds)}")
				print(f"Orario corrente: {datetime.fromtimestamp(fold_end_time).strftime('%Y-%m-%d_%H:%M:%S')}")
				print(f"Tempo di elaborazione: {parse_seconds(fold_duration)}")

				print(f"\n#  {'-'*20}  #")

				continue

				# end if

			#	--------------------------------------------------------	#
			#	Verifica della correttezza della miglior epoca e del miglior punteggio.

			selected_row = train_history_df.loc[train_history_df["epoch"] == best_epoch]
			if len(selected_row) != 1:
				raise RuntimeError(
					f"L'epoca del checkpoint ({best_epoch}) "
					"non è identificata univocamente nello storico."
				)

			history_score = float(selected_row.iloc[0][session_config.fit.training.monitored_metric])
			if not np.isclose(history_score, best_score):
				raise RuntimeError(
					f"Il punteggio nello storico ({history_score:.2f}) "
					f"non corrisponde al miglior punteggio ({best_score:.2f})."
				)
			
			# Salva lo storico delle metriche di addestramento e validazione in un file CSV.
			if runtime_config.flags.save_output:

				train_history_df.to_csv(
					fold_history_path,
					index=False,
					lineterminator="\n",
					float_format="%.8f"
				)

				print(f"\nStorico delle metriche salvato in {fold_history_path}")

			# end exec_mode_train

		#	------------------------------------------------------------	#
		#	Costruzione del soft-output per il Test set.

		# Keys: [FlowID, Actual, Predicted, Soft-output]
		test_output = test_model(
			model, device,
			test_loader,
			criterion,
		)

		if not {"Actual", "Predicted", "FlowID"}.issubset(test_output.predictions):
			raise RuntimeError(
				f"Errore nel calcolo delle predizioni sul Test set per il 'fold{fold_index}': "
				"colonne richieste mancanti. \n"
				"Atteso: ['Actual', 'Predicted', 'FlowID'] \n"
				"Ricevuto: " + ", ".join(test_output.predictions.columns)
			)

		if not np.array_equal(test_output.predictions["Actual"].to_numpy(), test_loader.dataset.y):
			raise ValueError(
				f"Errore nel calcolo delle predizioni sul Test set per il 'fold{fold_index}': "
				"Le etichette del Test set non corrispondono a quelle originali."
			)

		if runtime_config.flags.save_output:

			test_output.predictions.to_csv(
				fold_predictions_path,
				index=False,
				lineterminator="\n",
				float_format="%.8f"
			)

			print(f"\nPredizioni salvate in {fold_predictions_path}")

		#	------------------------------------------------------------	#
		#	Disegno dei grafici di loss / accuracy su Train / Val.

		if runtime_config.flags.save_output and train_history_df is not None and best_epoch is not None:

			score_text = \
				f"{best_score:.2f}%" \
				if checkpoint_metric == "val_accuracy" \
				else f"{best_score:.4f}"

			# Per motivi di compatibilità con versioni precedenti, controlla se la metrica 'val_macrof1' è presente nello storico.
			# Se la metrica 'val_macrof1' non è presente, non disegna il terzo grafico.
			has_macrof1 = "val_macrof1" in train_history_df.columns
			n_axes = 3 if has_macrof1 else 2

			fig, axes = plt.subplots(1, n_axes, figsize=(n_axes*6, 5), layout='constrained')
			
			fig.suptitle(
				"Metriche di addestramento | "
				f"Checkpoint: epoch {best_epoch} | "
				f"{checkpoint_metric}: {score_text}"
			)

			draw_train_val_plot(
				axes[0], "Loss",
				train_history_df["train_loss"].to_list(),
				train_history_df["val_loss"].to_list(),
				best_epoch,
			)

			draw_train_val_plot(
				axes[1], "Accuracy (%)",
				train_history_df["train_accuracy"].to_list(),
				train_history_df["val_accuracy"].to_list(),
				best_epoch,
			)

			if has_macrof1:
				draw_train_val_plot(
					axes[2], "Macro-F1 (%)",
					None, train_history_df["val_macrof1"].to_list(),
					best_epoch,
				)

			plt.savefig(fold_plots_path, bbox_inches='tight')
			print(f"\nGrafici salvati in {fold_plots_path}")

			if runtime_config.flags.debug:
				plt.show()

			# end save_output

		#	------------------------------------------------------------	#
		#	Calcolo della matrice di confusione per il Test set.

		if runtime_config.flags.save_output:

			cm = confusion_matrix(
				test_output.predictions["Actual"],
				test_output.predictions["Predicted"],
				labels=class_ids,
				normalize='true'
			)

			plt.figure(figsize=(10, 8))
			plt.tight_layout()
			plt.title(f"Matrice di confusione per fold{fold_index}")

			draw_confusion_matrix(cm, class_names)
			plt.savefig(fold_confusion_matrix_path, bbox_inches='tight')
			print(f"\nMatrice di confusione salvata in {fold_confusion_matrix_path}")

			if runtime_config.flags.debug:
				plt.show()

			# end save_output

		#	-------------------------------------------------------------	#
		#	Report di classificazione completo.

		if runtime_config.flags.save_output:
			report_text = classification_report(
				test_output.predictions["Actual"], test_output.predictions["Predicted"],
				target_names=class_names, labels=class_ids,
				digits=4, zero_division=0
			)

			print(f"\nReport di classificazione salvato in {fold_report_path}")

			with open(fold_report_path, "w") as f:
				f.write(report_text)

			# end save_output

		#	-------------------------------------------------------------	#
		#	Fine dell'elaborazione del fold corrente.

		plt.close("all")

		fold_end_time = time.time()
		fold_duration = check_seconds(fold_end_time - fold_start_time, "fold")

		cv_report.finalize_fold(
			fold_index, test_output,
			best_epoch= check_positive_int(best_epoch, "best_epoch", allow_none=True),
			monitored_metric= checkpoint_metric,
			best_validation_score= best_score,
			training_interrupted= fold_training_interrupted,
			training_time_seconds= fold_training_seconds,
			fold_time_seconds= fold_duration,
			activated=runtime_config.flags.save_output
		)

		print(f"\nFine elaborazione del fold {fold_index + 1}/{len(folds)}")
		print(f"Orario corrente: {datetime.fromtimestamp(fold_end_time).strftime('%Y-%m-%d_%H:%M:%S')}")
		print(f"Tempo di elaborazione: {parse_seconds(fold_duration)}")

		print(f"\n#  {'-'*20}  #")

		# end for fold_index, current_fold
	
	if runtime_config.flags.save_output:
		report_dir.mkdir(parents=True, exist_ok=True)
		cv_report.finalize_report(
			report_dir,
			activated=runtime_config.flags.save_output
		)

	#	-----------------------------------------------------------------	#
	#	Addestramento di un nuovo modello finale.

	# ...

	#	-----------------------------------------------------------------	#
	#	Terminazione dell'elaborazione principale.

	total_end_time = time.time()
	print(f"\nEsperimento '{session_id}' completato.")
	print(f"Orario d'inizio: {datetime.fromtimestamp(total_start_time).strftime('%Y-%m-%d_%H:%M:%S')}")
	print(f"Orario di fine: {datetime.fromtimestamp(total_end_time).strftime('%Y-%m-%d_%H:%M:%S')}")
	print(f"Tempo di elaborazione: {parse_seconds(total_end_time - total_start_time)}")

	return

	# end

if __name__ == "__main__":

	global session_config
	global runtime_config

	with TerminalLog() as terminal_log:
		try:

			# Lettura degli argomenti da linea di comando.
			args = parse_args()

			# Creazione degli oggetti con i parametri di sessione e runtime.
			session_config = SessionConfig.from_args(args)
			runtime_config = RuntimeConfig.from_args(args)

			# Esecuzione della funzione principale del programma.
			main(terminal_log)

		# La gestione delle eccezioni durante l'esecuzione del programma viene centralizzata qui.
		# Il traceback viene emesso una volta sola, sia a terminale sia nel log.
		except Exception:
			traceback.print_exc()
			exit(1)

	exit(0)

	# end
