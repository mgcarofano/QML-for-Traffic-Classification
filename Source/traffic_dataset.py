"""
	## traffic_dataset.py \n
	*di Mario Gabriele Carofano*

	---

	Modulo per il caricamento, la cache condivisa, il preprocessing e la preparazione dei dataset di traffico di rete mobile utilizzati nel progetto.

	Garantisce che tutti i branch del modello lavorino su un'unica popolazione di campioni e su un'unica suddivisione degli indici (train/validation/test), costruendo una sola volta ciascuna rappresentazione grezza richiesta da `sc.model.input_kinds` a partire dal file `.pickle` originale in `Dataset/originals/`. Gestisce la codifica globale delle etichette, l'eventuale sottocampionamento stratificato, la generazione degli split per holdout e cross-validation e la creazione dei `DataLoader` tramite `TrafficDataset` (unimodale) e `MultimodalTrafficDataset` (multimodale), entrambi compatibili con il `default_collate` di PyTorch.

	Le trasformazioni di preprocessing devono preservare la shape degli input (vincolo verificato esplicitamente in `apply_data_preprocessing()`), poiché le `input_shapes` passate ai modelli vengono ricavate dalle rappresentazioni grezze prima dello split.

	**Identificazione degli artefatti nella pipeline:** \n
		- Cache grezza
		Identificata da `input_kind` (es. `packets.npz`, `histograms_mtu<mtu>_bin<bin_size>.npz` dentro la cartella condivisa per i filtri attivi in `Dataset/caches/`).
		- Preprocessing
		Identificato da `branch.name` (strategia e mascheramento delle lunghezze isolati per ciascun branch).
		- Scaler
		Identificato da `fold + branch.name` (`fold{k}/scaler_{branch.name}.pkl`).
		- Modalità diagnostica
		Quando `rc.is_diagnostic` è `True` (`flows_to_inspect` valorizzato), vengono disabilitati sia la cache delle rappresentazioni sia il salvataggio di `labels_map.json`, `split_indices.npz` e `scaler_{branch.name}.pkl`.

	**Nota:** \n
	La cache grezza è indicizzata per rappresentazione richiesta e non per nome del branch, posizione o architettura del modello, consentendo di condividere gli stessi dati grezzi anche tra branch con strategie di preprocessing differenti. La costruzione dei batch è affidata al `DataLoader`, mentre il trasferimento dei tensori sui dispositivi di esecuzione resta a carico dei cicli di addestramento e valutazione.
"""

#	########################################################################	#
#	Librerie

import torch
import pickle
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import LabelEncoder
from sklearn.preprocessing import MinMaxScaler, FunctionTransformer
from sklearn.model_selection import train_test_split
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import Dataset, DataLoader

from Source.configuration import SessionConfig, RuntimeConfig
from Source.configuration import CrossValidationConfig, PreprocessingConfig
from Source.utils import \
	atomic_dump_json, \
	atomic_write, \
	atomic_dump_text, \
	check_integer_array, \
	check_positive_int, \
	custom_tqdm

#	########################################################################	#
#	Helper per la gestione delle rappresentazioni in cache.

def _build_cache_paths(sc: SessionConfig, rc: RuntimeConfig) -> tuple[Path, Path, Path, Path]:
	"""Costruisce i percorsi per la sorgente originale e per la cache condivisa.

	La struttura della cache:
	Dataset/caches/(rel_path)/(nome_originale)[_mindur<v>][_minpack<v>][_mindim<v>]/
		├── metadata.csv
		├── packets.npz
		└── histograms_mtu<mtu>_bin<bin_size>.npz
	
	dipende da:
	- nome_originale: il nome del dataset sorgente nella cartella /originals.
	- rel_path: il percorso relativo per raggiungere il dataset sorgente dalla radice /originals.
	- _mindur, _minpack, _mindim: filtri di traffico applicati ai flussi.
	- _mtu, _bin: indicano le dimensioni di rappresentazione degli istogrammi (solo per histograms.npz)

	Non dipende invece dal contenuto effettivo del file originale o dalla versione dell'algoritmo di conversione. Questo significa che sostituendo la procedura di elaborazione sul file .pickle (manualmente o modificando il framework) mantenendo lo stesso nome, la cache precedente potrebbe essere riutilizzata silenziosamente.
	
	Args:
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Raises:
		TypeError: Se 'sc' o 'rc' non sono istanze di SessionConfig e RuntimeConfig.
		ValueError: Se 'rc.launch.dataset' è vuoto, non punta a un file '.pickle', oppure non si trova dentro 'Dataset/originals'.

	Returns:
		tuple

	"""

	#	----------------------------------------------------------------	#
	#	Inizializzazione e validazione dei parametri.

	if not isinstance(sc, SessionConfig):
		raise TypeError(
			"Errore nella costruzione dei percorsi di cache: \n"
			f"Atteso 'SessionConfig', ricevuto '{type(sc).__name__}'."
		)

	if not isinstance(rc, RuntimeConfig):
		raise TypeError(
			"Errore nella costruzione dei percorsi di cache: \n"
			f"Atteso 'RuntimeConfig', ricevuto '{type(rc).__name__}'."
		)

	pickle_path = Path(rc.launch.dataset)
	if pickle_path.suffix != ".pickle":
		raise ValueError(
			"Errore nella costruzione dei percorsi di cache: \n"
			f"Atteso un file '.pickle', ricevuto: '{pickle_path}'."
		)

	#	----------------------------------------------------------------	#
	#	Costruzione della struttura della cache.

	originals_dir = Path("Dataset") / "originals"

	# Ricava la sotto-cartella relativa rispetto a Dataset/originals (es. 2019/app).
	try:
		rel_parent = pickle_path.parent.relative_to(originals_dir)
	except ValueError as error:
		raise ValueError(
			"Errore nella costruzione dei percorsi di cache: \n"
			f"Il dataset '{pickle_path}' deve trovarsi all'interno di '{originals_dir}'."
		) from error

	# Nome originale del file senza estensione '.pickle'.
	dataset_name = pickle_path.stem
	if not dataset_name:
		raise ValueError(
			"Errore nella costruzione dei percorsi di cache: \n"
			f"Impossibile determinare il nome del dataset da '{pickle_path}'."
		)

	#	----------------------------------------------------------------	#
	#	Calcolo dei filtri attivi in ordine deterministico.

	filters = sc.traffic.filters
	tokens = [dataset_name]

	if filters.min_duration is not None:
		tokens.append(f"mindur{filters.min_duration}")
	if filters.min_packets is not None:
		tokens.append(f"minpack{filters.min_packets}")
	if filters.min_dim is not None:
		tokens.append(f"mindim{filters.min_dim}")

	cache_dir = Path("Dataset") / "caches"
	cache_dir = cache_dir / rel_parent / "_".join(tokens)

	#	----------------------------------------------------------------	#
	#	Ritorno dei percorsi.

	meta_path = cache_dir / "metadata.csv"
	packets_path = cache_dir / "packets.npz"
	histograms_path = cache_dir / (
		f"histograms"
		f"_mtu{sc.traffic.mtu}"
		f"_bin{sc.traffic.bin_size}.npz"
	)

	return pickle_path, meta_path, packets_path, histograms_path

	# end

def _load_cached_representation(
		path: Path,
		kind: str,
		expected_flow_ids: np.ndarray,
	) -> np.ndarray:
	"""Carica una rappresentazione grezza dalla cache `.npz` verificandone la coerenza con `metadata.csv`.

	Args:
		path (Path): Percorso del file `.npz` della rappresentazione.
		kind (str): Nome della rappresentazione (`'packets'` o `'histograms'`).
		expected_flow_ids (np.ndarray): Vettore 1D di `FlowID` attesi da `metadata.csv`.

	Raises:
		ValueError: Se manca la chiave `'flow_ids'`, se i `FlowID` non coincidono con `metadata.csv` o se le lunghezze non sono allineate.

	Returns:
		np.ndarray: Array `float32` della rappresentazione caricata.
	"""

	with np.load(path, allow_pickle=False) as archive:
		if "flow_ids" not in archive:
			raise ValueError(
				f"Errore di coerenza nella cache '{kind}': \n"
				"Chiave 'flow_ids' mancante. Rigenera la cache per garantire la coerenza con 'metadata.csv'."
			)

		# Questo controllo permette di rilevare:
		# Permutazioni / riordinamenti silenziosi (es. stesso numero di righe, ma flussi in ordine diverso rispetto a metadata.csv);
		# Sostituzioni di popolazione con stessa cardinalità (es. un file packets.npz o histograms.npz che produce per caso lo stesso numero di flussi validi);
		# Errori parziali quando metadata.csv esiste già e uno dei .npz è stato rigenerato separatamente in un secondo momento.
		cached_flow_ids = archive["flow_ids"].astype(np.int64, copy=False)
		if not np.array_equal(cached_flow_ids, expected_flow_ids):
			raise ValueError(
				f"Errore di coerenza nella cache '{kind}': \n"
				"I 'FlowID' salvati nell'archivio non coincidono con 'metadata.csv'."
			)

		cached_data = archive["data"].astype(np.float32, copy=False)
		if len(cached_data) != len(cached_flow_ids):
			raise ValueError(
				f"Errore di coerenza nella cache '{kind}': \n"
				f"Numero di campioni ({len(cached_data)}) non allineato con i FlowID salvati in cache ({len(cached_flow_ids)})."
			)

		# end with 'archive'

	print(f"\nCaricata cache '{kind}' (shape={cached_data.shape}) da: {path}")
	return cached_data

	# end

def _save_cached_representation(
		path: Path,
		kind: str,
		data: np.ndarray,
		flow_ids: np.ndarray,
	) -> None:
	"""Salva in modo atomico una rappresentazione grezza e i relativi `FlowID` in un archivio `.npz`.

	Args:
		path (Path): Percorso di destinazione dell'archivio `.npz`.
		kind (str): Nome della rappresentazione (`'packets'` o `'histograms'`).
		data (np.ndarray): Array dei campioni della rappresentazione.
		flow_ids (np.ndarray): Vettore 1D di `FlowID` (`int64`) allineati ai campioni.
	"""

	atomic_write(
		path,
		lambda stream: np.savez_compressed(
			stream,
			data=data,
			flow_ids=flow_ids,
		),
	)

	print(f"\nSalvata cache '{kind}' (shape={data.shape}) in: {path}")

	# end

#	########################################################################	#
#	Funzioni di analisi e conversione del traffico di rete mobile

def remove_padding(
		flow: np.ndarray,
	) -> tuple[np.ndarray, np.ndarray]:
	"""Rimuove le righe di padding da un flusso.

	Args:
		flow (np.ndarray): Array 2D contenente le righe dei pacchetti del flusso.

	Returns:
		np.ndarray: Flusso senza righe di padding.
		np.ndarray: Array contenente le righe di padding identificate.
	"""

	# Crea una maschera che salva i metadati dei pacchetti che compaiono prima della prima riga di padding nel flusso.
	# Usando ".all(axis=1)" si identifica solo le righe interamente a -1, che sono inequivocabilmente padding.
	padding_mask = (flow == -1).all(axis=1)

	# Si tronca l'array al primo indice di padding trovato.
	padding_rows = np.where(padding_mask)[0]

	# Se esistono righe di padding, il taglio avviene al primo indice di padding;
	# altrimenti il flusso è completo (nessun padding) e si conservano tutte le T righe.
	cutoff = padding_rows[0] if len(padding_rows) > 0 else len(flow)
	real_rows = flow[:cutoff]

	return real_rows, padding_rows

	# end

def flow_debug(
		histograms: np.ndarray,
		metadata: pd.DataFrame,
		rc: RuntimeConfig,
	) -> None:

	"""Stampa informazioni di debug sui flussi specificati, se il flag di debug è attivo.
	Mostra le coordinate degli elementi non nulli, i valori e le statistiche di base
	come min, max, media, deviazione standard e somma.

	Args:
		histograms (np.ndarray): Array NumPy contenente gli istogrammi 2D (FlowPic).
		metadata (pd.DataFrame): DataFrame contenente i metadati dei flussi.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.
	"""

	if rc.launch.flows_to_inspect is None:
		return
	
	for fid in rc.launch.flows_to_inspect:

		flow_metadata = metadata.loc[metadata['FlowID'] == fid]

		if flow_metadata.empty:
			print(f"[DEBUG] Flusso n.{fid} non trovato.")
			continue

		did = flow_metadata['DatasetID'].values[0]
		flow = histograms[did][0]

		#	########################################################	#
		#	Stampa di shape e metadati del flusso

		print(f"\n[DEBUG] Elaborazione del flusso n.{fid}")

		print(f"\nShape: {histograms[did].shape}")
		print(f"Metadata:\n{flow_metadata.to_string(index=False)}")

		#	########################################################	#
		#	Stampa degli elementi non nulli
		#	Mostra le coordinate (riga, colonna) e il valore corrispondente.

		rows, cols = np.nonzero(flow)
		values = flow[rows, cols]

		print("\nCoordinate degli elementi non nulli:")
		for r, c, v in zip(rows, cols, values):
			print(f"[{r},{c}] = {v:.8f}", end=" | ")
		print()

		#	########################################################	#
		#	Stampa delle statistiche di base

		print(f"\nMin: {np.min(histograms[did]):.8f}")
		print(f"Max: {np.max(histograms[did]):.8f}")
		print(f"Mean: {np.mean(histograms[did]):.8f}")
		print(f"Std: {np.std(histograms[did]):.8f}")
		print(f"Sum: {np.sum(histograms[did]):.8f}")

		# end for fid

	# end

def mirage_pickle_converter(
		sc: SessionConfig,
		rc: RuntimeConfig,
		build_packets: bool = True,
		build_histograms: bool = True,
	) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
	
	""" Converte un file .pickle di traffico di rete nelle rappresentazioni grezze richieste dalla sessione (sequenze di pacchetti e/o istogrammi 2D FlowPic), applicando un'unica fase di filtraggio condivisa sull'intera popolazione di flussi.

	## Formato atteso del file .pickle
	-   PRIMA SCANSIONE
		Deve contenere una lista di array NumPy con la seguente struttura:
		- p         : una lista di np.ndarray di lunghezza N.
		- p[i]      : un np.ndarray di shape (T, 4), di tipo float64, dove T è il numero di pacchetti per flusso.
		- p[i][j]   : il j-esimo pacchetto dell'i-esimo flusso.
	-   SECONDA SCANSIONE
		Deve contenere un array NumPy di shape (N, ) di etichette dei flussi.
		Ogni etichetta rappresenta il nome dell'applicazione o dell'attività
		associata al flusso corrispondente.

	## Features per pacchetto
	- DIR                       : Direzione del pacchetto (0.0 = upstream, 1.0 = downstream).
	- PL (Packet Length)        : Dimensione del payload IP in byte.
	- WIN (TCP Window Size)     : Dimensione finestra TCP (0.0 per UDP).
	- IAT (Inter-Arrival Time)  : Tempo tra pacchetti consecutivi in microsecondi.

	Args:
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.
		build_packets (bool, optional): Se True, costruisce e include nel dizionario restituito la rappresentazione 'packets' dei flussi validi. Defaults to True.
		build_histograms (bool, optional): Se True, costruisce e include nel dizionario restituito la rappresentazione 'histograms' (istogrammi 2D FlowPic) dei flussi validi. Defaults to True.

	Returns:
		tuple[dict[str, np.ndarray], pd.DataFrame]:
			- **raw_inputs (dict[str, np.ndarray])**: Dizionario indicizzato per 'input_kind' contenente le sole rappresentazioni richieste:
				- `'packets'`: array float32 di shape (N, T, 4) (oppure (0, 0, 0) se nessun flusso valido).
				- `'histograms'`: array float32 di shape (N, 1, D, D), dove D = MTU // BIN_SIZE (oppure (0, 1, D, D) se nessun flusso valido).
			- **metadata (pd.DataFrame)**: DataFrame contenente i metadati dei flussi validi, con le colonne `"FlowID"`, `"DatasetID"`, `"Label"`, `"RealPackets"`.
	"""

	#	####################################################################	#
	#	INIZIALIZZAZIONE

	if rc.flags.debug:
		print(f"[DEBUG] Inizio conversione del file: {rc.launch.dataset}")

	raw_inputs = {}
	packets_dataset = []
	histograms_dataset = []

	flow_ids = []
	dataset_ids = []
	labels = []
	real_packets = []

	counter = {
		# Contatore dei flussi validi.
		"valid": 0,

		# Contatore dei flussi scartati perché non contengono pacchetti reali (solo padding).
		"no_real_packets": 0,

		# Contatore dei flussi scartati per durata/timestamp non validi.
		"invalid_duration": 0,

		# Contatore dei flussi scartati perché il padding non è correttamente disposto in coda.
		"invalid_padding": 0,

		# Contatore dei flussi scartati per dimensioni dei pacchetti non valide (NaN/Inf o negative).
		"invalid_sizes": 0,

		# Contatore dei flussi scartati per numero di pacchetti insufficiente.
		"insufficient_packets": 0,

		# Contatore dei flussi scartati per dimensione insufficiente.
		"insufficient_dim": 0,

		# Contatore dei flussi scartati per durata insufficiente.
		"insufficient_tps": 0
	}

	min_packets = min_dim = min_duration = None
	if sc.traffic.filters is not None:
		# Numero minimo di pacchetti che una finestra deve contenere per essere considerata valida.
		min_packets = sc.traffic.filters.min_packets

		# Numero minimo di byte che una finestra deve contenere per essere considerata valida.
		min_dim = sc.traffic.filters.min_dim

		# Durata minima in millisecondi che una finestra deve coprire per essere considerata valida.
		min_duration = sc.traffic.filters.min_duration

		# end if

	if rc.flags.debug:
		print(f"[DEBUG] Parametri di filtro\n")
		print(f"MIN_PACKETS: {min_packets}" if min_packets is not None else "")
		print(f"MIN_DIM: {min_dim}" if min_dim is not None else "")
		print(f"MIN_DURATION: {min_duration}" if min_duration is not None else "")
		print("\n")

	#	####################################################################	#
	#	LETTURA DEL FILE PICKLE

	with open(f"{rc.launch.dataset}", 'rb') as file:

		# Il file pickle di un dataset Mirage contiene due oggetti serializzati:
		# 1. Una lista di array NumPy, dove ogni array rappresenta un flusso di traffico.
		# 2. Un array NumPy di etichette (nomi delle applicazioni o attività) corrispondenti ai flussi.

		x_raw = pickle.load(file)
		y_raw = np.array(pickle.load(file))

		if len(x_raw) != len(y_raw):
			raise ValueError(
				f"Il numero di flussi ({len(x_raw)}) non coincide con il numero di etichette ({len(y_raw)})"
			)

		#	################################################################	#
		#	Recupero dei biflussi selezionati.

		if rc.is_diagnostic:
			iterable = (
				(id, x_raw[id], y_raw[id])
				for id in rc.launch.flows_to_inspect
			)
			total = len(rc.launch.flows_to_inspect)
		else:
			iterable = (
				(id, flow, label)
				for id, (flow, label)
				in enumerate(zip(x_raw, y_raw))
			)
			total = len(x_raw)

		#	################################################################	#
		#	Definizione della barra di avanzamento con tqdm.

		progress = custom_tqdm(
			iterable,
			total = total,
			desc = "Elaborazione flussi",
			leave = False,

			# Nasconde la barra di avanzamento se il debug è attivo, per evitare output ridondanti.
			disable = rc.flags.debug_cycle,
		)

		#	################################################################	#
		#	Inizio del ciclo di elaborazione dei flussi.

		for (i, flow, label) in progress:

			#	############################################################	#
			#	Stampa un messaggio di debug all'inizio per monitorare l'avanzamento.

			if rc.flags.debug_cycle:
				print(f"[DEBUG] Elaborazione del flusso n.{i}")
				print(f"[DEBUG] Etichetta: {label}")
				print(f"[DEBUG] Numero di pacchetti nel flusso: {flow.shape[0]}\n")

			#	############################################################	#
			#	Cancellazione dei pacchetti di padding.

			real_rows, padding_rows = remove_padding(flow)

			# Se il padding è correttamente disposto in coda, vale |real_rows| + |padding_rows| == |flow|.
			if len(real_rows) + len(padding_rows) != len(flow):
				counter["invalid_padding"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato: struttura di padding anomala (pacchetti reali dopo il padding).")
				continue

			# Si salta il flusso se non contiene pacchetti reali.
			if len(real_rows) == 0:
				counter["no_real_packets"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato: nessun pacchetto reale trovato.")
				continue

			#	############################################################	#
			#	Estrazione dei timestamp e delle dimensioni dei pacchetti

			# Array dei timestamp di arrivo di ciascun pacchetto, espressi in millisecondi assoluti dall'inizio della cattura.
			# Dato che i timestamp nel dataset grezzo sono in microsecondi, si divide per 1000.0 per ottenere i millisecondi.
			ts = np.cumsum(real_rows[:, 3], dtype=np.float64) / 1000.0

			if (
				# I valori dei timestamp devono essere finiti.
				not np.isfinite(ts).all()

				# I timestamp devono essere in ordine crescente.
				or np.any(np.diff(ts) < 0)
			):
				counter["invalid_duration"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato per durata/timestamp non validi.")
				continue

			# Array delle dimensioni in byte di ciascun pacchetto, nell'ordine corrispondente ai timestamp.
			sizes = real_rows[:, 1].astype(np.float64)

			if not np.isfinite(sizes).all() or np.any(sizes < 0):
				counter["invalid_sizes"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato per dimensioni pacchetti non valide (NaN/Inf o negative).")
				continue

			if rc.flags.debug_cycle:
				print(f"[DEBUG] Timestamp e dimensioni pacchetti:")
				print(pd.DataFrame({'Size': sizes, 'Timestamp': ts}), "\n")

			#	############################################################	#
			#	Applicazione di filtri di qualità.

			if min_packets:
				filter_1 = sizes.shape[0]
				if filter_1 < min_packets:
					counter["insufficient_packets"] += 1
					if rc.flags.debug_cycle:
						print(f"[DEBUG] Flusso n.{i} scartato per numero pacchetti insufficiente ({filter_1}).")
					continue

			if min_dim:
				filter_2 = np.sum(sizes)
				if filter_2 < min_dim:
					counter["insufficient_dim"] += 1
					if rc.flags.debug_cycle:
						print(f"[DEBUG] Flusso n.{i} scartato per dimensione insufficiente ({filter_2} byte).")
					continue

			if min_duration:
				filter_3 = ts[-1] - ts[0]
				if filter_3 < min_duration:
					counter["insufficient_tps"] += 1
					if rc.flags.debug_cycle:
						print(f"[DEBUG] Flusso n.{i} scartato per durata insufficiente ({filter_3:.4f} millisecondi).")
					continue

			#	############################################################	#
			#	Costruzione della rappresentazione 'packets', se richiesta.

			if build_packets:
				packets_dataset.append(np.asarray(flow, dtype=np.float32))

			#	############################################################	#
			#	Costruzione della rappresentazione 'histograms', se richiesta.

			if build_histograms:

				"""
				ATTENZIONE: eseguire np.pad(..., constant_values=0.0) in testa a ts e sizes altera la rappresentazione 'histograms' inserendo pacchetti fittizi (size=0, ts=0) nel bin (0, 0) dell'istogramma (e falsano la normalizzazione H / H.sum() che deve riflettere solo i pacchetti reali).
				"""

				# # Aggiungi 'padding_rows' zeri all'inizio di ts e sizes.
				# if len(real_rows) + len(padding_rows) != len(flow):
				# 	ts = np.pad(ts, (len(padding_rows), 0), mode='constant', constant_values=0.0)
				# 	sizes = np.pad(sizes, (len(padding_rows), 0), mode='constant', constant_values=0.0)

				# 	if rc.flags.debug_cycle:
				# 		print(f"[DEBUG] Flusso n.{i} contiene {len(real_rows)} pacchetti reali e {len(padding_rows)} pacchetti di padding.")
				# 		print(f"[DEBUG] sizes.shape = {sizes.shape}, ts.shape = {ts.shape}")
					
				# 	# end if

				if rc.flags.debug_cycle:
					print(f"[DEBUG] Pacchetti reali del flusso n.{i}:")
					print(pd.DataFrame(real_rows, columns=['DIR', 'PL', 'TCPWIN', 'IAT']), "\n")

				hist = _session_2d_histogram(
					sizes, ts,
					sc.traffic.mtu, sc.traffic.bin_size,
					plot = rc.flags.debug_cycle,
					title = f"Flusso n.{i} ({label})"
				)

				histograms_dataset.append([hist])

			#	########################################################	#
			#	Aggiunta dei metadati del flusso valido.

			flow_ids.append(i)
			dataset_ids.append(counter["valid"])
			labels.append(label)
			real_packets.append(len(real_rows))

			counter["valid"] += 1

			# end for (i, (flow, label))

		# end open
	
	#	####################################################################	#
	#	RITORNO DEL DATASET e dei METADATI

	debug_counter = pd.DataFrame(counter, index=["[DEBUG] Conteggio dei pacchetti"]).T
	if debug_counter is not None and not debug_counter.empty:
		if debug_counter.sum().iloc[0] != total:
			raise ValueError(
				"[ERROR] "
				"Il conteggio dei pacchetti non corrisponde al numero di flussi in input."
			)

	if build_packets:
		raw_inputs["packets"] = (
			np.asarray(packets_dataset, dtype=np.float32)
			if packets_dataset
			else np.empty((0, 0, 0), dtype=np.float32)
		)

	if build_histograms:
		dim = sc.traffic.mtu // sc.traffic.bin_size
		raw_inputs["histograms"] = (
			np.asarray(histograms_dataset, dtype=np.float32)
			if histograms_dataset
			else np.empty((0, 1, dim, dim), dtype=np.float32)
		)

	metadata = pd.DataFrame({
		# Posizione del flusso nel dataset originale.
		"FlowID": flow_ids,

		# Posizione del flusso nella popolazione filtrata.
		"DatasetID": dataset_ids,

		# Etichetta originale del flusso.
		"Label": labels,

		# Numero di pacchetti effettivi del flusso (escluso il padding).
		"RealPackets": real_packets,
	})

	# Se il flag di debug è attivo, si stampano informazioni dettagliate sui flussi specificati.
	if rc.flags.debug:
		print(f"\n[DEBUG] Conversione completata.")
		print(debug_counter)
		print(f"\n[DEBUG] Numero totale di flussi nel file: {len(x_raw)}")
		print(f"[DEBUG] Percentuale di finestre temporali valide: {counter['valid']}/{len(x_raw)} = {counter['valid']/len(x_raw) * 100:.2f}%")
		for kind, arr in raw_inputs.items():
			print(f"[DEBUG] Dimensione della rappresentazione '{kind}': {arr.shape}")

		if "histograms" in raw_inputs:
			flow_debug(raw_inputs["histograms"], metadata, rc)

		# end if

	return raw_inputs, metadata

	# end

def _session_2d_histogram(
		sizes, ts,
		mtu: int,
		bin_size: int,
		plot: bool = False,
		title: str = None,
	):
	""" È la funzione chiave che costruisce un FlowPic, cioè un istogramma
	2D che rappresenta la distribuzione spazio-temporale dei pacchetti
	di una finestra di traffico di rete.

	- L'asse X rappresenta il tempo normalizzato nell'intervallo [0, mtu].
	- L'asse Y rappresenta la dimensione dei pacchetti in byte, da 0 a mtu.
	- La cella H[i_size, i_time] è la frequenza relativa dei pacchetti nel bin spazio-temporale corrispondente. Per un istogramma non vuoto, la somma degli elementi è 1.

	Args:
		sizes (numpy.ndarray): Array 1D delle dimensioni in byte dei pacchetti, allineato per indice con ts: cioè, sizes[i] è la dimensione del pacchetto ts[i]. Shape: (N,).
		ts (numpy.ndarray): Array 1D dei timestamp di arrivo dei pacchetti, espressi in millisecondi relativi all'inizio della finestra. Shape: (N,).
		mtu (int): Maximum Transmission Unit (Ethernet).
		bin_size (int): Ampiezza di ciascun bin: byte sull'asse Y, unità normalizzate sull'asse X dell'istogramma 2D.
		plot (bool, optional): Se True, visualizza l'istogramma con matplotlib usando una colormap binaria (cioè, bianco se 0 pacchetti, nero se 1+ pacchetti). Defaults to False.
		title (str, optional): Titolo della finestra di traffico, usato per il plot. Defaults to None.

	Returns:
		numpy.ndarray: Matrice 2D di shape (D, D) e dtype float32. La dimensione D è calcolata in base ai parametri MTU e BIN_SIZE.
	"""

	#	####################################################################	#
	#	Inizializzazione e controllo di validità degli argomenti.

	sizes = np.asarray(sizes, np.float32)
	ts = np.asarray(ts, np.float32)

	if (sizes.ndim != 1 or ts.ndim != 1) or (sizes.shape != ts.shape or sizes.size == 0):
		raise ValueError(
			"Errore nel caricamento dei dati: \n"
			"'sizes' e 'ts' devono essere vettori 1D non vuoti e allineati."
		)
	
	if not np.isfinite(sizes).all() or not np.isfinite(ts).all():
		raise ValueError(
			"Errore nel caricamento dei dati: \n"
			"'sizes' e 'ts' devono contenere solo valori finiti."
		)
	
	if np.any(np.diff(ts) < 0):
		raise ValueError(
			"Errore nel caricamento di 'ts': \n"
			"I timestamp devono essere non decrescenti."
		)
	
	if np.any((sizes > mtu)):
		raise ValueError(
			"Errore nel caricamento di 'sizes': \n"
			f"Trovati valori maggiori di MTU={mtu}."
		)

	#	####################################################################	#
	#	Costruzione del FlowPic (istogramma 2D dei pacchetti).
	
	duration = ts[-1] - ts[0]
	ts_norm = np.zeros_like(ts) if duration == 0 else (ts - ts[0]) / duration * mtu
	edges = np.arange(0, mtu + 1, bin_size)

	H, _, _ = np.histogram2d(

		# Gli assi X e Y dell'istogramma 2D rappresentano rispettivamente le
		# dimensioni dei pacchetti e il tempo normalizzato.
		sizes,
		ts_norm,

		# Costruisce una griglia di bins per l'istogramma 2D.
		# Fissa esplicitamente i limiti dei bin a [0, MTU] su entrambi gli assi.
		# Senza questo parametro il calcolo dei limiti dipende dai valori
		# min/max dei dati, portando a risultati incoerenti tra dataset
		# e istogramma.
		bins=(edges, edges),
	)

	#	####################################################################	#
	#	Normalizzazione rispetto al numero di pacchetti.
	#	È una proprietà intrinseca della rappresentazione FlowPic (trasforma un istogramma di conteggi grezzi in una distribuzione di probabilità con somma 1). 

	if H.sum() > 0:
		H = H / H.sum()

	#	####################################################################	#
	#	Visualizzazione opzionale dell'istogramma.

	if plot:

		H_plot = H

		plt.pcolormesh(
			# Costruisce la griglia di coordinate per il plot.
			np.linspace(0, mtu, H_plot.shape[1] + 1),
			np.linspace(0, mtu, H_plot.shape[0] + 1),

			# L'array 2D da visualizzare, convertito in uint8 per ridurre l'uso di memoria. Sono rappresentati solo le celle contenenti almeno un pacchetto.
			(H_plot > 0).astype(np.uint8),

			# Imposta la colormap binaria inversa (bianco = 0 pacchetti, nero = 1+ pacchetti) e i limiti di visualizzazione.
			cmap='binary_r',
			vmin=0, vmax=1
		)

		if title is not None:
			plt.title(f"FlowPic - {title}")
		else:
			plt.title("FlowPic")

		plt.xlim(0, mtu)
		plt.xlabel(f"Tempo normalizzato [0 - {mtu}]")
		plt.ylim(0, mtu)
		plt.ylabel(f"PL (Packet Length) [Byte]")
		plt.set_cmap('binary')

		plt.show()

	#	####################################################################	#
	#	Ritorno della matrice 2D normalizzata.

	# Converte i conteggi in numeri a virgola mobile a 32 bit per ridurre
	# l'uso di memoria, dato che i valori sono normalizzati tra 0 e 1.
	return H.astype(np.float32)

	# end

#	####################################################################	#
#	Funzioni di caricamento, suddivisione ed elaborazione dei dati

def split_dataset(
		labels: np.ndarray,
		kfold: CrossValidationConfig,
		random_seed: int,
	) -> list[tuple[np.ndarray, np.ndarray]]:
	"""Suddivide gli indici del dataset in folds per la K-fold cross-validation
	o per un singolo holdout stratificato.

	Args:
		labels (np.ndarray): Vettore 1D delle etichette codificate della popolazione globale.
		kfold (CrossValidationConfig): Configurazione dei parametri di cross-validation.
		random_seed (int): Seed per la riproducibilità.

	Returns:
		list: Lista di tuple `(non_test_indices, test_indices)` condivise tra tutti i branch.
	"""

	#	################################################################	#
	#	Inizializzazione e validazione.

	labels = np.asarray(labels)
	n_samples = len(labels)

	if kfold.test_folds > n_samples:
		raise ValueError("Il numero di folds non può superare il numero di campioni nel dataset!")

	all_indices = np.arange(n_samples)

	#	################################################################	#
	#	CASO SPECIALE: fold unico (holdout).

	# Nel caso in cui si vuole una singola iterazione, si restituisce l'intero dataset come unico fold. Si effettua comunque la separazione in una porzione temporanea e una porzione dedicata al Test.
	# Il parametro 'kfold.test_ratio' è sicuramente valorizzato grazie a un controllo in CrossValidationConfig.
	if kfold.test_folds == 1:
		non_test_indices, test_indices = train_test_split(
			all_indices,
			test_size= kfold.test_ratio,
			stratify= labels,
			random_state= random_seed
		)

		folds = [(non_test_indices, test_indices)]

	#	################################################################	#
	#	Suddivisione stratificata in K folds (cross-validation).

	else:

		skf = StratifiedKFold(
			n_splits= kfold.test_folds,
			shuffle= True,
			random_state= random_seed
		)

		folds = list(skf.split(all_indices, labels))

	#	################################################################	#
	#	Verifica e ritorno dei folds generati.

	if len(folds) != kfold.test_folds:
		raise ValueError(
			"Errore nella generazione dei folds: "
			f"Attesi: {kfold.test_folds} fold, "
			f"ricevuti {len(folds)}"
		)

	for fold_index, (non_test, test) in enumerate(folds):
		non_test = check_integer_array(non_test, labels.size, "non-test")
		test = check_integer_array(test, labels.size, "test")
		joined = np.concatenate((non_test, test))

		if not np.array_equal(np.sort(joined), np.arange(labels.size)):
			raise ValueError(
				"Errore nella generazione dei folds: \n"
				f"Split esterno non disgiunto o incompleto nel 'fold{fold_index}'."
			)

	return folds

	# end

def split_train_val(
		indices: np.ndarray,
		labels: np.ndarray,
		kfold: CrossValidationConfig,
		random_seed: int,
	) -> tuple[np.ndarray, np.ndarray]:
	"""Suddivide il dataset temporaneo per il training in Train e Validation in base ai parametri della sessione corrente.

	Args:
		indices (np.ndarray): Array 1D contenente gli indici interi del dataset globale.
		labels (np.ndarray): Array 1D contenente le etichette codificate corrispondenti agli indici in 'indices'.
		kfold (CrossValidationConfig): Configurazione dei parametri di cross-validation.
		random_seed (int): Seed per la riproducibilità.

	Returns:
		tuple[np.ndarray, np.ndarray]: Tupla `(train_indices, val_indices)` condivisa da tutti i branch per il fold corrente.
	"""

	#	################################################################	#
	#	Suddivisione del dataset in Train e Validation.

	val_fraction_of_temp = kfold.val_ratio / (kfold.train_ratio + kfold.val_ratio)
	train_indices, val_indices = train_test_split(
		indices,
		test_size= val_fraction_of_temp,
		stratify= labels,
		random_state= random_seed
	)

	train_indices = np.asarray(train_indices, dtype=np.int64)
	val_indices = np.asarray(val_indices, dtype=np.int64)

	return train_indices, val_indices

	# end

def build_scaler(
		X_train: np.ndarray, lengths_train: np.ndarray | None,
		fold_scaler_path: Path,
		save_path: Path | None,
		preprocessing: PreprocessingConfig,
		rc: RuntimeConfig
	):
	"""Costruisce (o recupera dal checkpoint) lo scaler per un singolo branch sul fold corrente.

	Supporta le strategie `min_max`, `log1p` e `identity`. Per sequenze 3D (`packets`) adatta uno scaler per ciascuna feature sull'ultima dimensione; per immagini 4D (`histograms`) adatta un unico scaler globale (`n_features = 1`) così da preservare la geometria 2D e le proporzioni relative tra i bin.

	In modalità valutazione (`exec_mode_train=False`), lo scaler viene letto da `fold_scaler_path`. Se il file manca, viene sollevato `FileNotFoundError` a meno che `rc.flags.allow_artifact_rebuild` sia `True`: solo in quel caso lo scaler viene rigenerato dai dati correnti e salvato in `save_path` (se valorizzato e non in modalità diagnostica), senza sovrascrivere il checkpoint originale.

	Args:
		X_train (np.ndarray): Array dei campioni di training per la rappresentazione del branch.
		lengths_train (np.ndarray | None): Lunghezze valide per ciascun campione di training (`None` per `'histograms'`).
		fold_scaler_path (Path): Percorso dello scaler del branch nel fold corrente (es. `fold0/scaler_<branch>.pkl`).
		save_path (Path | None): Percorso in cui salvare lo scaler se rigenerato esplicitamente in modalità valutazione.
		preprocessing (PreprocessingConfig): Configurazione di preprocessing specifica del branch.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Raises:
		FileNotFoundError: In modalità valutazione, se lo scaler del checkpoint non è presente e `rc.flags.allow_artifact_rebuild` è `False`.
		ValueError: Se lo scaler caricato non corrisponde alla strategia di preprocessing selezionata, non è compatibile con il numero di feature del training set, o se la strategia è `log1p` e i dati di training contengono valori `<= -1`.

	Returns:
		Scaler adattato sui dati di training del branch (`MinMaxScaler` o `FunctionTransformer`).
	"""

	#	----------------------------------------------------------------	#
	#	Inizializzazione e validazione.

	# Nelle rappresentazioni di tipo 'histograms' (N, 1, D, D) applica uno scaling globale sull'intera matrice 2D, evitando di distorcerne la geometria colonna per colonna con D scaler indipendenti.
	if X_train.ndim == 4:
		n_features = 1

	# Nelle rappresentazioni di tipo 'packets' (N, T, 4), le 4 colonne sono feature eterogenee con unità di misura e ordini di grandezza completamente diversi: lo scaler deve calcolare min/max separati per ciascuna delle 4 colonne.
	else:
		n_features = X_train.shape[-1]

	scaler = None

	check_minmax = lambda scaler: \
		preprocessing.strategy == "min_max" and \
		not isinstance(scaler, MinMaxScaler)

	check_log1p = lambda scaler: \
		preprocessing.strategy == "log1p" and (
			not isinstance(scaler, FunctionTransformer) or
			scaler.func is not np.log1p
		)

	check_identity = lambda scaler: \
		preprocessing.strategy == "identity" and (
			not isinstance(scaler, FunctionTransformer) or
			scaler.func is not None
		)

	#	----------------------------------------------------------------	#
	#	CASO SPECIALE per la modalità di valutazione:
	#	Prova a recuperare lo scaler dal checkpoint.

	if not rc.launch.exec_mode_train:
		if fold_scaler_path.is_file():

			with fold_scaler_path.open("rb") as stream:
				scaler = pickle.load(stream)

			if check_minmax(scaler):
				raise ValueError(
					"Errore nel caricamento dello scaler: \n"
					"Lo scaler caricato non corrisponde alla strategia di preprocessing 'min_max'."
				)

			if check_log1p(scaler):
				raise ValueError(
					"Errore nel caricamento dello scaler: \n"
					"Lo scaler caricato non corrisponde alla strategia di preprocessing 'log1p'."
				)

			if check_identity(scaler):
				raise ValueError(
					"Errore nel caricamento dello scaler: \n"
					"Lo scaler caricato non corrisponde alla strategia di preprocessing 'identity'."
				)

			if getattr(scaler, "n_features_in_", None) != n_features:
				raise ValueError(
					"Errore nel caricamento dello scaler: \n"
					"Lo scaler caricato non è compatibile con il numero di feature del training set."
				)

		else:
			if not rc.flags.allow_artifact_rebuild:
				raise FileNotFoundError(
					"Errore nel caricamento dello scaler: \n"
					f"Scaler del checkpoint non disponibile: '{fold_scaler_path}'. \n"
					"Imposta 'allow_artifact_rebuild=True' per consentirne la rigenerazione."
				)

			print(
				"\n"
				f"Scaler del checkpoint non disponibile: '{fold_scaler_path}' \n"
				"Rigenerazione esplicita abilitata tramite 'allow_artifact_rebuild=True'."
				"Non è possibile garantire il preprocessing originale."
			)

	#	----------------------------------------------------------------	#
	#	Per la modalità di addestramento (o rigenerazione esplicita in valutazione con allow_artifact_rebuild=True):
	#	Crea e adatta lo scaler sui dati del training set corrente.

	if scaler is None:

		# I possibili valori per 'preprocessing.strategy' sono già controllati in PreprocessingConfig.
		if preprocessing.strategy == "min_max":
			scaler = MinMaxScaler(feature_range=(0, 1))

		elif preprocessing.strategy == "log1p":
			# Esalta i bin con pochi pacchetti rispetto ai burst dominanti.
			scaler = FunctionTransformer(func=np.log1p, validate=True)

		elif preprocessing.strategy == "identity":
			# Mantiene inalterati i valori della rappresentazione originale (es. FlowPic già normalizzato).
			scaler = FunctionTransformer(func=None, validate=True)

		if lengths_train is not None and preprocessing.apply_length_mask:
			valid_train = np.arange(X_train.shape[1])[None, :] < lengths_train[:, None]
			fit_data = X_train[valid_train]
		else:
			fit_data = X_train.reshape(-1, n_features)

		# Verifica del dominio prima del fit: np.log1p(x) è definita e finita solo per x > -1.
		if preprocessing.strategy == "log1p" and np.any(fit_data <= -1.0):
			raise ValueError(
				"Errore nel preprocessing 'log1p': \n"
				"Il training set contiene valori <= -1 (es. feature direzionale in {-1, +1})."
			)

		scaler.fit(fit_data)

		# Sceglie il percorso appropriato in base alla modalità di esecuzione.
		target = fold_scaler_path if rc.launch.exec_mode_train else save_path
		if target is not None and not rc.is_diagnostic:
			target.parent.mkdir(parents=True, exist_ok=True)
			atomic_write(target, lambda stream: pickle.dump(scaler, stream))

			if not rc.launch.exec_mode_train:
				print(f"\nScaler salvato in {target}")

		# end if scaler

	return scaler

	# end

def apply_data_preprocessing(
		features: np.ndarray,
		scaler,
		lengths: np.ndarray | None,
		preprocessing: PreprocessingConfig,
	) -> np.ndarray:
	"""Applica lo scaler e l'eventuale mascheramento delle lunghezze ai dati di un branch.

	Args:
		features (np.ndarray): Array dei campioni del branch (3D per 'packets', 4D per 'histograms').
		scaler: Oggetto scaler adattato sui dati di training del branch.
		lengths (np.ndarray | None): Lunghezze valide per ciascun campione (None per 'histograms').
		preprocessing (PreprocessingConfig): Configurazione di preprocessing specifica del branch.

	Raises:
		ValueError: Se lo scaler altera la shape dell'input.
		ValueError: Se vengono rilevati valori non finiti.
		ValueError: Se vengono rilevati valori <= -1 con strategia 'log1p'.

	Returns:
		np.ndarray: Array float32 preprocessato, con la stessa forma dell'input.
	"""

	X = np.asarray(features, dtype=np.float32)

	height = X.shape[1]
	width = 1 if X.ndim == 4 else X.shape[-1]

	#	----------------------------------------------------------------	#
	#	CASO SPECIALE: 'identity' senza mascheramento
	#	Nessuna trasformazione né copia superflua (lo scaler non viene chiamato).

	if preprocessing.strategy == "identity" and not (lengths is not None and preprocessing.apply_length_mask):
		if not np.isfinite(X).all():
			raise ValueError(
				"Errore nell'applicazione del preprocessing: \n"
				"Rilevati valori non finiti."
			)
		return X

	#	----------------------------------------------------------------	#
	#	Mascheramento del padding (solo per sequenze con lengths e mask attiva).

	if lengths is not None and preprocessing.apply_length_mask:
		valid = np.arange(height)[None, :] < lengths[:, None]
		data_to_transform = X[valid]

		if preprocessing.strategy == "log1p" and np.any(data_to_transform <= -1.0):
			raise ValueError(
				"Errore nel preprocessing 'log1p': \n"
				"Rilevati valori <= -1 nelle posizioni valide prima della trasformazione."
			)

		X_proc = np.zeros_like(X, dtype=np.float32)

		# Se per un caso anomalo 'valid' non avesse alcuna riga vera (es. array vuoto o tutte le lunghezze a 0), X[valid] avrebbe shape (0, width) e scaler.transform(...) in scikit-learn solleverebbe un ValueError.
		if valid.any():
			transformed = scaler.transform(data_to_transform)
			transformed = np.asarray(transformed, dtype=np.float32)

			if transformed.shape != data_to_transform.shape:
				raise ValueError(
					"Errore nell'applicazione del preprocessing: \n"
					"Lo scaler deve preservare la shape dell'input. \n"
					f"Atteso: {data_to_transform.shape}. Ricevuto: {transformed.shape}."
				)

			X_proc[valid] = transformed

			# end if

	#	----------------------------------------------------------------	#
	#	Applicazione dello scaling selezionato.

	else:
		data_to_transform = X.reshape(-1, width)

		if preprocessing.strategy == "log1p" and np.any(data_to_transform <= -1.0):
			raise ValueError(
				"Errore nel preprocessing 'log1p': \n"
				"Rilevati valori <= -1 prima della trasformazione."
			)

		transformed = scaler.transform(data_to_transform)
		transformed = np.asarray(transformed, dtype=np.float32)
		if transformed.shape != data_to_transform.shape:
			raise ValueError(
				"Errore nell'applicazione del preprocessing: \n"
				"Lo scaler deve preservare la shape dell'input. \n"
				f"Atteso: {data_to_transform.shape}. Ricevuto: {transformed.shape}."
			)

		X_proc = transformed.reshape(X.shape)

	#	----------------------------------------------------------------	#
	#	Validazione e ritorno del dataset pre-processato.

	if not np.isfinite(X_proc).all():
		raise ValueError(
			"Errore nell'applicazione del preprocessing: \n"
			"Rilevati valori non finiti."
		)

	return X_proc

	# end

#	########################################################################	#
#	Helper per la validazione degli input nel dataset.
#	Dataset per la gestione del traffico di rete mobile.

def _validate_labels_and_metadata(
		y_raw: np.ndarray,
		metadata: pd.DataFrame,
		num_classes: int,
		dtype: torch.dtype,
	) -> None:
	""" Valida etichette, metadati, numero di classi e dtype comuni a tutti i dataset. """

	if not isinstance(y_raw, np.ndarray) \
		or y_raw.ndim != 1 \
		or not np.issubdtype(y_raw.dtype, np.integer):
		actual_yshape = getattr(y_raw, 'shape', None)
		actual_ydtype = getattr(y_raw, 'dtype', None)
		raise TypeError(
			"Errore nel caricamento del vettore delle etichette: \n"
			f"Atteso: vettore 1D di interi. \n"
			f"Ricevuto: shape {actual_yshape}, dtype {actual_ydtype}"
		)

	if not isinstance(metadata, pd.DataFrame):
		raise TypeError("La tabella dei metadati deve essere un DataFrame.")

	if len(y_raw) != len(metadata):
		raise ValueError(
			"Etichette e metadati devono avere lo stesso numero di campioni. "
			f"Ricevuto: len(y_raw)={len(y_raw)}, len(metadata)={len(metadata)}"
		)

	num_classes = check_positive_int(num_classes, "num_classes")
	if y_raw.size > 0 and (np.any(y_raw < 0) or np.any(y_raw >= num_classes)):
		raise ValueError(
			"Etichette fuori intervallo rispetto a 'num_classes': "
			f"atteso [0, {num_classes - 1}]."
		)

	if dtype not in (torch.float32, torch.float64):
		raise TypeError(
			"Il tipo di dato deve essere torch.float32 o torch.float64. \n"
			f"Ricevuto: {dtype}"
		)

	# end

def _validate_lengths(
		lengths: np.ndarray,
		n_samples: int,
		max_length: int,
		label: str = "dataset",
	) -> np.ndarray:
	""" Valida un vettore 1D intero di lunghezze garantendo 1 <= L_i <= max_length. """

	if not isinstance(lengths, np.ndarray) or lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer):
		actual_lengths_shape = getattr(lengths, 'shape', None)
		actual_lengths_dtype = getattr(lengths, 'dtype', None)
		raise TypeError(
			f"Errore nel caricamento del vettore delle lunghezze per '{label}': \n"
			f"Atteso: vettore 1D di interi. \n"
			f"Ricevuto: shape {actual_lengths_shape}, dtype {actual_lengths_dtype}"
		)

	if len(lengths) != n_samples:
		raise ValueError(
			f"Lunghezze disallineate per '{label}': \n"
			f"Atteso: {n_samples}. Ricevuto: {len(lengths)}"
		)

	if lengths.size > 0 and (np.any(lengths < 1) or np.any(lengths > max_length)):
		raise ValueError(
			f"Lunghezze fuori intervallo per '{label}': "
			f"ogni lunghezza deve soddisfare 1 <= L_i <= {max_length}."
		)

	return lengths

	# end

class TrafficDataset(Dataset):
	"""Dataset di traffico mobile con feature ed etichette memorizzate in CPU. Verifica gli array di feature, etichette, metadati ed eventuali lunghezze valide, li converte in tensori mantenuti sulla CPU e applica, se indicata, una trasformazione a ciascun campione.

	## Note \n
	- Il trasferimento sul device viene gestito nel loop di esecuzione. Inoltre, si lascia al `DataLoader` la costruzione dei batch e la gestione del memory pinning, ottimizzando così le prestazioni complessive.

	Args:
		X_raw (np.ndarray): Array delle feature dei campioni (già preprocessate).
		y_raw (np.ndarray): Vettore 1D di etichette intere corrispondenti ai campioni.
		metadata (pd.DataFrame): Tabella dei metadati allineata ai campioni (`FlowID`, `DatasetID`, `Label`, `RealPackets`).
		lengths (np.ndarray | None): Vettore 1D intero delle lunghezze reali dei campioni (`1 <= L_i <= max_length`), oppure `None` se non applicabile.
		num_classes (int): Numero di classi presenti nel dataset.
		dtype (torch.dtype): Tipo di dato dei tensori delle feature (`torch.float32` o `torch.float64`).
		transform (callable, optional): Funzione di trasformazione da applicare ai singoli campioni in `__getitem__`. Defaults to None.

	Raises:
		TypeError: Se i parametri di input non sono del tipo o dtype atteso (incluso `transform` non callable).
		ValueError: Se le lunghezze di feature, etichette, metadati o `lengths` risultano disallineate o fuori intervallo.
	"""

	def __init__(
			self,
			X_raw: np.ndarray, y_raw: np.ndarray, metadata: pd.DataFrame,
			lengths: np.ndarray | None,
			num_classes: int, dtype: torch.dtype,
			transform=None,
		):

		#	------------------------------------------------------------	#
		#	Verifica degli input.
		#	# I dati devono essere già preprocessati dal chiamante (scaling, masking, valori finiti). Qui vengono verificati solo i contratti strutturali e di allineamento.

		if not isinstance(X_raw, np.ndarray):
			raise TypeError("Il tensore di campioni in input deve essere un array NumPy.")

		if X_raw.ndim < 2 or not np.issubdtype(X_raw.dtype, np.floating):
			raise TypeError(
				"Errore nel caricamento dell'array delle feature: \n"
				"Atteso: array 2D di float. "
				f"Ricevuto: shape {X_raw.shape}, dtype {X_raw.dtype}"
			)

		_validate_labels_and_metadata(y_raw, metadata, num_classes, dtype)

		# Non serve ripetere len(X_raw) != len(metadata) perché len(y_raw) == len(metadata) è già garantito da _validate_labels_and_metadata.
		if len(X_raw) != len(y_raw):
			raise ValueError(
				"Features e etichette devono avere lo stesso numero di campioni. \n"
				f"Ricevuto: len(X_raw)={len(X_raw)}, len(y_raw)={len(y_raw)}"
			)

		if transform is not None and not callable(transform):
			raise TypeError(
				"Il parametro 'transform' deve essere una funzione. \n"
				f"Ricevuto: {type(transform)}"
			)

		if lengths is not None:
			_validate_lengths(lengths, len(y_raw), X_raw.shape[1])

		self.metadata = metadata
		self.num_classes = num_classes
		self.transform = transform

		#	------------------------------------------------------------	#
		#	Normalizza la disposizione in memoria e converte in tensori CPU.

		self.X = torch.as_tensor(
			np.ascontiguousarray(X_raw),
			dtype=dtype,
			device="cpu",
		)
		
		self.y = torch.as_tensor(
			np.ascontiguousarray(y_raw),
			dtype=torch.long,
			device="cpu",
		)

		self.lengths = torch.as_tensor(
			np.ascontiguousarray(lengths),
			dtype=torch.long,
			device="cpu",
		) if lengths is not None else None

		# end
	
	def __len__(self):
		return len(self.y)

		# end

	def __num_classes__(self):
		return self.num_classes

		# end

	def __getitem__(self, idx):
		x = self.X[idx]

		if self.transform is not None:
			x = self.transform(x)

		if self.lengths is None:
			return x, self.y[idx]

		return x, self.y[idx], self.lengths[idx]

		# end

	# end class

class MultimodalTrafficDataset(Dataset):
	"""Dataset multimodale di traffico mobile con tensori memorizzati in CPU.

	Aggrega gli input già validati e preprocessati di più branch indicizzati per `branch.name`, garantendo che ogni indice `idx` restituisca le diverse rappresentazioni dello stesso campione insieme all'etichetta condivisa.

	Per compatibilità con il `default_collate` di PyTorch, `__getitem__` restituisce:
	- `(inputs_dict, y)` se nessun branch utilizza `lengths`;
	- `(inputs_dict, y, lengths_dict)` se almeno un branch utilizza `lengths`, includendo in `lengths_dict` solo i branch con lunghezze valorizzate.

	Args:
		inputs_by_branch (dict[str, np.ndarray]): Dizionario non vuoto `{branch.name: X_branch}` con gli array float già preprocessati di ciascun branch.
		y_raw (np.ndarray): Vettore 1D di etichette intere condivise tra tutti i branch.
		metadata (pd.DataFrame): Tabella dei metadati condivisa e allineata ai campioni (`FlowID`, `DatasetID`, `Label`, `RealPackets`).
		lengths_by_branch (dict[str, np.ndarray | None]): Dizionario `{branch.name: lengths}` contenente le lunghezze reali 1D intere dei branch sequenziali (o `None` per branch che non le usano).
		num_classes (int): Numero di classi presenti nel dataset.
		dtype (torch.dtype): Tipo di dato dei tensori delle feature (`torch.float32` o `torch.float64`).

	Raises:
		TypeError: Se `inputs_by_branch` o `lengths_by_branch` non sono dizionari validi, se un branch contiene un array non NumPy o non float, o se etichette, metadati, lunghezze o `dtype` non rispettano i tipi attesi.
		ValueError: Se `lengths_by_branch` contiene chiavi assenti in `inputs_by_branch`, se il numero di campioni è disallineato tra branch/etichette/metadati/lunghezze, o se etichette o lunghezze sono fuori intervallo.
	"""

	def __init__(
			self,
			inputs_by_branch: dict[str, np.ndarray],
			y_raw: np.ndarray,
			metadata: pd.DataFrame,
			lengths_by_branch: dict[str, np.ndarray | None],
			num_classes: int,
			dtype: torch.dtype,
		):

		#	------------------------------------------------------------	#
		#	Validazione degli input condivisi.
		# I dati devono essere già preprocessati dal chiamante (scaling, masking, valori finiti). Qui vengono verificati solo i contratti strutturali e di allineamento.

		if not isinstance(inputs_by_branch, dict) or not inputs_by_branch:
			raise TypeError(
				"Errore nella costruzione di MultimodalTrafficDataset: \n"
				"'inputs_by_branch' deve essere un dizionario non vuoto."
			)

		if not isinstance(lengths_by_branch, dict):
			raise TypeError(
				"Errore nella costruzione di MultimodalTrafficDataset: \n"
				"'lengths_by_branch' deve essere un dizionario."
			)

		extra_length_keys = set(lengths_by_branch.keys()) - set(inputs_by_branch.keys())
		if extra_length_keys:
			raise ValueError(
				"Errore nella costruzione di MultimodalTrafficDataset: \n"
				"'lengths_by_branch' contiene chiavi assenti in 'inputs_by_branch': "
				f"{sorted(extra_length_keys)}."
			)

		_validate_labels_and_metadata(y_raw, metadata, num_classes, dtype)

		#	------------------------------------------------------------	#
		#	Validazione e conversione su CPU per ciascun branch.

		self.inputs = {}
		self.lengths = {}

		n_samples = len(y_raw)

		for branch_name, X_branch in inputs_by_branch.items():
			if not isinstance(X_branch, np.ndarray):
				raise TypeError(f"Input del branch '{branch_name}' deve essere un array NumPy.")

			if X_branch.ndim < 2 or not np.issubdtype(X_branch.dtype, np.floating):
				raise TypeError(
					f"Input del branch '{branch_name}' non valido: \n"
					f"Atteso: array con ndim >= 2 e valori float. "
					f"Ricevuto: shape {X_branch.shape}, dtype {X_branch.dtype}"
				)

			if len(X_branch) != n_samples:
				raise ValueError(
					f"Input del branch '{branch_name}' disallineato: "
					f"len(X)={len(X_branch)}, len(y)={n_samples}"
				)

			self.inputs[branch_name] = torch.as_tensor(
				np.ascontiguousarray(X_branch),
				dtype=dtype,
				device="cpu",
			)

			branch_lengths = lengths_by_branch.get(branch_name)
			if branch_lengths is not None:
				_validate_lengths(branch_lengths, n_samples, X_branch.shape[1], label=branch_name)

				self.lengths[branch_name] = torch.as_tensor(
					np.ascontiguousarray(branch_lengths),
					dtype=torch.long,
					device="cpu",
				)

		self.metadata = metadata
		self.num_classes = num_classes

		self.y = torch.as_tensor(
			np.ascontiguousarray(y_raw),
			dtype=torch.long,
			device="cpu",
		)

		# end

	def __len__(self):
		return len(self.y)

		# end

	def __num_classes__(self):
		return self.num_classes

		# end

	def __getitem__(self, idx):
		inputs_dict = {
			branch_name: tensor[idx]
			for branch_name, tensor in self.inputs.items()
		}

		if not self.lengths:
			return inputs_dict, self.y[idx]

		lengths_dict = {
			branch_name: tensor[idx]
			for branch_name, tensor in self.lengths.items()
		}

		return inputs_dict, self.y[idx], lengths_dict

		# end

	# end class

#	########################################################################	#
#	Funzioni principali

def load_or_build_representations(
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
	"""Carica dalla cache condivisa le rappresentazioni grezze richieste dalla sessione oppure le genera una sola volta a partire dal file '.pickle' originale.

	La funzione interroga le proprietà del modello (`sc.model.uses_packets` e `sc.model.uses_histograms`) per recuperare soltanto le viste necessarie, garantendo che tutte le rappresentazioni condividano la stessa popolazione filtrata (`metadata.csv`). Quando è attiva l'ispezione di flussi specifici (`rc.launch.flows_to_inspect`), la cache viene completamente bypassata per evitare di leggere o sovrascrivere dati parziali.

	Args:
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Raises:
		TypeError: Se 'sc' o 'rc' non sono istanze di SessionConfig e RuntimeConfig.
		FileNotFoundError: Se il file originale '.pickle' specificato in 'rc.launch.dataset' non esiste.
		ValueError: Se i dati caricati dalla cache risultano disallineati con i metadati condivisi.

	Returns:
		tuple[dict[str, np.ndarray], pd.DataFrame]:
			- **raw_inputs (dict[str, np.ndarray])**: Dizionario indicizzato per 'input_kind' contenente le sole rappresentazioni richieste dal modello (es. `'packets'`, `'histograms'`).
			- **metadata (pd.DataFrame)**: DataFrame dei metadati condivisi per la popolazione filtrata (`FlowID`, `DatasetID`, `Label`, `RealPackets`).
	"""

	#	----------------------------------------------------------------	#
	#   Validazione dei parametri.

	if not isinstance(sc, SessionConfig):
		raise TypeError(
			"Errore nel caricamento delle rappresentazioni: \n"
			f"Atteso 'SessionConfig', ricevuto '{type(sc).__name__}'."
		)

	if not isinstance(rc, RuntimeConfig):
		raise TypeError(
			"Errore nel caricamento delle rappresentazioni: \n"
			f"Atteso 'RuntimeConfig', ricevuto '{type(rc).__name__}'."
		)

	#	----------------------------------------------------------------	#
	#	CASO SPECIALE: bypass completo della cache quando si ispezionano singoli flussi.

	if rc.is_diagnostic:
		return mirage_pickle_converter(
			sc, rc,
			build_packets=sc.model.uses_packets,
			build_histograms=sc.model.uses_histograms,
		)

	#	----------------------------------------------------------------	#
	#	Inizializzazione e validazione.

	raw_inputs = {}

	pickle_path, meta_path, packets_path, histograms_path = _build_cache_paths(sc, rc)

	if not pickle_path.is_file():
		raise FileNotFoundError(
			"Errore nel caricamento del dataset originale. \n"
			f"File non trovato: '{pickle_path}'"
		)

	#	----------------------------------------------------------------	#
	#   Tentativo di caricamento dalla cache esistente.

	# La lettura automatica dei tipi può produrre differenze tra la prima esecuzione, che utilizza direttamente i metadati generati, e le esecuzioni successive, che li ricaricano dal CSV.
	# Per etichette applicative testuali il problema potrebbe non manifestarsi, ma si specifica la politica di tipizzazione esplicitamente per garantire equivalenza tra prima generazione e rilettura da CSV.
	metadata = \
		pd.read_csv(
			meta_path,
			dtype={
				"FlowID": np.int64,
				"DatasetID": np.int64,
				"Label": str,
				"RealPackets": np.int64,
			},
			keep_default_na= False,
		) \
		if meta_path.is_file() \
		else None

	# Si leggono i file .npz solo se esiste anche metadata.csv, così da garantire che tutte le viste caricate appartengano alla stessa popolazione.
	if metadata is not None:

		# Verifica di unicità dei FlowID in metadata.
		if not metadata["FlowID"].is_unique:
			raise ValueError(
				"Errore di coerenza nella cache 'metadata.csv': \n"
				"Trovati 'FlowID' duplicati nei metadati."
			)

		expected_flow_ids = metadata["FlowID"].to_numpy(dtype=np.int64)

		if sc.model.uses_packets and packets_path.is_file():
			raw_inputs["packets"] = _load_cached_representation(
				packets_path, "packets", expected_flow_ids
			)

		if sc.model.uses_histograms and histograms_path.is_file():
			raw_inputs["histograms"] = _load_cached_representation(
				histograms_path, "histograms", expected_flow_ids
			)

		# Controllo di coerenza tra la lunghezza di metadata e ciascuna vista caricata.
		# Protegge solo da un cambio nel numero di flussi.
		for kind, arr in raw_inputs.items():
			if len(arr) != len(metadata):
				raise ValueError(
					f"Errore di coerenza nella cache '{kind}': \n"
					f"Numero di campioni ({len(arr)}) non allineato con metadata ({len(metadata)})."
				)

	#	----------------------------------------------------------------	#
	#   Determinazione delle componenti mancanti.

	# se il modello richiede 'packets' ma il relativo file non è stato caricato dalla cache.
	need_packets = sc.model.uses_packets and "packets" not in raw_inputs

	# se il modello richiede 'histograms' (con mtu/bin_size correnti) ma il file non è in cache.
	need_histograms = sc.model.uses_histograms and "histograms" not in raw_inputs

	# se 'metadata.csv' non esiste ancora nella cartella di cache per i filtri selezionati.
	need_metadata = metadata is None

	#	----------------------------------------------------------------	#
	#	Generazione su disco delle componenti mancanti.

	if need_metadata or need_packets or need_histograms:
		generated, generated_meta = mirage_pickle_converter(
			sc, rc,
			build_packets=need_packets,
			build_histograms=need_histograms,
		)

		# Verifica di unicità dei FlowID in metadata.
		if not generated_meta["FlowID"].is_unique:
			raise ValueError(
				"Errore di coerenza durante la generazione dei metadati: \n"
				"Trovati 'FlowID' duplicati in 'generated_meta'."
			)

		meta_path.parent.mkdir(parents=True, exist_ok=True)

		if need_metadata:
			metadata = generated_meta

			# Una terminazione improvvisa durante la scrittura potrebbe lasciare un archivio incompleto che, alla successiva esecuzione, risulterebbe comunque presente. Utilizzando atomic_dump_text / atomic_write si evita di salvare file parziali o corrotti in cache.
			atomic_dump_text(
				meta_path,
				metadata.to_csv(index=False, lineterminator="\n"),
			)

			print(f"Salvati metadati (di {len(metadata)} righe) in: {meta_path}")

		else:
			# Se metadata.csv esisteva già in cache, verifica che la nuova vista rigenerata dal .pickle abbia esattamente la stessa popolazione e nello stesso ordine.
			if len(generated_meta) != len(metadata) \
				or not np.array_equal(generated_meta["FlowID"], metadata["FlowID"]):
				raise ValueError(
					"Errore di coerenza con la cache esistente: \n"
					"I flussi generati dal file '.pickle' non coincidono con 'metadata.csv' "
					f"(generati: {len(generated_meta)}, in cache: {len(metadata)})."
				)

		# Si aggiunge alla rappresentazione in cache anche un array 1D 'flow_ids' di interi (int64).
		# La dimensione è trascurabile in memoria (pochi KB anche per decine di migliaia di flussi) e rende ogni archivio .npz auto-descrittivo e verificabile in fase di caricamento.
		flow_ids_array = metadata["FlowID"].to_numpy(dtype=np.int64)

		if need_packets:
			raw_inputs["packets"] = generated["packets"]
			_save_cached_representation(
				packets_path, "packets", raw_inputs["packets"], flow_ids_array
			)

		if need_histograms:
			raw_inputs["histograms"] = generated["histograms"]
			_save_cached_representation(
				histograms_path, "histograms", raw_inputs["histograms"], flow_ids_array
			)

	#	----------------------------------------------------------------	#
	#	Ritorno delle rappresentazioni richieste e dei metadati condivisi.

	return raw_inputs, metadata

	# end

def load_dataset(
		labels_map_path: Path,
		reference_labels_path: Path,
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple[dict[str, np.ndarray], np.ndarray, pd.DataFrame, list]:
	"""Carica (o genera tramite cache condivisa) le rappresentazioni grezze richieste dalla sessione, applica l'eventuale sub-sampling globale ed esegue la codifica delle etichette.

	Args:
		labels_map_path (Path): Percorso del file JSON di output per la mappatura delle etichette.
		reference_labels_path (Path): Percorso del file JSON contenente la mappatura di riferimento delle etichette (se presente).
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		tuple[dict[str, np.ndarray], np.ndarray, pd.DataFrame, list]:
			- **raw_inputs**: Dizionario indicizzato per 'input_kind' (es. `'packets'`, `'histograms'`).
			- **y_encoded**: Vettore 1D di etichette intere codificate.
			- **metadata**: DataFrame allineato con `FlowID`, `DatasetID`, `Label`, `RealPackets`.
			- **class_names**: Lista ordinata dei nomi delle classi.
	"""

	#	################################################################	#
	#	Inizializzazione e caricamento delle rappresentazioni condivise.

	raw_inputs, metadata = load_or_build_representations(sc, rc)

	#	################################################################	#
	#	Validazione dei metadati condivisi.

	if metadata is None or not isinstance(metadata, pd.DataFrame) or metadata.empty:
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Metadati mancanti, vuoti o non validi."
		)

	required_columns = {"FlowID", "DatasetID", "Label", "RealPackets"}
	if not required_columns.issubset(metadata.columns):
		raise ValueError(
			"Errore nella generazione del dataset: \n"
			f"Colonne obbligatorie mancanti in metadata. "
			f"Trovate: {list(metadata.columns)}."
		)

	if list(metadata["DatasetID"]) != list(range(len(metadata))):
		raise ValueError(
			"Errore nella generazione del dataset: "
			"DatasetID non contiguo!"
		)

	if metadata["FlowID"].duplicated().any():
		raise ValueError(
			"Errore nella generazione del dataset: "
			"FlowID duplicati nei metadati."
		)

	y_raw = metadata["Label"].values
	if pd.isna(y_raw).any():
		raise ValueError(
			"Errore nella generazione del dataset: "
			"La colonna 'Label' dei metadati contiene valori mancanti o NaN."
		)

	n_samples = len(metadata)

	#	################################################################	#
	#	Validazione delle rappresentazioni grezze richieste dal modello.

	# Si utilizza set(...) per confrontare le chiavi di raw_inputs ignorandone l'ordine di inserimento.
	# La proprietà 'sc.model.input_kinds' già restituisce la tupla di rappresentazioni senza duplicati.
	expected_kinds = set(sc.model.input_kinds)
	if set(raw_inputs.keys()) != expected_kinds:
		raise ValueError(
			"Errore nella generazione del dataset: \n"
			f"Rappresentazioni attese: {sorted(expected_kinds)}. "
			f"Ricevute: {sorted(raw_inputs.keys())}."
		)

	if "packets" in raw_inputs:
		packets = raw_inputs["packets"]

		if packets.ndim != 3 \
			or len(packets) != n_samples \
			or min(packets.shape[1:]) < 1:
			raise ValueError(
				"Rappresentazione 'packets' non valida. \n"
				f"Atteso: ({n_samples}, T, F) con T, F >= 1. "
				f"Ricevuto: {packets.shape}."
			)

		packets = np.ascontiguousarray(packets, dtype=np.float32)
		if not np.isfinite(packets).all():
			raise ValueError(
				"Rappresentazione 'packets' non valida: "
				"trovati valori non finiti."
			)

		raw_inputs["packets"] = packets

		# end if "packets"

	if "histograms" in raw_inputs:
		histograms = raw_inputs["histograms"]
		dim = sc.traffic.mtu // sc.traffic.bin_size
		expected_shape = (1, dim, dim)

		if histograms.ndim != 4 or len(histograms) != n_samples \
			or tuple(histograms.shape[1:]) != expected_shape:
			raise ValueError(
				"Rappresentazione 'histograms' non valida. \n"
				f"Atteso: ({n_samples}, {expected_shape}). "
				f"Ricevuto: {histograms.shape}."
			)

		if not np.isfinite(histograms).all() or np.any(histograms < 0):
			raise ValueError(
				"Rappresentazione 'histograms' non valida: "
				"trovati valori non finiti o negativi."
			)

		raw_inputs["histograms"] = np.ascontiguousarray(histograms, dtype=np.float32)

		# end if "histograms"

	#	################################################################	#
	#	Riduzione del dataset (opzionale) sugli indici condivisi.

	# Se il rapporto di sub-sampling è inferiore a 1.0, si riduce il dataset di conseguenza.
	if sc.kfold.sub_sample_ratio < 1.0 and n_samples > 0:

		# Seleziona un sottoinsieme stratificato degli indici globali preservando la distribuzione delle classi.
		selected_indices, _ = train_test_split(
			np.arange(n_samples),
			train_size=sc.kfold.sub_sample_ratio,
			stratify=y_raw,
			random_state=rc.launch.random_seed
		)

		# Applica gli stessi indici selezionati a tutte le rappresentazioni, alle etichette e ai metadati.
		selected_indices = np.asarray(selected_indices, dtype=np.int64)

		raw_inputs = {
			kind: arr[selected_indices]
			for kind, arr in raw_inputs.items()
		}
		y_raw = y_raw[selected_indices]

		# Utilizzando reset_index(drop=True), si riallinea l'indice posizionale del DataFrame a 0...M-1 dopo il sub-sampling, mantenendo la corrispondenza con y_raw e con gli array in raw_inputs senza salvare il vecchio indice come colonna.
		metadata = metadata.iloc[selected_indices].copy().reset_index(drop=True)

		# Verifica che tutte le rappresentazioni restino allineate ai metadati dopo il taglio.
		if any(len(arr) != len(metadata) for arr in raw_inputs.values()):
			raise ValueError("Disallineamento tra rappresentazioni e metadati dopo il sub-sampling!")

		# end if sub_sample_ratio

	#	################################################################	#
	#	Generazione delle etichette per le classi del dataset.
	#	Codifica le etichette del dataset utilizzando LabelEncoder.

	le = LabelEncoder()
	y_encoded = le.fit_transform(y_raw)
	ordinal_classes = np.unique(y_encoded)

	labels_map = {
		int(l): (c.item() if isinstance(c, np.generic) else c)
		for l, c in zip(ordinal_classes, le.inverse_transform(ordinal_classes))
	}

	if len(y_raw) != len(y_encoded):
		raise ValueError(
			"Errore nel caricamento delle etichette delle classi: \n"
			f"Atteso: {len(y_raw)} etichette. "
			f"Ricevuto: {len(y_encoded)} etichette."
		)

	#	################################################################	#
	#	Confronto con la mappatura di riferimento, se disponibile.

	if reference_labels_path is not None:
		import json

		reference_labels_path = Path(reference_labels_path)
		if reference_labels_path.is_file():
			with reference_labels_path.open(encoding="utf-8") as stream:
				config_labels_map = json.load(stream)

			# Le chiavi lette da JSON sono stringhe. Vengono prima convertite per essere confrontate.
			config_labels_map = {int(key): value for key, value in config_labels_map.items()}
			if config_labels_map != labels_map:
				raise ValueError(
					"Le etichette del dataset non corrispondono a quelle salvate nella configurazione. \n"

					f"Atteso: {len(config_labels_map)} etichette. \n"
					f"{sorted(config_labels_map.values())} \n"

					f"Ricevuto: {len(labels_map)} etichette. \n"
					f"{sorted(labels_map.values())}"
				)

		else:
			if not rc.launch.exec_mode_train and not rc.flags.allow_artifact_rebuild:
				raise FileNotFoundError(
					"Errore nel caricamento delle etichette: \n"
					f"Mappatura di riferimento non disponibile: '{reference_labels_path}'. \n"
					"Imposta 'allow_artifact_rebuild=True' per consentirne la ricostruzione dal dataset corrente."
				)

			print(
				"\n"
				f"Mappatura di riferimento non disponibile: '{reference_labels_path}'. \n"
				"Rigenerazione esplicita abilitata tramite 'allow_artifact_rebuild=True'."
			)

		# end if

	#	################################################################	#
	#	Verifica e salvataggio delle etichette.

	num_classes = check_positive_int(len(labels_map), "num_classes")
	y_encoded = check_integer_array(y_encoded, num_classes, "y_encoded", allow_duplicates=True)
	if set(labels_map) != set(range(num_classes)):
		raise ValueError("Le chiavi di 'labels_map' non sono consecutive o non partono da 0.")

	class_names = [labels_map[i] for i in range(num_classes)]

	if (rc.launch.exec_mode_train or rc.flags.save_output) and not rc.is_diagnostic:
		atomic_dump_json(labels_map_path, labels_map)

	return raw_inputs, y_encoded, metadata, class_names

	# end

def compute_data_loaders(
		raw_inputs: dict[str, np.ndarray], y_encoded: np.ndarray, metadata: pd.DataFrame,
		train_indices: np.ndarray, val_indices: np.ndarray, test_indices: np.ndarray,
		artifact_dir: Path, output_dir: Path | None,
		num_classes: int, pin_memory: bool, dtype: torch.dtype, batch_size: int,
		sc: SessionConfig,
		rc: RuntimeConfig,
	):

	#	-------------------------------------------------------------	#
	#	Inizializzazione e validazione degli indici condivisi.

	n_samples = len(metadata)

	# Verifica della lunghezza dei set risultanti rispetto al dataset originale.
	if len(train_indices) + len(val_indices) + len(test_indices) != n_samples:
		raise ValueError(
			"Errore nella verifica degli split: \n"
			"La somma dei campioni Train, Val e Test non corrisponde al totale!"
		)

	y_train = y_encoded[train_indices]
	y_val = y_encoded[val_indices]
	y_test = y_encoded[test_indices]

	metadata_train = metadata.iloc[train_indices].copy().reset_index(drop=True)
	metadata_val = metadata.iloc[val_indices].copy().reset_index(drop=True)
	metadata_test = metadata.iloc[test_indices].copy().reset_index(drop=True)

	#	------------------------------------------------------------	#
	#	Estrazione delle lunghezze reali dei flussi (solo se almeno un branch usa 'packets').

	packets_lengths = None

	if sc.model.uses_packets:
		packets_lengths = metadata["RealPackets"].to_numpy(dtype=np.int64)
		if np.any(packets_lengths < 1):
			raise ValueError(
				"Errore nel caricamento del vettore delle lunghezze: \n"
				"Ogni flusso 'packets' deve contenere almeno un pacchetto reale."
			)

		height = raw_inputs["packets"].shape[1]
		if np.any(packets_lengths > height):
			raise ValueError(
				"Errore nel caricamento del vettore delle lunghezze: \n"
				"Ogni flusso 'packets' non può contenere più pacchetti reali dell'altezza del tensore."
			)

		# end if 'uses_packets'

	#	------------------------------------------------------------	#
	#	Costruzione dello scaler per ciascun branch.
	#	Oppure, se disponibile, recupera lo scaler associato al checkpoint del fold corrente.
	#	Applicazione della strategia di preprocessing, isolato per ciascun branch (scaler e mask indipendenti).

	train_inputs = {}
	val_inputs = {}
	test_inputs = {}

	train_lengths_dict = {}
	val_lengths_dict = {}
	test_lengths_dict = {}

	# Slicing unico degli split grezzi per input_kind.
	raw_splits = {
		kind: {
			"train": X[train_indices],
			"val": X[val_indices],
			"test": X[test_indices],
		}
		for kind, X in raw_inputs.items()
	}

	# Cache indicizzata per (input_kind, strategy, apply_length_mask) per evitare di rieseguire fit e preprocessing tra branch con la stessa vista e configurazione.
	# Conserva anche lo scaler per poterlo riutilizzare con il nome di ciascun branch.
	preprocessed_cache = {}

	for branch in sc.model.branches:

		cache_key = (
			branch.input_kind,
			branch.preprocessing.strategy,
			branch.preprocessing.apply_length_mask,
		)

		#	--------------------------------------------------------	#
		#	Estrazione degli split e delle lunghezze del branch.

		if branch.input_kind == "packets":
			branch_train_lengths_list = packets_lengths[train_indices]
			branch_val_lengths_list = packets_lengths[val_indices]
			branch_test_lengths_list = packets_lengths[test_indices]

		else:
			branch_train_lengths_list = None
			branch_val_lengths_list = None
			branch_test_lengths_list = None

		#	--------------------------------------------------------	#
		#	Fit dello scaler e applicazione del preprocessing.

		branch_scaler_path = artifact_dir / f"scaler_{branch.name}.pkl"
		branch_new_scaler_path = (
			output_dir / f"scaler_{branch.name}.pkl"
			if output_dir is not None
			else None
		)

		# In modalità di addestramento (con 'exec_mode_train=True'), se la stessa coppia (input_kind, preprocessing) è già stata elaborata, riusa direttamente i riferimenti agli array già preprocessati evitando copie in memoria.
		if rc.launch.exec_mode_train and cache_key in preprocessed_cache:
			cached_scaler, cached_train, cached_val, cached_test = preprocessed_cache[cache_key]
			train_inputs[branch.name] = cached_train
			val_inputs[branch.name] = cached_val
			test_inputs[branch.name] = cached_test

			# Lo scaler per il branch corrente (es. scaler_<branch.name>.pkl) viene comunque salvato, così che una futura valutazione con 'allow_artifact_rebuild=False' trovi l'artefatto atteso.
			target_scaler_path = branch_scaler_path if rc.launch.exec_mode_train else branch_new_scaler_path
			if target_scaler_path is not None and not rc.is_diagnostic:
				target_scaler_path.parent.mkdir(parents=True, exist_ok=True)
				atomic_write(target_scaler_path, lambda stream: pickle.dump(cached_scaler, stream))

		# In caso contrario, adatta lo scaler sul training set della vista richiesta ed esegue il preprocessing sui tre split separatamente.
		# In modalità di valutazione (con 'exec_mode_train=False'), ogni branch passa sempre da build_scaler() e legge/valida il proprio file .pkl indipendentemente dal checkpoint.
		else:
			splits = raw_splits[branch.input_kind]

			scaler = build_scaler(
				splits["train"],
				branch_train_lengths_list,
				branch_scaler_path,
				branch_new_scaler_path,
				branch.preprocessing,
				rc,
			)

			# Applica lo scaler appena adattato (o caricato dal checkpoint) su Train / Val / Test.
			train_proc = apply_data_preprocessing(splits["train"], scaler, branch_train_lengths_list, branch.preprocessing)
			val_proc = apply_data_preprocessing(splits["val"], scaler, branch_val_lengths_list, branch.preprocessing)
			test_proc = apply_data_preprocessing(splits["test"], scaler, branch_test_lengths_list, branch.preprocessing)

			if rc.launch.exec_mode_train:

				# Qualunque tentativo di modifica in-place sul np.ndarray condiviso solleva subito ValueError.
				train_proc.setflags(write=False)
				val_proc.setflags(write=False)
				test_proc.setflags(write=False)

				# Memorizza scaler e split preprocessati in cache per un eventuale riuso da parte di altri branch con la stessa chiave.
				preprocessed_cache[cache_key] = (scaler, train_proc, val_proc, test_proc)

			# Assegna i riferimenti al branch corrente.
			train_inputs[branch.name] = train_proc
			val_inputs[branch.name] = val_proc
			test_inputs[branch.name] = test_proc

			# end if cache_key

		# Assegna i riferimenti del vettore delle lunghezze nei dizionari corrispondenti.
		train_lengths_dict[branch.name] = branch_train_lengths_list
		val_lengths_dict[branch.name] = branch_val_lengths_list
		test_lengths_dict[branch.name] = branch_test_lengths_list

		# end for branch
	
	# Libera subito i dizionari temporanei prima di costruire i DataLoader.
	del raw_splits, preprocessed_cache

	#	------------------------------------------------------------	#
	#	Stampa di debug dei dataset di Train / Validation / Test.

	if rc.flags.debug:
		print(f"\nTrain samples: {len(y_train)} ({len(y_train) / n_samples:.1%})")
		print("Head:\n", metadata_train.head())
		print(f"\nValidation samples: {len(y_val)} ({len(y_val) / n_samples:.1%})")
		print("Head:\n", metadata_val.head())
		print(f"\nTest samples: {len(y_test)} ({len(y_test) / n_samples:.1%})")
		print("Head:\n", metadata_test.head())

		for branch in sc.model.branches:
			print(
				"  "
				f"[BRANCH: {branch.name}] "
				f"train={train_inputs[branch.name].shape}, "
				f"val={val_inputs[branch.name].shape}, "
				f"test={test_inputs[branch.name].shape}"
			)
	
	#	------------------------------------------------------------	#
	#	Generazione dei DataLoader per gli split.
	#	Non appena ciascun Dataset ha incapsulato i propri tensori CPU, le strutture dizionario temporanee in NumPy possono essere eliminate dalla memoria.

	def get_data_loader(
			inputs_dict, labels, meta, lengths_dict,
			shuffle=False, drop_last=False,
		):
		""" Crea un DataLoader con batch_size esplicito e num_workers=0. """

		#	------------------------------------------------------------	#
		#	Costruzione dell'oggetto Dataset per PyTorch.

		if sc.model.is_unimodal:
			b_name = sc.model.branch.name
			ds = TrafficDataset(
				inputs_dict[b_name], labels, meta, lengths_dict[b_name],
				num_classes, dtype,
			)

		else:
			ds = MultimodalTrafficDataset(
				inputs_dict, labels, meta, lengths_dict,
				num_classes, dtype,
			)

		#	------------------------------------------------------------	#
		#	Costruzione dei DataLoader per PyTorch.
		#	Verifica della lunghezza dei Loader.

		generator = None
		if shuffle:

			# Aggiungere un generatore locale esplicito rende deterministico lo shuffle indipendentemente dallo stato globale del PRNG di PyTorch (es. numeri casuali consumati dall'inizializzazione di architetture differenti).
			generator = torch.Generator()

			# Il parametro 'rc.launch.random_seed' è sufficiente a garantire che due architetture confrontate sullo stesso fold vedano esattamente la stessa sequenza di batch.
			generator.manual_seed(rc.launch.random_seed)

			# end if shuffle

		dl = DataLoader(
			ds, batch_size,
			num_workers= 0,
			shuffle= shuffle,
			drop_last= drop_last,
			pin_memory= pin_memory,
			generator= generator,
		)

		if len(dl) == 0:
			raise ValueError(
				"Il DataLoader è vuoto. "
				"Controlla la configurazione del dataset e del batch_size."
			)

		return dl

		# end

	train_loader = get_data_loader(
		train_inputs, y_train, metadata_train, train_lengths_dict,
		shuffle=True, drop_last=True,
	)
	del train_inputs, train_lengths_dict

	val_loader = get_data_loader(
		val_inputs, y_val, metadata_val, val_lengths_dict,
	)
	del val_inputs, val_lengths_dict

	test_loader = get_data_loader(
		test_inputs, y_test, metadata_test, test_lengths_dict,
	)
	del test_inputs, test_lengths_dict

	return train_loader, val_loader, test_loader

	# end

def prepare_data_pipeline(
		labels_map_path: Path,
		reference_labels_path: Path,
		device: torch.device,
		dtype: torch.dtype,
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple:
	"""Carica le rappresentazioni condivise del dataset e pianifica gli split per holdout o cross-validation.

	Args:
		labels_map_path (Path): Percorso del file JSON di output per la mappatura delle etichette.
		reference_labels_path (Path): Percorso del file JSON contenente la mappatura di riferimento delle etichette.
		device (torch.device): Il device su cui eseguire i calcoli.
		dtype (torch.dtype): Il tipo di dato da utilizzare per i tensori.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		tuple
	"""

	#	-----------------------------------------------------------------	#

	# Caricamento delle rappresentazioni condivise.
	raw_inputs, y_encoded, metadata, class_names = load_dataset(
		labels_map_path, reference_labels_path,
		sc, rc,
	)

	# Identificativi originali dei flussi, allineati a y_encoded e metadata.
	flow_ids = metadata["FlowID"].to_numpy(dtype=np.int64)

	# Mappa univoca delle dimensioni spaziali/sequenziali attesa da ciascun branch.
	# Vincolo: il preprocessing deve preservare la shape dell'input (verificato in apply_data_preprocessing()). Se in futuro si introducono trasformazioni che alterano la dimensionalità (es. PCA), le shape dovranno essere aggiornate dopo il preprocessing per ciascun branch.
	input_shapes = {
		branch.name: (
			raw_inputs[branch.input_kind].shape[-2],
			raw_inputs[branch.input_kind].shape[-1]
		)
		for branch in sc.model.branches
	}

	# Generazione degli split esterni condivisi da tutti i branch.
	folds = split_dataset(y_encoded, sc.kfold, rc.launch.random_seed)

	#	-----------------------------------------------------------------	#
	#	Funzione per la preparazione del singolo fold.

	def prepare_fold(fold_index: int, artifact_dir: Path, output_dir: Path = None):
		"""Prepara gli indici condivisi e i DataLoader del fold richiesto."""

		fold_splits_path = artifact_dir / "split_indices.npz"

		# In valutazione, gli artefatti rigenerati vanno nella nuova sessione, mai nel checkpoint.
		new_splits_path = output_dir / "split_indices.npz" if output_dir is not None else None

		num_classes = len(class_names)
		pin_memory = device.type == "cuda"

		# Calcolo degli indici di suddivisione del dataset in Train / Val / Test.
		non_test, test = folds[fold_index]
		train, val = split_train_val(non_test, y_encoded[non_test], sc.kfold, rc.launch.random_seed)
		indices = {
			name: check_integer_array(values, y_encoded.size, name)
			for name, values in (("train", train), ("val", val), ("test", test))
		}

		# Calcolo anche i FlowID originali per identificare univocamente i campioni.
		flow_ids_dict = {
			f"{name}_flow_ids": flow_ids[values]
			for name, values
			in indices.items()
		}

		# Verifica di disgiunzione e completezza degli indici di split.
		joined = np.concatenate(tuple(indices.values()))
		if not np.array_equal(np.sort(joined), np.arange(y_encoded.size)):
			raise ValueError(
				"Errore nella verifica degli split: \n"
				"Train / Validation / Test non disgiunti o incompleti."
			)

		split_payload = {**indices, **flow_ids_dict}

		if rc.launch.exec_mode_train:
			if not rc.is_diagnostic:
				atomic_write(
					fold_splits_path,
					lambda stream: np.savez_compressed(stream, **split_payload),
				)

		else:
			try:
				# Confronta sia gli indici sia i FlowID. Verificare i FlowID garantisce l'identità effettiva dei campioni.
				# Infatti, due esperimenti possono avere gli stessi indici (es. test = [2, 5, 8]) ma riferiti a flussi diversi (es. [15, 37, 94] vs [18, 42, 99]) se la popolazione filtrata è cambiata.
				with np.load(fold_splits_path, allow_pickle=False) as saved_indices:
					for name, current in split_payload.items():
						if name not in saved_indices:
							raise ValueError(
								"Errore nel caricamento degli split: \n"
								f"Chiave '{name}' mancante in '{fold_splits_path}'."
							)
						if not np.array_equal(saved_indices[name], current):
							raise ValueError(
								"Errore nel caricamento degli split: \n"
								f"Lo split '{name}' in 'fold{fold_index}' non coincide con quello del checkpoint."
							)

			except FileNotFoundError as error:
				if not rc.flags.allow_artifact_rebuild:
					raise FileNotFoundError(
						"Errore nel caricamento degli split: \n"
						f"File degli split non disponibile: '{fold_splits_path}'. \n"
						"Imposta 'allow_artifact_rebuild=True' per consentirne la rigenerazione."
					) from error

				print(
					"\n"
					f"File degli split non disponibile: '{fold_splits_path}'. \n"
					"Rigenerazione esplicita abilitata tramite 'allow_artifact_rebuild=True'."
					"Non è possibile garantire gli split dell'esperimento originale."
				)

			if new_splits_path is not None and not rc.is_diagnostic:
				atomic_write(
					new_splits_path,
					lambda stream: np.savez_compressed(stream, **split_payload)
				)

			# end if rc.launch.exec_mode_train

		# Calcolo dei DataLoader per il fold corrente (usa batch_size del fit principale).
		loaders = compute_data_loaders(
			raw_inputs, y_encoded, metadata,
			indices["train"], indices["val"], indices["test"],
			artifact_dir, output_dir,
			num_classes, pin_memory, dtype, sc.fit.training.batch_size,
			sc, rc,
		)

		return tuple(indices.values()), loaders

		# end prepare_fold

	#	-----------------------------------------------------------------	#

	return folds, class_names, input_shapes, prepare_fold

	# end
