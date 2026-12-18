"""
	## traffic_dataset.py \n
	*di Mario Gabriele Carofano*

	---

	Modulo per il caricamento, la conversione e la preparazione dei dataset di traffico di rete mobile utilizzati nel progetto.
	
	Raccoglie le funzionalità per caricare le sequenze di pacchetti (dai dataset MIRAGE in formato "pickle") e per generare, salvare o recuperare le corrispondenti rappresentazioni Flowpic (dataset di istogrammi 2D). Gestisce inoltre la codifica delle etichette, il sottocampionamento e la suddivisione dei dati per i protocolli di holdout e cross-validation. Infine, include la classe TrafficDataset, che verifica gli array di feature, etichette ed eventuali lunghezze valide, e li converte in tensori su CPU.

	Nota: la costruzione dei batch è affidata al DataLoader, mentre il trasferimento dei tensori sui dispositivi di esecuzione resta a carico dei cicli di addestramento e valutazione.
"""

#   ########################################################################    #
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
from Source.utils import \
	atomic_dump_json, \
	atomic_write, \
	check_integer_array, \
	check_positive_int, \
	custom_tqdm

#   ########################################################################    #
#	Funzioni di analisi e conversione del traffico di rete mobile

def remove_padding(flow: np.ndarray) -> np.ndarray:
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

		#   ########################################################    #
		#	Stampa di shape e metadati del flusso

		print(f"\n[DEBUG] Elaborazione del flusso n.{fid}")

		print(f"\nShape: {histograms[did].shape}")
		print(f"Metadata:\n{flow_metadata.to_string(index=False)}")

		#   ########################################################    #
		#	Stampa degli elementi non nulli
		#	Mostra le coordinate (riga, colonna) e il valore corrispondente.

		rows, cols = np.nonzero(flow)
		values = flow[rows, cols]

		print("\nCoordinate degli elementi non nulli:")
		for r, c, v in zip(rows, cols, values):
			print(f"[{r},{c}] = {v:.8f}", end=" | ")
		print()

		#   ########################################################    #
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
	) -> tuple[np.ndarray, pd.DataFrame]:
	
	""" Converte un file .pickle di traffico di rete in un dataset
	adatto all'architettura FlowPic, da utilizzare come input alla CNN.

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
	- PL (Packet Length)        : Dimensione del payload IP in byte
	- WIN (TCP Window Size)     : Dimensione finestra TCP (0.0 per UDP).
	- IAT (Inter-Arrival Time)  : Tempo tra pacchetti consecutivi in microsecondi.

	Args:
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		numpy.ndarray: Array di shape (N, 1, D, D) contenente gli istogrammi 2D delle sessioni di traffico, dove N è il numero di finestre temporali valide e D è la dimensione dell'istogramma, calcolata in base ai parametri MTU e BIN_SIZE. Restituisce un array vuoto di shape (0, 1, D, D) se nessuna finestra valida viene trovata nel file. \n

		**pd.DataFrame** \n
		DataFrame contenente i metadati dei flussi validi, con le colonne "FlowID", "DatasetID", "Label".
	"""

	#   ####################################################################    #
	#   INIZIALIZZAZIONE

	file_path = Path(f"{rc.launch.dataset}.pickle")
	if rc.flags.debug:
		print(f"[DEBUG] Inizio conversione del file: {file_path}")

	dataset = []

	flow_ids = []
	dataset_ids = []
	labels = []
	real_packets = []

	counter = {
		# Contatore delle finestre temporali valide.
		"valid": 0,

		# Contatore delle finestre temporali scartate perché non contengono pacchetti reali (solo padding).
		"no_real_packets": 0,

		# Contatore delle finestre temporali scartate per durata non valida.
		"invalid_duration": 0,

		# Contatore delle finestre temporali scartate per numero di pacchetti insufficiente.
		"insufficient_packets": 0,

		# Contatore delle finestre temporali scartate per dimensione insufficiente.
		"insufficient_dim": 0,

		# Contatore delle finestre temporali scartate per durata insufficiente.
		"insufficient_tps": 0
	}

	min_packets = min_dim = min_duration = None
	if sc.traffic.filters:
		# Numero minimo di pacchetti che una finestra deve contenere per essere considerata valida.
		min_packets = sc.traffic.filters.min_packets

		# Numero minimo di byte che una finestra deve contenere per essere considerata valida.
		min_dim = sc.traffic.filters.min_dim

		# Durata minima in millisecondi che una finestra deve coprire per essere considerata valida.
		min_duration = sc.traffic.filters.min_duration

	if rc.flags.debug:
		print(f"[DEBUG] Parametri di filtro\n")
		print(f"MIN_PACKETS: {min_packets}" if min_packets is not None else "")
		print(f"MIN_DIM: {min_dim}" if min_dim is not None else "")
		print(f"MIN_DURATION: {min_duration}" if min_duration is not None else "")
		print("\n")

	#   ####################################################################    #
	#   LETTURA DEL FILE PICKLE

	with open(f"Dataset/{file_path}", 'rb') as file:

		# Il file pickle di un dataset Mirage contiene due oggetti serializzati:
		# 1. Una lista di array NumPy, dove ogni array rappresenta un flusso di traffico.
		# 2. Un array NumPy di etichette (nomi delle applicazioni o attività) corrispondenti ai flussi.

		x_raw = pickle.load(file)
		y_raw = np.array(pickle.load(file))

		#   ################################################################    #
		#   Recupero dei biflussi selezionati.

		if rc.launch.flows_to_inspect is not None:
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

		#   ################################################################    #
		#   Definizione della barra di avanzamento con tqdm.

		progress = custom_tqdm(
			iterable,
			total = total,
			desc = "Elaborazione flussi",
			leave = False,

			# Nasconde la barra di avanzamento se il debug è attivo, per evitare output ridondanti.
			disable = rc.flags.debug_cycle,
		)

		#   ################################################################    #
		#   Inizio del ciclo di elaborazione dei flussi.

		for (i, flow, label) in progress:

			#   ############################################################    #
			#   Stampa un messaggio di debug all'inizio per monitorare l'avanzamento.

			if rc.flags.debug_cycle:
				print(f"[DEBUG] Elaborazione del flusso n.{i}")
				print(f"[DEBUG] Etichetta: {label}")
				print(f"[DEBUG] Numero di pacchetti nel flusso: {flow.shape[0]}\n")

			#   ############################################################    #
			#   Cancellazione dei pacchetti di padding

			real_rows, padding_rows = remove_padding(flow)

			# Si salta il flusso se non contiene pacchetti reali.
			if len(real_rows) == 0:
				counter["no_real_packets"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato: nessun pacchetto reale trovato.")
				continue

			#   ############################################################    #
			#   Estrazione dei timestamp e delle dimensioni dei pacchetti

			# Array dei timestamp di arrivo di ciascun pacchetto, espressi in millisecondi assoluti dall'inizio della cattura.
			# Dato che i timestamp nel dataset grezzo sono in microsecondi, si divide per 1000.0 per ottenere i millisecondi.
			ts = np.cumsum(real_rows[:, 3], dtype=np.float64) / 1000.0

			# Array delle dimensioni in byte di ciascun pacchetto,
			# nell'ordine corrispondente ai timestamp.
			sizes = real_rows[:, 1].astype(int)

			if rc.flags.debug_cycle:
				print(f"[DEBUG] Timestamp e dimensioni pacchetti:")
				print(pd.DataFrame({'Size': sizes, 'Timestamp': ts}), "\n")

			#   ############################################################    #
			#   Applicazione di filtri di qualità.

			if (
				# I valori dei timestamp devono essere finiti.
				not np.isfinite(ts).all()

				# I timestamp devono essere in ordine crescente.
				or np.any(np.diff(ts) < 0)
			):
				counter["invalid_duration"] += 1
				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} scartato per durata non valida.")
				continue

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

			#   ############################################################    #
			#   Costruzione dell'istogramma 2D.

			# Aggiungi 'padding_rows' zeri all'inizio di ts e sizes.
			if len(real_rows) + len(padding_rows) != len(flow):
				ts = np.pad(ts, (len(padding_rows), 0), mode='constant', constant_values=0.0)
				sizes = np.pad(sizes, (len(padding_rows), 0), mode='constant', constant_values=0.0)

				if rc.flags.debug_cycle:
					print(f"[DEBUG] Flusso n.{i} contiene {len(real_rows)} pacchetti reali e {len(padding_rows)} pacchetti di padding.")
					print(f"[DEBUG] sizes.shape = {sizes.shape}, ts.shape = {ts.shape}")
				
				# end if

			if rc.flags.debug_cycle:
				print(f"[DEBUG] Pacchetti reali del flusso n.{i}:")
				print(pd.DataFrame(real_rows, columns=['DIR', 'PL', 'TCPWIN', 'IAT']), "\n")

			hist = session_2d_histogram(
				sizes, ts,
				sc.traffic.mtu, sc.traffic.bin_size,
				plot = rc.flags.debug_cycle,
				title = f"Flusso n.{i} ({label})"
			)

			#   ########################################################    #
			#   Aggiunta dell'istogramma al dataset.

			flow_ids.append(i)
			dataset_ids.append(counter["valid"])
			labels.append(label)
			real_packets.append(len(real_rows))

			dataset.append([hist])
			counter["valid"] += 1

			# end for (i, (flow, label))

		# end open
	
	#   ####################################################################    #
	#   RITORNO DEL DATASET e dei METADATI

	debug_counter = pd.DataFrame(counter, index=["[DEBUG] Conteggio dei pacchetti"]).T
	if debug_counter is not None and not debug_counter.empty:
		assert debug_counter.sum().iloc[0] == total, \
			"[ERROR] Il conteggio dei pacchetti non corrisponde al numero di flussi in input."

	dim = sc.traffic.mtu // sc.traffic.bin_size
	ret = (np.asarray(dataset, dtype=np.float32) if dataset
		   else np.empty((0, 1, dim, dim), dtype=np.float32))

	metadata = pd.DataFrame({
		"FlowID": flow_ids,
		"DatasetID": dataset_ids,
		"Label": labels,
		"RealPackets": real_packets,
	})

	# Se il flag di debug è attivo, si stampano informazioni dettagliate sui flussi specificati.
	if rc.flags.debug:
		print(f"\n[DEBUG] Conversione completata.")
		print(debug_counter)
		print(f"\n[DEBUG] Numero totale di flussi nel file: {len(x_raw)}")
		print(f"[DEBUG] Percentuale di finestre temporali valide: {counter['valid']}/{len(x_raw)} = {counter['valid']/len(x_raw) * 100:.2f}%")
		print(f"[DEBUG] Dimensione del dataset risultante: {ret.shape}")

		flow_debug(ret, metadata, rc)

		# end if

	return ret, metadata

	# end

def session_2d_histogram(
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

	#   ####################################################################    #
	#   Inizializzazione e controllo di validità degli argomenti.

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
	
	if np.any((sizes < 0) | (sizes > mtu)):
		raise ValueError(
			"Errore nel caricamento di 'sizes': \n"
			"Trovati valori al di fuori dell'intervallo [0, MTU]."
		)

	#   ####################################################################    #
	#   Costruzione del FlowPic (istogramma 2D dei pacchetti).
	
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

	#   ####################################################################    #
	#   Normalizzazione rispetto al numero di pacchetti.
	#   Normalizza l'istogramma in modo che la somma di tutti i pixel sia 1.

	if H.sum() > 0:
		H = H / H.sum()

	#   ####################################################################    #
	#   Visualizzazione opzionale dell'istogramma.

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

	#   ####################################################################    #
	#   Ritorno della matrice 2D normalizzata.

	# Converte i conteggi in numeri a virgola mobile a 32 bit per ridurre
	# l'uso di memoria, dato che i valori sono normalizzati tra 0 e 1.
	return H.astype(np.float32)

	# end

#	####################################################################	#
#	Funzioni di caricamento, suddivisione ed elaborazione dei dati

def split_dataset(
		features, labels,
		sc: SessionConfig,
		rc: RuntimeConfig
	) -> list:
	"""Suddivide il dataset in folds per la K-fold cross-validation.

	Args:
		features (array-like): Array contenente i dati grezzi del dataset.
		labels (array-like): Array contenente le etichette codificate del dataset.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		list: Una lista contenente le suddivisioni del dataset in folds.
	"""

	#	################################################################	#
	#	Verifica dei parametri

	if sc.kfold.test_folds > len(features):
		raise ValueError("Il numero di folds non può superare il numero di campioni nel dataset!")

	#	################################################################	#
	#	CASO SPECIALE: fold unico.

	# Nel caso in cui si vuole una singola iterazione, si restituisce l'intero dataset come unico fold. Si effettua comunque la separazione in una porzione temporanea e una porzione dedicata al Test.
	if sc.kfold.test_folds == 1:

		if sc.kfold.test_ratio is None:
			raise ValueError("La dimensione del test set deve essere specificata quando si utilizza un unico fold.")

		train_indices, test_indices = train_test_split(
			np.arange(len(features)),
			test_size=sc.kfold.test_ratio,
			stratify=labels,
			random_state=rc.launch.random_seed
		)

		folds = [(train_indices, test_indices)]

	#	################################################################	#
	#	Suddivisione del dataset in folds.

	else:

		skf = StratifiedKFold(
			n_splits = sc.kfold.test_folds,
			shuffle = True,
			random_state = rc.launch.random_seed
		)

		folds = list(skf.split(features, labels))

	#	################################################################	#
	#	Verifica e ritorno dei folds generati.

	if len(folds) != sc.kfold.test_folds:
		raise ValueError(
			"Errore nella generazione dei folds: "
			f"Attesi: {sc.kfold.test_folds} fold, "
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
		x_temp, y_temp,
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple[np.ndarray, np.ndarray]:
	"""Suddivide il dataset temporaneo per il training in Train e Validation in base ai parametri della sessione corrente.

	Args:
		x_temp (np.ndarray): Array contenente gli indici di training temporanei.
		y_temp (np.ndarray): Array contenente le etichette codificate corrispondenti agli indici di training temporanei.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		tuple: Una tupla contenente gli indici di training e validation suddivisi.
	"""

	#	################################################################	#
	#	Suddivisione del dataset in Train e Validation.

	val_fraction_of_temp = sc.kfold.val_ratio / (sc.kfold.train_ratio + sc.kfold.val_ratio)
	train_indices, val_indices = train_test_split(
		x_temp,
		test_size=val_fraction_of_temp,
		stratify=y_temp,
		random_state=rc.launch.random_seed
	)

	train_indices = np.asarray(train_indices, dtype=np.int64)
	val_indices = np.asarray(val_indices, dtype=np.int64)

	return train_indices, val_indices

	# end

def extract_subset(X_raw, y_encoded, metadata, indices):
	"""Estrae feature, etichette e metadati per gli indici specificati."""

	return (
		X_raw[indices],
		y_encoded[indices],
		metadata.iloc[indices].copy().reset_index(drop=True)
	)

	# end

def build_scaler(
		X_train: np.ndarray, lengths_train: np.ndarray,
		fold_scaler_path: Path,
		save_path: Path,
		sc: SessionConfig,
		rc: RuntimeConfig
	):
	"""Costruisce e restituisce lo scaler per il training set.

	Args:
		X_train (np.ndarray): Array contenente i dati del training set.
		lengths_train (np.ndarray): Array contenente le lunghezze valide per ciascun campione del training set.
		fold_scaler_path (Path): Percorso del file in cui salvare o caricare lo scaler.
		save_path (Path): Percorso del file in cui salvare lo scaler.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Raises:
		FileNotFoundError: Se il file dello scaler non è disponibile in modalità di valutazione.
		ValueError: Se lo scaler caricato non corrisponde alla strategia di preprocessing selezionata.
		ValueError: Se lo scaler caricato non è compatibile con il numero di feature del training set.
	
	Returns:
		Scaler adattato sui dati del training set.
	"""

	n_features = X_train.shape[-1]

	check_minmax = lambda scaler: \
		sc.preprocessing.strategy == "MinMax" and \
		not isinstance(scaler, MinMaxScaler)

	check_log1p = lambda scaler: \
		sc.preprocessing.strategy == "Log1p" and \
		not isinstance(scaler, FunctionTransformer) and \
		scaler.func is not np.log1p

	scaler = None

	#	################################################################	#
	#	Per la modalità di valutazione (con scaler disponibile):
	#	Prova a recuperare lo scaler dal checkpoint.

	if not rc.launch.exec_mode_train:
		if fold_scaler_path.is_file():

			with fold_scaler_path.open("rb") as stream:
				scaler = pickle.load(stream)

			if check_minmax(scaler):
				raise ValueError("Lo scaler caricato non corrisponde alla strategia di preprocessing MinMax.")
			if check_log1p(scaler):
				raise ValueError("Lo scaler caricato non corrisponde alla strategia di preprocessing Log1p.")

			if getattr(scaler, "n_features_in_", None) != n_features:
				raise ValueError(
					"Errore nel caricamento dello scaler: \n"
					"Lo scaler caricato non è compatibile con il numero di feature del training set."
				)

		else:
			print(
				"\nErrore nel caricamento dello scaler: \n"
				f"Scaler del checkpoint non disponibile: '{fold_scaler_path}' \n"
				"Non è possibile garantire il preprocessing originale."
			)

	#	################################################################	#
	#	Per la modalità di addestramento (o valutazione senza scaler disponibile):
	#	Crea e adatta lo scaler sui dati del training set corrente.

	if scaler is None:
		if sc.preprocessing.strategy == "MinMax":
			scaler = MinMaxScaler(feature_range=(0, 1))

		if sc.preprocessing.strategy == "Log1p":
			# Esalta i bin con pochi pacchetti rispetto ai burst dominanti.
			scaler = FunctionTransformer(func=np.log1p, validate=True)

		else:
			# Controllo già eseguito in configuration.py
			pass

		if lengths_train is not None and sc.preprocessing.apply_length_mask:
			valid_train = np.arange(X_train.shape[1])[None, :] < lengths_train[:, None]
			fit_data = X_train[valid_train]
		else:
			fit_data = X_train.reshape(-1, n_features)

		scaler.fit(fit_data)

		# Sceglie il percorso appropriato in base alla modalità di esecuzione.
		target = fold_scaler_path if rc.launch.exec_mode_train else save_path
		if target is not None:
			target.parent.mkdir(parents=True, exist_ok=True)
			atomic_write(target, lambda stream: pickle.dump(scaler, stream))

		if not rc.launch.exec_mode_train:
			print(f"\nScaler salvato in {target}")

		# end if scaler

	return scaler

	# end

#   ########################################################################    #
#	Dataset per la gestione del traffico di rete mobile.

class TrafficDataset(Dataset):
	"""Dataset di traffico mobile con feature ed etichette memorizzate in CPU. Verifica gli array di feature e etichette, li converte in tensori mantenuti sulla CPU e applica, se indicata, una trasformazione a ciascun campione.
	
	## Note \n
	- Il trasferimento sul device viene gestito nel loop di esecuzione. Inoltre, si lascia al `DataLoader` la costruzione dei batch e la gestione del memory pinning, ottimizzando così le prestazioni complessive.

	Args:
		X_raw (np.ndarray): Array delle feature dei campioni.
		y_raw (np.ndarray): Array delle etichette corrispondenti ai campioni.
		lengths (np.ndarray | None): Array delle lunghezze dei campioni, se applicabile.
		num_classes (int): Numero di classi presenti nel dataset.
		dtype (torch.dtype): Tipo di dato dei tensori delle feature.
		transform (callable, optional): Funzione di trasformazione da applicare ai campioni.

	Raises:
		TypeError: Se i parametri di input non sono del tipo corretto.
		ValueError: Se i vettori in input non sono compatibili tra loro.
	"""

	def __init__(
			self,
			X_raw: np.ndarray, y_raw: np.ndarray, metadata: np.ndarray,
			lengths: np.ndarray | None,
			num_classes: int,
			dtype: torch.dtype,
			transform=None,
		):

		#   ############################################################    #
		#	Verifica degli input.
		#	I dati devono essere già validati e preprocessati dal chiamante.

		if not isinstance(X_raw, np.ndarray):
			raise TypeError("Il tensore di campioni in input deve essere un array NumPy.")

		if X_raw.ndim < 2 or not np.issubdtype(X_raw.dtype, np.floating):
			raise TypeError(
				"Errore nel caricamento dell'array delle feature: \n"
				"Atteso: array 2D di float. "
				f"Ricevuto: shape {X_raw.shape}, dtype {X_raw.dtype}"
			)

		if not isinstance(y_raw, np.ndarray):
			raise TypeError("Il vettore di etichette deve essere un array NumPy.")

		if y_raw.ndim != 1 or not np.issubdtype(y_raw.dtype, np.integer):
			raise TypeError(
				"Errore nel caricamento del vettore delle etichette: \n"
				"Atteso: vettore 1D di interi. "
				f"Ricevuto: shape {y_raw.shape}, dtype {y_raw.dtype}"
			)

		if not isinstance(metadata, pd.DataFrame):
			raise TypeError("La tabella dei metadati deve essere un DataFrame.")

		if len(X_raw) != len(y_raw) or len(X_raw) != len(metadata):
			raise ValueError(
				"Features, etichette e metadati devono avere lo stesso numero di campioni. "
				f"Ricevuto: len(X_raw)={len(X_raw)}, len(y_raw)={len(y_raw)}, len(metadata)={len(metadata)}"
			)

		if dtype not in (torch.float32, torch.float64):
			raise TypeError(
				"Il tipo di dato deve essere torch.float32 o torch.float64. \n"
				f"Ricevuto: {dtype}"
			)

		if transform is not None and not callable(transform):
			raise TypeError(
				"Il parametro 'transform' deve essere una funzione. \n"
				f"Ricevuto: {type(transform)}"
			)

		if lengths is not None:
			if not isinstance(lengths, np.ndarray):
				raise TypeError("Il vettore delle lunghezze deve essere un array NumPy.")
			if lengths.ndim != 1 or not np.issubdtype(lengths.dtype, np.integer):
				raise TypeError(
					"Il vettore delle lunghezze deve essere un array 1D. "
					f"Ricevuto: shape {lengths.shape}, dtype {lengths.dtype}"
				)
			if len(lengths) != len(y_raw):
				raise ValueError(
					"Il vettore delle lunghezze non è compatibile con il vettore delle etichette. "
					f"Ricevuto: len(lengths)={len(lengths)}, len(y_raw)={len(y_raw)}"
				)

		self.metadata = metadata
		self.num_classes = num_classes
		self.transform = transform

		#   ############################################################    #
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

#   ########################################################################    #
#	Funzioni principali

def load_dataset(
		dataset_path: Path,
		labels_map_path: Path,
		reference_labels_path: Path,
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple[np.ndarray, np.ndarray, pd.DataFrame, list]:
	"""Carica il dataset dal file PICKLE specificato.

	Se il flag `is_flowpic` è impostato su True nella configurazione della sessione, questa funzione dovrebbe caricare il dataset FlowPic precomputato dal file .npz corrispondente.

	Args:
		dataset_path (Path): Percorso completo del dataset da caricare.
		labels_map_path (Path): Percorso del file di output per la mappatura delle etichette. 
		reference_labels_path (Path): Percorso del file JSON contenente la mappatura di riferimento delle etichette.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.
	
	Returns:
		tuple[np.ndarray, np.ndarray, pd.DataFrame, list]: Una tupla contenente i dati dei flussi (X_raw), il vettore di etichette codificate (y_encoded) e i relativi metadati (metadata), insieme ai nomi delle classi (class_names).
	"""

	#	################################################################	#
	#	Verifica dei parametri e inizializzazione.

	if not isinstance(dataset_path, Path):
		raise ValueError(
			"Errore nel caricamento del dataset. \n"
			f"Il percorso del dataset non è un oggetto Path valido. \n"
			f"Ricevuto: '{type(dataset_path)}'"
		)

	dataset_name = Path(rc.launch.dataset).stem

	#	################################################################	#
	#	Elaborazione del dataset in formato MIRAGE (sequenza di pacchetti).

	if not sc.model.is_flowpic:

		if not dataset_path.exists():
			raise ValueError(
				"Errore nel caricamento del dataset Mirage. \n"
				f"Il percorso del dataset non esiste. \n"
				f"Ricevuto: '{dataset_path}'"
			)

		if not dataset_path.is_dir():
			raise ValueError(
				"Errore nel caricamento del dataset Mirage. \n"
				f"Il percorso del dataset non è una directory. \n"
				f"Ricevuto: '{dataset_path}'"
			)

		pickle_path = dataset_path / f"{dataset_name}.pickle"

		# Il file pickle contiene due oggetti salvati in sequenza:
		# 1. X_raw : i dati numerici dei flussi di traffico, in formato numpy array.
		# 2. y_raw : le etichette corrispondenti ai flussi.
		# Ogni chiamata a pickle.load() legge il successivo oggetto nel file.
		with open(pickle_path, "rb") as f:
			X_raw = np.array(pickle.load(f), dtype=np.float32)
			y_raw = np.array(pickle.load(f))

		print(f"\nCaricato dataset (shape={X_raw.shape}) da: {pickle_path}")

		metadata = pd.DataFrame({
			"FlowID": np.arange(len(X_raw)),
			"DatasetID": np.arange(len(X_raw)),
			"Label": y_raw,
			"RealPackets": np.array([len(remove_padding(flow)[0]) for flow in X_raw]),
		})

		# # Caricamento dei metadati in formato CSV.
		# metadata_flowpic = pd.read_csv("/Users/mgcarofano/Documents/Magistrale UNINA/QML-for-Traffic-Classification/Dataset/flowpic/2019/mirage2019_LOPEZ_lopez_lopez_100P_4F_APP_xST_PAD_metadata.csv")

		# assert metadata.shape == metadata_flowpic.shape, \
		# 	"I metadati non hanno la stessa forma." \
		# 	f"Mirage: {metadata.shape}, Flowpic: {metadata_flowpic.shape}"
		# diff = metadata.compare(
		# 	metadata_flowpic,
		# 	result_names=("metadata", "metadata_flowpic"),
		# )

		# print(f"Numero di righe diverse: {len(diff)}")
		# print(diff)

	#	################################################################	#
	#	Elaborazione del dataset in formato FLOWPIC (istogrammi 2D).

	elif sc.model.is_flowpic:

		npz_path = dataset_path / f"{dataset_name}.npz"
		meta_path = dataset_path / f"{dataset_name}.csv"

		if not npz_path.is_file() or not meta_path.is_file():

			npz_path.parent.mkdir(parents=True, exist_ok=True)
			meta_path.parent.mkdir(parents=True, exist_ok=True)

			# Se i file precomputati non esistono, vengono generati utilizzando mirage_pickle_converter().
			histograms, metadata = mirage_pickle_converter(sc, rc)

			# Salvataggio degli istogrammi 2D FlowPic in formato NumPy.
			np.savez_compressed(npz_path, data=histograms)
			print(f"\nSalvato dataset (shape={histograms.shape}) in: {npz_path}")

			# Salvataggio dei metadati in formato CSV.
			metadata.to_csv(
				meta_path,
				index=False,
				lineterminator="\n",
			)
			print(f"Salvati metadati (di {len(metadata)} righe) in: {meta_path} ")

		else:

			if not dataset_path.exists():
				raise ValueError(
					"Errore nel caricamento del dataset Flowpic. \n"
					f"Il percorso del dataset non esiste. \n"
					f"Ricevuto: '{dataset_path}'"
				)

			if not dataset_path.is_dir():
				raise ValueError(
					"Errore nel caricamento del dataset Flowpic. \n"
					f"Il percorso del dataset non è una directory. \n"
					f"Ricevuto: '{dataset_path}'"
				)

			# Caricamento degli istogrammi 2D FlowPic precomputati.
			with np.load(npz_path, allow_pickle=False) as archive:
				histograms = archive["data"].astype(np.float32, copy=False)

			# Caricamento dei metadati in formato CSV.
			metadata = pd.read_csv(meta_path)

			print(f"\nCaricato dataset (shape={histograms.shape}) da: {npz_path}")
			print(f"Caricati metadati (di {len(metadata)} righe) da: {meta_path} ")

			# end if

		# # Prima di procedere con split/training, si verifica che gli istogrammi e i metadati siano allineati.
		# if histograms.shape[0] != len(metadata):
		# 	raise ValueError("Disallineamento tra istogrammi e metadati!")

		X_raw = histograms
		y_raw = metadata["Label"].values

	# end if is_flowpic

	#	################################################################	#
	#	Verifica della correttezza dei dati.
	
	if X_raw is None or len(X_raw) == 0:
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Dati mancanti."
		)
	
	if y_raw is None or len(y_raw) == 0:
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Etichette mancanti."
		)

	if len(X_raw) != len(y_raw):
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Dati e etichette non sono allineati."
		)

	if not sc.model.is_flowpic:
		if X_raw.ndim != 3 or min(X_raw.shape[1:]) < 1:
			raise ValueError(
				"Formato del dataset Mirage non valido. \n"
				f"Atteso: dimensioni positive. "
				f"Ricevuto: {X_raw.shape}."
			)
		
		X_raw = np.ascontiguousarray(X_raw, dtype=np.float32)
		if not np.isfinite(X_raw).all():
			raise ValueError("Errore nel calcolo del dataset Mirage: valori non finiti.")
		
	elif sc.model.is_flowpic:
		dim = sc.traffic.mtu // sc.traffic.bin_size
		expected = (1, dim, dim)
		if X_raw.ndim != 4 or tuple(X_raw.shape[1:]) != expected:
			raise ValueError(
				"Formato del dataset Flowpic non valido. \n"
				f"Atteso: (N, {expected}), "
				f"Ricevuto: {X_raw.shape}."
			)
		
		if not np.isfinite(X_raw).all() or np.any(X_raw < 0):
			raise ValueError(
				"Errore nel calcolo del dataset Flowpic: "
				"valori non finiti o negativi."
			)

		# end if

	#	################################################################	#
	#	Verifica della correttezza dei metadati.

	if metadata is None or not isinstance(metadata, pd.DataFrame):
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Metadati mancanti o non validi."
		)

	if list(metadata["DatasetID"]) != list(range(len(metadata))):
		raise ValueError(
			"Errore nella generazione del dataset: "
			"DatasetID non contiguo!"
		)

	if len(metadata) != len(y_raw) or not {"FlowID", "DatasetID"}.issubset(metadata):
		raise ValueError(
			"Errore nella generazione del dataset: "
			"Metadati incompleti o non allineati. \n"
			f"Atteso: {len(y_raw)} righe con colonne 'FlowID' e 'DatasetID'. \n"
			f"Ricevuto: {len(metadata)} righe con colonne {list(metadata.columns)}."
		)

	#	################################################################	#
	#	Riduzione del dataset (opzionale).

	# Se il rapporto di sub-sampling è inferiore a 1.0, si riduce il dataset di conseguenza.
	if sc.kfold.sub_sample_ratio < 1.0 and len(X_raw) > 0:
		selected_indices, _ = train_test_split(
			np.arange(len(X_raw)),
			train_size=sc.kfold.sub_sample_ratio,
			stratify=y_raw,
			random_state=rc.launch.random_seed
		)

		X_raw, y_raw, metadata = extract_subset(X_raw, y_raw, metadata, selected_indices)

		if len(X_raw) != len(y_raw) or len(y_raw) != len(metadata):
			raise ValueError("Disallineamento dopo la riduzione del dataset!")

		# end if SUB_SAMPLE_RATIO

	#	################################################################	#
	#	Generazione delle etichette per le classi del dataset.
	#	Codifica le etichette del dataset utilizzando LabelEncoder.

	le = LabelEncoder()

	y_encoded = le.fit_transform(y_raw)
	ordinal_classes = np.unique(y_encoded)
	labels_map = {}
	for l, c in zip(ordinal_classes, le.inverse_transform(ordinal_classes)):
		labels_map[int(l)] = c.item() if isinstance(c, np.generic) else c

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

		if Path(reference_labels_path).is_file():
			with Path(reference_labels_path).open(encoding="utf-8") as stream:
				config_labels_map = json.load(stream)

			# Le chiavi lette da JSON sono stringhe. Vengono prima convertite per essere confrontate.
			config_labels_map = {int(key): value for key, value in config_labels_map.items()}
			if config_labels_map != labels_map:
				raise ValueError(
					"Le etichette del dataset non corrispondono a quelle salvate nella configurazione. \n"
					f"Atteso: {len(config_labels_map)} etichette. \n{sorted(config_labels_map.values())} \n"
					f"Ricevuto: {len(labels_map)} etichette. \n{sorted(labels_map.values())}"
				)

		else:
			print("Mappatura originale assente: etichette ricostruite dal dataset corrente.")

		# end if

	#	################################################################	#
	#	Verifica e salvataggio delle etichette.

	num_classes = check_positive_int(len(labels_map), "num_classes")
	y_encoded = check_integer_array(y_encoded, num_classes, "y_encoded", allow_duplicates=True)
	if set(labels_map) != set(range(num_classes)):
		raise ValueError("Le chiavi di 'labels_map' non sono consecutive.")

	class_names = [labels_map[i] for i in range(num_classes)]

	if rc.launch.exec_mode_train or rc.flags.save_output:
		atomic_dump_json(labels_map_path, labels_map)

	return X_raw, y_encoded, metadata, class_names

	# end

def compute_data_loaders(
		X_raw, y_encoded, metadata,
		train_indices, val_indices, test_indices,
		fold_scaler_path,
		scaler_save_path,
		num_classes, pin_memory, dtype,
		sc: SessionConfig,
		rc: RuntimeConfig,
	):

	#	-------------------------------------------------------------	#
	#	Applicazione degli indici di suddivisione sul dataset completo.

	X_train, y_train, metadata_train = extract_subset(X_raw, y_encoded, metadata, train_indices)
	X_val, y_val, metadata_val = extract_subset(X_raw, y_encoded, metadata, val_indices)
	X_test, y_test, metadata_test = extract_subset(X_raw, y_encoded, metadata, test_indices)

	# Verifica della lunghezza dei set risultanti rispetto al dataset originale.
	if len(X_train) + len(X_val) + len(X_test) != len(X_raw):
		raise ValueError(
			"Errore nella verifica degli split: \n"
			"La somma dei campioni Train, Val e Test non corrisponde al totale!"
		)

	#	------------------------------------------------------------	#
	#	Estrazione delle lunghezze reali dei flussi (solo per dataset Mirage).

	lengths_train = None
	lengths_val = None
	lengths_test = None

	if not sc.model.is_flowpic:
		lengths = metadata["RealPackets"].to_numpy(dtype=np.int64)
		if np.any((lengths < 1)):
			raise ValueError(
				"Errore nel caricamento del vettore delle lunghezze: \n"
				"Ogni flusso Mirage deve contenere almeno un pacchetto reale."
			)

		height = X_raw.shape[1]
		if np.any((lengths > height)):
			raise ValueError(
				"Errore nel caricamento del vettore delle lunghezze: \n"
				"Ogni flusso Mirage non può contenere più pacchetti reali dell'altezza del tensore. \n"
			)
		
		lengths_train = lengths[train_indices]
		lengths_val = lengths[val_indices]
		lengths_test = lengths[test_indices]

	#	------------------------------------------------------------	#
	#	Costruzione dello scaler per il preprocessing dei dati.
	#	Oppure, se disponibile, recupera lo scaler associato al checkpoint del fold corrente.

	# Utilizza i dati di training e le lunghezze reali dei flussi.
	scaler = build_scaler(X_train, lengths_train, fold_scaler_path, scaler_save_path, sc, rc)

	#	------------------------------------------------------------	#
	#	Applicazione della strategia di data preprocessing.

	def apply_data_preprocessing(features, scaler, lengths):
		""" Applica il preprocessing ai dati utilizzando lo scaler specificato, lavorando solo sulle lunghezze valide dei campioni. """

		# Recupera l'altezza e la larghezza dell'input del modello.
		X_shape = features.shape
		height = X_shape[1]
		width = X_shape[-1]

		X_proc = features.astype(np.float32, copy=True)
		X_proc = X_proc.reshape(-1, width)
		X_proc = scaler.transform(X_proc)
		X_proc = X_proc.reshape(X_shape)

		# Caso Mirage: tensore 3D (N, H, W) con mascheramento tramite lengths.
		# Applicazione della maschera per azzerare i valori non validi, se richiesta.
		if lengths is not None and sc.preprocessing.apply_length_mask:
			valid = np.arange(height)[None, :] < lengths[:, None]
			X_proc[~valid] = 0.0

		#	################################################################	#

		return X_proc.astype(np.float32, copy=False)

		# end

	X_train = apply_data_preprocessing(X_train, scaler, lengths_train)
	X_val = apply_data_preprocessing(X_val, scaler, lengths_val)
	X_test = apply_data_preprocessing(X_test, scaler, lengths_test)

	#	------------------------------------------------------------	#
	#	Stampa di debug dei dataset di Train / Validation / Test.

	if rc.flags.debug:
		print(f"\nTrain shape: {X_train.shape} ({len(X_train) / len(X_raw):.1%})")
		print("Head:\n", metadata_train.head())
		print(f"\nValidation shape: {X_val.shape} ({len(X_val) / len(X_raw):.1%})")
		print("Head:\n", metadata_val.head())
		print(f"\nTest shape: {X_test.shape} ({len(X_test) / len(X_raw):.1%})")
		print("Head:\n", metadata_test.head())
	
	#   ------------------------------------------------------------    #
	#	Costruzione dell'oggetto Dataset per PyTorch.
	#	Costruzione dei DataLoader per PyTorch.
	#	Verifica della lunghezza dei Loader.

	def get_data_loader(
			features, labels, metadata, lengths,
			num_classes, dtype,
			shuffle=False, drop_last=False):
		""" Crea un DataLoader per il dataset specificato. La batch size è definita nella configurazione della sessione. Il numero di workers è impostato a 0. """

		ds = TrafficDataset(
			features, labels, metadata, lengths,
			num_classes, dtype
		)

		dl = DataLoader(
			ds, sc.fit.training.batch_size,
			num_workers=0,
			shuffle=shuffle, drop_last=drop_last,
			pin_memory=pin_memory,
		)

		if len(dl) == 0:
			raise ValueError(
				f"Il DataLoader è vuoto. "
				"Controlla la configurazione del dataset."
			)

		return dl

		# end
	
	train_loader = get_data_loader(
		X_train, y_train, metadata_train, lengths_train,
		num_classes=num_classes, dtype=dtype,
		shuffle=True, drop_last=True,
	)

	val_loader = get_data_loader(
		X_val, y_val, metadata_val, lengths_val,
		num_classes=num_classes, dtype=dtype,
	)

	test_loader = get_data_loader(
		X_test, y_test, metadata_test, lengths_test,
		num_classes=num_classes, dtype=dtype,
	)

	return train_loader, val_loader, test_loader

	# end

def prepare_data_pipeline(
		dataset_path: Path,
		labels_map_path: Path,
		reference_labels_path: Path,
		device: torch.device,
		dtype: torch.dtype,
		sc: SessionConfig,
		rc: RuntimeConfig,
	) -> tuple:
	"""Carica il dataset e pianifica gli split per holdout o cross-validation.

	Args:
		dataset_path (Path): Percorso del dataset da caricare.
		reference_labels_path (Path): Percorso del file JSON contenente la mappatura di riferimento delle etichette.
		device (torch.device): Il device su cui eseguire i calcoli.
		dtype (torch.dtype): Il tipo di dato da utilizzare per i tensori.
		sc (SessionConfig): Configurazione dei parametri di sessione per l'esperimento corrente.
		rc (RuntimeConfig): Configurazione dei parametri di runtime per l'esperimento corrente.

	Returns:
		tuple: la lista degli indici dei fold, i nomi delle classi ordinati per ID, la forma dell'input del modello, la funzione prepare_fold che costruisce gli split Train / Val / Test e restituisce gli indici e i DataLoader corrispondenti.
	"""

	#	-----------------------------------------------------------------	#

	# Caricamento del dataset grezzo e delle etichette codificate.
	X_raw, y_encoded, metadata, class_names = load_dataset(
		dataset_path, labels_map_path, reference_labels_path,
		sc, rc
	)

	input_shape = (X_raw.shape[-2], X_raw.shape[-1])

	# Generazione degli split per la cross-validation.
	folds = split_dataset(X_raw, y_encoded, sc, rc)

	#	-----------------------------------------------------------------	#

	def prepare_fold(fold_index: int, artifact_dir: Path, output_dir: Path = None):
		""" Prepara gli indici e i loader del fold richiesto. """

		fold_splits_path = artifact_dir / "split_indices.npz"
		fold_scaler_path = artifact_dir / "scaler.pkl"

		# In valutazione, gli artefatti rigenerati vanno nella nuova sessione, mai nel checkpoint.
		new_splits_path = output_dir / "split_indices.npz" if output_dir is not None else None
		new_scaler_path = output_dir / "scaler.pkl" if output_dir is not None else None

		num_classes = len(class_names)
		pin_memory = device.type == "cuda"

		# Calcolo degli indici di suddivisione del dataset in Train / Val / Test.
		non_test, test = folds[fold_index]
		train, val = split_train_val(non_test, y_encoded[non_test], sc, rc)

		indices = {
			name: check_integer_array(values, y_encoded.size, name)
			for name, values in (("train", train), ("val", val), ("test", test))
		}

		# Verifica e salvataggio degli indici di split.
		joined = np.concatenate(tuple(indices.values()))
		if not np.array_equal(np.sort(joined), np.arange(y_encoded.size)):
			raise ValueError(
				"Errore nella verifica degli split: \n"
				"Train / Validation / Test non disgiunti o incompleti."
			)

		if rc.launch.exec_mode_train:
			atomic_write(
				fold_splits_path,
				lambda stream: np.savez_compressed(stream, **indices),
			)

		else:
			try:
				with np.load(fold_splits_path, allow_pickle=False) as saved_indices:
					for name, current in indices.items():
						if not np.array_equal(saved_indices[name], current):
							raise ValueError(
								"Errore nel caricamento degli split: \n"
								f"Lo split '{name}' in 'fold{fold_index}' non coincide con quello del checkpoint."
							)
			except FileNotFoundError:
				print(
					"\nErrore nel caricamento degli split: \n"
					f"File degli split non disponibile: '{fold_splits_path}'. \n"
					"Non è possibile garantire gli split dell'esperimento originale."
				)

			if new_splits_path is not None:
				atomic_write(new_splits_path, lambda stream: np.savez_compressed(stream, **indices))

		# Calcolo dei data loader per il fold corrente.
		loaders = compute_data_loaders(
			X_raw, y_encoded, metadata,
			indices["train"], indices["val"], indices["test"],
			fold_scaler_path,
			new_scaler_path,
			num_classes, pin_memory, dtype,
			sc, rc,
		)

		return tuple(indices.values()), loaders

		# end prepare_fold

	#	-----------------------------------------------------------------	#

	return folds, class_names, input_shape, prepare_fold

	# end
