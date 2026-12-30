"""
    ## constants.py \n
    *di Mario Gabriele Carofano*

    ---

    Questo modulo centralizza il vocabolario globale delle opzioni ammissibili (e.g. costanti `AVAILABLE_*`), i nomi standardizzati utilizzati nei report e gli insiemi di chiavi attese per la validazione dei file JSON del framework QML, distinguendo ciò che il framework supporta (vedi questo file) dai valori di default e dalle scelte specifiche della singola sessione (vedi `configuration.py`).
"""

#   ####################################################################    #
#   Costanti condivise

TEST_METRIC_NAMES: tuple[str, ...] = (
    "test_loss", "test_accuracy", "test_macrof1", "test_weightedf1",
)

#   ####################################################################    #
#   Opzioni disponibili utilizzate in models.py

AVAILABLE_EMBEDDINGS: frozenset[str] = frozenset({
    "amplitude", "angle",
})

AVAILABLE_ENCODERS: frozenset[str] = frozenset({
    "dense", "cnn1d", "cnn2d_lstm", "resnet",
})

#   ####################################################################    #
#   Opzioni disponibili utilizzate in configuration.py

# PreprocessingConfig
AVAILABLE_PREPROCESSING_STRATEGIES: frozenset[str] = frozenset({
    "identity", "min_max", "log1p",
})

# TrainingConfig
AVAILABLE_MONITORED_METRICS: frozenset[str] = frozenset({
    "val_loss", "val_accuracy", "val_macrof1",
})

# OptimizerConfig
AVAILABLE_OPTIMIZERS: frozenset[str] = frozenset({
    "adam", "adamw", "sgd", "rmsprop",
})

# SchedulerConfig
AVAILABLE_SCHEDULERS: frozenset[str] = frozenset({
    "one_cycle", "linear", "step",
})

# LossConfig
AVAILABLE_LOSSES: frozenset[str] = frozenset({
    "cross_entropy", "weighted_cross_entropy",
    # "focal" # DISABILITATA
})

AVAILABLE_FOCAL_ALPHAS: frozenset[str] = frozenset({
    "class_weights", "uniform",
})

# QuantumConfig
AVAILABLE_QUANTUM_SIMULATORS: frozenset[str] = frozenset({
    "default.qubit",
})

# Identificatori nativi di PennyLane (mantengono la sintassi della libreria).
AVAILABLE_DIFF_METHODS: frozenset[str] = frozenset({
    "backprop", "parameter-shift",
})

# BranchConfig
AVAILABLE_INPUT_KINDS: frozenset[str] = frozenset({
    "packets", "histograms",
})

# FusionConfig
AVAILABLE_FUSION_STRATEGIES: frozenset[str] = frozenset({
    "concat",
})

AVAILABLE_FEATURE_NORMALIZATIONS: frozenset[str] = frozenset({
    "l2", "layernorm",
})

# LaunchConfig
AVAILABLE_REQUESTED_DEVICES: frozenset[str] = frozenset({
    "auto", "cpu", "cuda", "mps"
})

# ExecutionConfig
AVAILABLE_CLASSICAL_DTYPES: frozenset[str] = frozenset({
    "torch.float32", "torch.float64",
})

#   ####################################################################    #
#   Chiavi richieste per il caricamento da JSON (configuration.py)

REQUIRED_SESSION_SECTIONS: frozenset[str] = frozenset({
    "traffic", "kfold", "model",
})

REQUIRED_TRAFFIC_KEYS: frozenset[str] = frozenset({
    "mtu", "bin_size", "filters",
})

REQUIRED_BRANCH_KEYS: frozenset[str] = frozenset({
    "name", "architecture", "input_kind", "preprocessing", "fit",
})

REQUIRED_FIT_KEYS: frozenset[str] = frozenset({
    "training", "optimizer", "scheduler", "loss",
})

REQUIRED_RUNTIME_SECTIONS: frozenset[str] = frozenset({
    "flags", "launch",
})

REQUIRED_EXECUTION_KEYS: frozenset[str] = frozenset({
    "session_id", "classical_device", "classical_dtype",
})

#   ####################################################################    #
#   Chiavi ammesse per il caricamento da JSON (configuration.py)

ALLOWED_MODEL_SECTIONS: frozenset[str] = frozenset({
    "branches", "joint", "fusion",
})

ALLOWED_BRANCH_KEYS: frozenset[str] = \
    REQUIRED_BRANCH_KEYS | \
    frozenset({ "quantum", })
