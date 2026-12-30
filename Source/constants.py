"""
    ## constants.py \n
    *di Mario Gabriele Carofano*

    ---

    Questo modulo centralizza il vocabolario globale delle opzioni ammissibili (e.g. costanti `AVAILABLE_*`, ...) e i nomi standardizzati utilizzati nei report del framework QML, distinguendo ciò che il framework supporta (vedi questo file) dai valori di default e dalle scelte specifiche della singola sessione (vedi `configuration.py`)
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

# ExecutionConfig
AVAILABLE_CLASSICAL_DTYPES: frozenset[str] = frozenset({
    "torch.float32", "torch.float64",
})
