import dataclasses
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass
class DataConfig:
    root: str
    batch_size: int
    num_workers: int
    train_ratio: float
    val_ratio: float


@dataclass
class ModelConfig:
    type: str
    num_node_features: int
    num_edge_features: int
    hidden_dim: int
    num_layers: int
    heads: int
    dropout: float
    num_tasks: int
    global_pool: str


@dataclass
class TrainingConfig:
    max_epochs: int
    lr: float
    weight_decay: float
    device: str
    log_interval: int
    early_stopping_patience: int
    checkpoint_dir: str


@dataclass
class LoggingConfig:
    tensorboard_dir: str
    save_best_metric: str


@dataclass
class ExperimentConfig:
    experiment_name: str
    data: DataConfig
    model: ModelConfig
    training: TrainingConfig
    logging: LoggingConfig


def _dict_to_dataclass(cls, d: Dict[str, Any]):
    return cls(**d)


def load_config(path: str | Path) -> ExperimentConfig:
    path = Path(path)
    with path.open() as f:
        cfg = yaml.safe_load(f)

    return ExperimentConfig(
        experiment_name=cfg["experiment_name"],
        data=_dict_to_dataclass(DataConfig, cfg["data"]),
        model=_dict_to_dataclass(ModelConfig, cfg["model"]),
        training=_dict_to_dataclass(TrainingConfig, cfg["training"]),
        logging=_dict_to_dataclass(LoggingConfig, cfg["logging"]),
    )


def asdict(cfg: ExperimentConfig) -> Dict[str, Any]:
    return dataclasses.asdict(cfg)
