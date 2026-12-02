from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict


class LoggingConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    prediction_samples: int = 4
    prediction_conf: float = 0.25


class ExperimentConfig(BaseModel):
    model_config = ConfigDict(extra='forbid')

    name: str
    model: str
    train: dict[str, Any]
    dry_run: dict[str, Any] = {}
    logging: LoggingConfig = LoggingConfig()


def load_config(path: Path, dry_run: bool = False) -> ExperimentConfig:
    config = ExperimentConfig.model_validate(yaml.safe_load(path.read_text(encoding='utf-8')))

    if dry_run:
        config = config.model_copy(update={'train': {**config.train, **config.dry_run}})

    return config


def make_run_dir(runs_dir: Path, name: str, git_sha: str, now: datetime) -> Path:
    run_dir = runs_dir / f'{now:%Y%m%d-%H%M%S}_{name}_{git_sha}'
    run_dir.mkdir(parents=True)

    return run_dir
