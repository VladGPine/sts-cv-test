import argparse
import platform
from datetime import datetime
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from src.utils import file_sha256, git_commit, git_is_dirty


DEFAULT_RUNS_DIR = Path('runs')
DEFAULT_MANIFEST = Path('reports/manifest.sha256')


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


def collect_run_info(
        config_path: Path,
        data_path: Path,
        manifest_path: Path,
        dry_run: bool,
        started_at: datetime
) -> dict[str, Any]:
    import torch
    import ultralytics

    return {
        'started_at': started_at.isoformat(timespec='seconds'),
        'dry_run': dry_run,
        'config_file': config_path.as_posix(),
        'code': {'git_commit': git_commit(), 'uncommitted_changes': git_is_dirty()},
        'dataset': {
            'yaml': data_path.as_posix(),
            'yaml_sha256': file_sha256(data_path),
            'manifest_sha256': file_sha256(manifest_path) if manifest_path.exists() else None,
        },
        'versions': {
            'python': platform.python_version(),
            'torch': str(torch.__version__),
            'ultralytics': str(ultralytics.__version__),
        },
    }


def validation_images(data_path: Path, count: int) -> list[Path]:
    from ultralytics.data.utils import check_det_dataset

    val_dir = Path(check_det_dataset(str(data_path))['val'])
    images = sorted(path for path in val_dir.iterdir() if path.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp'})
    return images[:count]


def run(config_path: Path, data_path: Path, dry_run: bool, runs_dir: Path = DEFAULT_RUNS_DIR,
        manifest_path: Path = DEFAULT_MANIFEST) -> Path:
    from ultralytics import YOLO

    from src.tensorboard_logger import TensorBoardLogger

    config = load_config(config_path, dry_run=dry_run)
    started_at = datetime.now()
    name = f'{config.name}-dryrun' if dry_run else config.name
    run_dir = make_run_dir(runs_dir, name, git_commit(), started_at)

    run_info = collect_run_info(config_path, data_path, manifest_path, dry_run, started_at)
    (run_dir / 'run_info.yaml').write_text(
        yaml.safe_dump({**run_info, 'config': config.model_dump()}, allow_unicode=True, sort_keys=False),
        encoding='utf-8',
    )

    logger = TensorBoardLogger(run_dir)
    logger.log_run_info(config.model_dump(), run_info)

    model = YOLO(config.model)
    logger.attach(model)
    model.train(
        data=str(data_path),
        project=str(run_dir.parent.resolve()),
        name=run_dir.name,
        exist_ok=True,
        **config.train,
    )

    logger.log_confusion_matrix(run_dir)
    logger.log_predictions(model, validation_images(data_path, config.logging.prediction_samples),
                           conf=config.logging.prediction_conf)
    logger.log_hparams({'model': config.model, 'dry_run': dry_run, **config.train})
    logger.close()

    return run_dir


def main() -> None:
    parser = argparse.ArgumentParser(description='Train Ultralytics YOLO with local TensorBoard logging')
    parser.add_argument('--config', type=Path, required=True, help='experiment config, e.g. configs/yolo.yaml')
    parser.add_argument('--data', type=Path, required=True, help='dataset yaml, e.g. data/processed/dataset.yaml')
    parser.add_argument('--dry-run', action='store_true',
                        help='quick pipeline check: settings from the dry_run section of the config')
    parser.add_argument('--runs-dir', type=Path, default=DEFAULT_RUNS_DIR, help='where run folders are created')
    args = parser.parse_args()

    for path in (args.config, args.data):
        if not path.exists():
            parser.error(f'file not found: {path}')

    run_dir = run(args.config, args.data, args.dry_run, runs_dir=args.runs_dir)

    print(f'\nRun folder: {run_dir}')
    print(f'Checkpoints: {run_dir / "weights"}')
    print(f'TensorBoard: tensorboard --logdir {args.runs_dir}')


if __name__ == '__main__':
    main()
