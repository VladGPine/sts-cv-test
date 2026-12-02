from datetime import datetime
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.run_experiment import load_config, make_run_dir


CONFIG = """
name: baseline
model: yolo26n.pt
train:
  epochs: 20
  imgsz: 640
  batch: 8
dry_run:
  epochs: 1
  imgsz: 320
  fraction: 0.5
logging:
  prediction_samples: 2
"""


def write_config(tmp_path: Path, text: str = CONFIG) -> Path:
    path = tmp_path / 'yolo.yaml'
    path.write_text(text, encoding='utf-8')
    return path


def test_config_is_loaded(tmp_path):
    config = load_config(write_config(tmp_path))

    assert config.name == 'baseline'
    assert config.model == 'yolo26n.pt'
    assert config.train == {'epochs': 20, 'imgsz': 640, 'batch': 8}
    assert config.logging.prediction_samples == 2
    assert config.logging.prediction_conf == 0.25


def test_dry_run_overrides_train(tmp_path):
    config = load_config(write_config(tmp_path), dry_run=True)

    assert config.train == {'epochs': 1, 'imgsz': 320, 'batch': 8, 'fraction': 0.5}


def test_dry_run_does_not_change_config_without_flag(tmp_path):
    assert load_config(write_config(tmp_path)).train['epochs'] == 20


def test_unknown_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write_config(tmp_path, CONFIG + 'epohcs: 5\n'))


def test_missing_required_key_is_rejected(tmp_path):
    with pytest.raises(ValidationError):
        load_config(write_config(tmp_path, CONFIG.replace('model: yolo26n.pt\n', '')))


def test_config_without_optional_sections(tmp_path):
    config = load_config(write_config(tmp_path, 'name: x\nmodel: m.pt\ntrain:\n  epochs: 1\n'), dry_run=True)

    assert config.train == {'epochs': 1}
    assert config.logging.prediction_samples == 4


def test_run_dir_name(tmp_path):
    run_dir = make_run_dir(tmp_path / 'runs', 'baseline', 'a1b2c3d', datetime(2026, 12, 1, 22, 48, 5))

    assert run_dir == tmp_path / 'runs' / '20261201-224805_baseline_a1b2c3d'
    assert run_dir.is_dir()


def test_run_dir_is_never_reused(tmp_path):
    now = datetime(2026, 12, 1, 22, 48, 5)
    make_run_dir(tmp_path, 'baseline', 'a1b2c3d', now)

    with pytest.raises(FileExistsError):
        make_run_dir(tmp_path, 'baseline', 'a1b2c3d', now)