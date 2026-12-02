from pathlib import Path
from types import SimpleNamespace

import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from src.tensorboard_logger import TensorBoardLogger, scalar_tag

METRICS = {
    'metrics/precision(B)': 0.5,
    'metrics/recall(B)': 0.4,
    'metrics/mAP50(B)': 0.3,
    'metrics/mAP50-95(B)': 0.2,
    'val/box_loss': 1.5,
    'val/cls_loss': 2.5,
}


@pytest.mark.parametrize(
    'key, tag',
    [
        pytest.param('train/box_loss', 'loss/box_train', id='train_loss'),
        pytest.param('val/cls_loss', 'loss/cls_val', id='val_loss'),
        pytest.param('metrics/mAP50-95(B)', 'metrics/mAP50-95', id='metric'),
        pytest.param('lr/pg0', 'lr/pg0', id='learning_rate'),
        pytest.param('fitness', None, id='skipped'),
    ]
)
def test_scalar_tag(key, tag):
    assert scalar_tag(key) == tag


def fake_trainer(epoch: int, epochs: int = 2, metrics: dict | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        epoch=epoch,
        epochs=epochs,
        tloss=None,
        label_loss_items=lambda loss, prefix: {f'{prefix}/box_loss': 1.0 + epoch, f'{prefix}/cls_loss': 2.0},
        metrics=metrics if metrics is not None else METRICS,
        lr={'lr/pg0': 0.01},
    )


def read_scalars(log_dir: Path) -> dict[str, list[tuple[int, float]]]:
    events = EventAccumulator(str(log_dir), size_guidance={'scalars': 0})
    events.Reload()

    return {tag: [(e.step, round(e.value, 4)) for e in events.Scalars(tag)] for tag in events.Tags()['scalars']}


def test_epoch_scalars_are_written(tmp_path):
    logger = TensorBoardLogger(tmp_path)

    logger.on_fit_epoch_end(fake_trainer(epoch=0))
    logger.on_fit_epoch_end(fake_trainer(epoch=1))
    logger.close()

    scalars = read_scalars(tmp_path)

    assert scalars['loss/box_train'] == [(1, 1.0), (2, 2.0)]
    assert scalars['loss/cls_val'] == [(1, 2.5), (2, 2.5)]
    assert scalars['metrics/mAP50-95'] == [(1, 0.2), (2, 0.2)]
    assert scalars['lr/pg0'] == [(1, 0.01), (2, 0.01)]


def test_final_validation_is_logged_as_best(tmp_path):
    logger = TensorBoardLogger(tmp_path)
    best = {'metrics/precision(B)': 0.9, 'metrics/recall(B)': 0.8, 'metrics/mAP50(B)': 0.7, 'metrics/mAP50-95(B)': 0.6}

    logger.on_fit_epoch_end(fake_trainer(epoch=0))
    logger.on_fit_epoch_end(fake_trainer(epoch=1))
    logger.on_fit_epoch_end(fake_trainer(epoch=2, metrics=best))
    logger.close()

    scalars = read_scalars(tmp_path)

    assert scalars['metrics/mAP50'] == [(1, 0.3), (2, 0.3)]
    assert scalars['best/mAP50'] == [(2, 0.7)]
    assert logger.final_metrics == {'precision': 0.9, 'recall': 0.8, 'mAP50': 0.7, 'mAP50-95': 0.6}


def test_hparams_and_text(tmp_path):
    logger = TensorBoardLogger(tmp_path)
    logger.final_metrics = {'mAP50': 0.7}

    logger.log_run_info({'name': 'baseline'}, {'code': {'git_commit': 'a1b2c3d'}})
    logger.log_hparams({'model': 'yolo26n.pt', 'epochs': 20, 'device': None})
    logger.close()

    events = EventAccumulator(str(tmp_path))
    events.Reload()

    assert {'config/text_summary', 'run_info/text_summary'} <= set(events.Tags()['tensors'])
    assert read_scalars(tmp_path)['hparam/mAP50'] == [(0, 0.7)]