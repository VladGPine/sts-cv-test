from pathlib import Path
from typing import Any

import numpy as np
import yaml
from PIL import Image
from torch.utils.tensorboard import SummaryWriter


CONFUSION_MATRIX_FILES = ('confusion_matrix_normalized.png', 'confusion_matrix.png')


def scalar_tag(key: str) -> str | None:
    if key.endswith('_loss') and key.startswith(('train/', 'val/')):
        split, name = key.split('/', 1)
        return f'loss/{name.removesuffix("_loss")}_{split}'
    if key.startswith('metrics/'):
        return key.removesuffix('(B)')
    if key.startswith('lr/'):
        return key

    return None


class TensorBoardLogger:
    def __init__(self, log_dir: Path):
        self.writer = SummaryWriter(log_dir=str(log_dir))
        self.final_metrics: dict[str, float] = {}

    def attach(self, model) -> None:
        model.add_callback('on_fit_epoch_end', self.on_fit_epoch_end)

    def on_fit_epoch_end(self, trainer) -> None:
        step = trainer.epoch + 1
        if step > trainer.epochs:
            self.final_metrics = {
                tag.replace('metrics/', ''): float(value)
                for key, value in trainer.metrics.items()
                if (tag := scalar_tag(key)) and tag.startswith('metrics/')
            }
            for name, value in self.final_metrics.items():
                self.writer.add_scalar(f'best/{name}', value, trainer.epochs)
            self.writer.flush()
            return

        values = {
            **trainer.label_loss_items(trainer.tloss, prefix='train'),
            **trainer.metrics,
            **trainer.lr,
        }
        for key, value in values.items():
            tag = scalar_tag(key)
            if tag:
                self.writer.add_scalar(tag, float(value), step)
        self.writer.flush()

    def log_run_info(self, config: dict[str, Any], run_info: dict[str, Any]) -> None:
        for name, content in (('config', config), ('run_info', run_info)):
            text = yaml.safe_dump(content, allow_unicode=True, sort_keys=False)
            self.writer.add_text(name, '\n'.join(f'    {line}' for line in text.splitlines()), 0)

    def log_confusion_matrix(self, save_dir: Path) -> None:
        for file_name in CONFUSION_MATRIX_FILES:
            path = save_dir / file_name
            if path.exists():
                with Image.open(path) as image:
                    array = np.asarray(image.convert('RGB'))
                self.writer.add_image(f'confusion_matrix/{path.stem}', array, 0, dataformats='HWC')

    def log_predictions(self, model, image_paths: list[Path], conf: float) -> None:
        for path in image_paths:
            result = model.predict(str(path), conf=conf, verbose=False)[0]
            rgb = result.plot()[:, :, ::-1]
            self.writer.add_image(f'predictions/{path.stem}', np.ascontiguousarray(rgb), 0, dataformats='HWC')

    def log_hparams(self, params: dict[str, Any]) -> None:
        hparams = {key: value if isinstance(value, (int, float, str, bool)) else str(value)
                   for key, value in params.items()}
        metrics = {f'hparam/{name}': value for name, value in self.final_metrics.items()}

        self.writer.add_hparams(hparams, metrics, run_name='.')

    def close(self) -> None:
        self.writer.flush()
        self.writer.close()