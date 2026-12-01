from pathlib import Path

import pytest
from PIL import Image

from src.utils import draw_boxes, render_samples

CLASSES = ['car', 'bus', 'person']


@pytest.fixture
def image_path(tmp_path: Path) -> Path:
    path = tmp_path / 'frame.png'
    Image.new('RGBA', (320, 240), color=(40, 40, 40, 255)).save(path)
    return path


def write_label(tmp_path: Path, content: str) -> Path:
    path = tmp_path / 'frame.txt'
    path.write_text(content, encoding='utf-8')
    return path


def test_output_has_same_size_and_boxes_are_drawn(tmp_path, image_path):
    label_path = write_label(tmp_path, '0 0.5 0.5 0.5 0.5\n')
    output_path = tmp_path / 'out' / 'frame.jpg'

    draw_boxes(image_path, label_path, CLASSES, output_path)

    with Image.open(output_path) as result, Image.open(image_path) as source:
        assert result.size == source.size
        assert result.convert('RGB').getpixel((160, 60)) != (40, 40, 40)  # верхняя граница бокса


@pytest.mark.parametrize('content', [
    pytest.param('', id='empty_label'),
    pytest.param('11 0.5 0.5 0.2 0.2\n', id='unknown_class'),
    pytest.param('0 0.95 0.5 0.2 0.2\n', id='box_outside_image'),
    pytest.param('0 0.5 0.5\nabc\n\n', id='broken_lines_are_skipped'),
])
def test_bad_labels_do_not_crash(tmp_path, image_path, content):
    output_path = tmp_path / 'frame.jpg'

    draw_boxes(image_path, write_label(tmp_path, content), CLASSES, output_path)

    assert output_path.exists()


def test_image_without_label(tmp_path, image_path):
    output_path = tmp_path / 'frame.jpg'

    draw_boxes(image_path, None, CLASSES, output_path)

    assert output_path.exists()


def test_render_samples_handles_every_image(tmp_path):
    dataset = tmp_path / 'dataset'
    (dataset / 'images').mkdir(parents=True)
    (dataset / 'labels').mkdir()
    for name in ['a.jpg', 'Снимок экрана 01.png', '1649839828.0003297.jpg']:
        Image.new('RGB', (64, 48)).save(dataset / 'images' / name)
    (dataset / 'images' / '.DS_Store').write_bytes(b'\x00')
    (dataset / 'labels' / 'a.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')

    saved = render_samples(dataset / 'images', dataset / 'labels', tmp_path / 'samples', CLASSES)

    assert sorted(path.name for path in saved) == [
        '1649839828.0003297.jpg', 'a.jpg', 'Снимок экрана 01.jpg',
    ]
    assert all(path.exists() for path in saved)
