from pathlib import Path

import pytest
from PIL import Image

from src.validate_labels import check_image

EXIF_ORIENTATION = 0x0112


def save_image(tmp_path: Path, name: str, fmt: str, **save_kwargs) -> Path:
    path = tmp_path / name
    Image.new('RGB', (64, 48), color=(120, 30, 200)).save(path, format=fmt, **save_kwargs)
    return path


def summary(path: Path) -> list[tuple]:
    return [(i.file, i.line, i.code, i.severity) for i in check_image(path)]


@pytest.mark.parametrize('name, fmt', [
    pytest.param('frame.jpg', 'JPEG', id='jpg'),
    pytest.param('frame.jpeg', 'JPEG', id='jpeg'),
    pytest.param('frame.png', 'PNG', id='png'),
    pytest.param('FRAME.JPG', 'JPEG', id='uppercase_extension'),
    pytest.param('Снимок экрана 01.png', 'PNG', id='cyrillic_and_spaces'),
])
def test_valid_image_has_no_issues(tmp_path, name, fmt):
    path = save_image(tmp_path, name, fmt)

    assert summary(path) == []


def test_zero_byte_file_is_corrupt(tmp_path):
    path = tmp_path / 'frame.jpg'
    path.write_bytes(b'')

    assert summary(path) == [('frame.jpg', None, 'image_corrupt', 'error')]


def test_random_bytes_are_corrupt(tmp_path):
    path = tmp_path / 'frame.jpg'
    path.write_bytes(b'definitely not an image' * 10)

    assert summary(path) == [('frame.jpg', None, 'image_corrupt', 'error')]


@pytest.mark.parametrize('name, fmt', [
    pytest.param('frame.jpg', 'JPEG', id='jpg'),
    pytest.param('frame.png', 'PNG', id='png'),
])
def test_truncated_image_is_corrupt(tmp_path, name, fmt):
    path = save_image(tmp_path, name, fmt)
    data = path.read_bytes()
    path.write_bytes(data[: len(data) // 2])

    assert summary(path) == [(name, None, 'image_corrupt', 'error')]


def test_png_saved_as_jpg_is_extension_mismatch(tmp_path):
    path = save_image(tmp_path, 'frame.jpg', 'PNG')

    assert summary(path) == [('frame.jpg', None, 'extension_mismatch', 'warning')]


def test_exif_rotation_is_warning(tmp_path):
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = 6
    path = save_image(tmp_path, 'frame.jpg', 'JPEG', exif=exif)

    assert summary(path) == [('frame.jpg', None, 'exif_rotated', 'warning')]


def test_exif_normal_orientation_is_ok(tmp_path):
    exif = Image.Exif()
    exif[EXIF_ORIENTATION] = 1
    path = save_image(tmp_path, 'frame.jpg', 'JPEG', exif=exif)

    assert summary(path) == []