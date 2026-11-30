from pathlib import Path

import pytest
from PIL import Image

from src.validate_labels import load_classes, validate_dataset

VALID_BOX = '0 0.5 0.5 0.2 0.2\n'


@pytest.fixture
def dataset(tmp_path: Path) -> Path:
    (tmp_path / 'images').mkdir()
    (tmp_path / 'labels').mkdir()
    (tmp_path / 'classes.txt').write_text('car\nbus\nperson\n', encoding='utf-8')
    return tmp_path


def add_image(dataset: Path, name: str, fmt: str = 'JPEG') -> Path:
    path = dataset / 'images' / name
    Image.new('RGB', (64, 48)).save(path, format=fmt)
    return path


def add_label(dataset: Path, name: str, content: str = VALID_BOX) -> Path:
    path = dataset / 'labels' / name
    path.write_text(content, encoding='utf-8')
    return path


def summary(dataset: Path) -> list[tuple]:
    return sorted((i.file, i.line, i.code, i.severity) for i in validate_dataset(dataset))


@pytest.mark.parametrize('content', [
    pytest.param('car\nbus\nperson\n', id='trailing_newline'),
    pytest.param('car\nbus\nperson', id='no_trailing_newline'),
    pytest.param('car\r\nbus\r\nperson\r\n', id='windows_line_endings'),
    pytest.param(' car \nbus\t\nperson\n\n\n', id='spaces_and_trailing_blank_lines'),
    pytest.param('﻿car\nbus\nperson\n', id='utf8_bom'),
])
def test_load_classes(tmp_path, content):
    path = tmp_path / 'classes.txt'
    path.write_text(content, encoding='utf-8', newline='')

    assert load_classes(path) == ['car', 'bus', 'person']


@pytest.mark.parametrize('content', [
    pytest.param('', id='empty_file'),
    pytest.param('\n\n', id='only_blank_lines'),
    pytest.param('car\n\nbus\n', id='blank_line_in_the_middle_shifts_ids'),
    pytest.param('car\nbus\ncar\n', id='duplicate_names'),
])
def test_load_classes_rejects_bad_file(tmp_path, content):
    path = tmp_path / 'classes.txt'
    path.write_text(content, encoding='utf-8')

    with pytest.raises(ValueError):
        load_classes(path)


def test_valid_dataset_has_no_issues(dataset):
    add_image(dataset, 'a.jpg')
    add_label(dataset, 'a.txt')
    add_image(dataset, 'Снимок экрана 01.png', fmt='PNG')
    add_label(dataset, 'Снимок экрана 01.txt')

    assert summary(dataset) == []


def test_image_without_label_is_label_missing(dataset):
    add_image(dataset, 'a.jpg')

    assert summary(dataset) == [('a.jpg', None, 'label_missing', 'error')]


def test_label_without_image_is_orphan(dataset):
    add_label(dataset, 'ghost.txt')

    assert summary(dataset) == [('ghost.txt', None, 'orphan_label', 'warning')]


def test_dot_in_file_name_is_matched_by_stem(dataset):
    add_image(dataset, '1649839828.0003297.jpg')
    add_label(dataset, '1649839828.0003297.txt')

    assert summary(dataset) == []


def test_empty_label_is_reported(dataset):
    add_image(dataset, 'a.jpg')
    add_label(dataset, 'a.txt', content='')

    assert summary(dataset) == [('a.txt', None, 'label_empty', 'warning')]


def test_class_count_comes_from_classes_txt(dataset):
    add_image(dataset, 'a.jpg')
    add_label(dataset, 'a.txt', content='2 0.5 0.5 0.2 0.2\n3 0.5 0.5 0.2 0.2\n')

    assert summary(dataset) == [('a.txt', 2, 'unknown_class', 'error')]


def test_image_and_label_issues_are_both_collected(dataset):
    (dataset / 'images' / 'broken.jpg').write_bytes(b'not an image')
    add_label(dataset, 'broken.txt', content='0 1.5 0.5 0.2 0.2\n')

    assert summary(dataset) == [
        ('broken.jpg', None, 'image_corrupt', 'error'),
        ('broken.txt', 1, 'coord_out_of_range', 'error'),
    ]


def test_two_images_with_same_stem(dataset):
    add_image(dataset, 'a.jpg')
    add_image(dataset, 'a.png', fmt='PNG')
    add_label(dataset, 'a.txt')

    codes = [code for _, _, code, _ in summary(dataset)]
    assert codes == ['duplicate_stem']


def test_non_image_file_in_images_dir(dataset):
    (dataset / 'images' / 'notes.txt').write_text('hello', encoding='utf-8')

    assert summary(dataset) == [('notes.txt', None, 'unexpected_file', 'warning')]


def test_hidden_files_are_ignored(dataset):
    (dataset / 'images' / '.DS_Store').write_bytes(b'\x00\x01')

    assert summary(dataset) == []


def test_issues_are_returned_in_stable_order(dataset):
    for name in ['c.jpg', 'a.jpg', 'b.jpg']:
        add_image(dataset, name)

    files = [i.file for i in validate_dataset(dataset)]
    assert files == ['a.jpg', 'b.jpg', 'c.jpg']


def test_labels_can_come_from_another_folder(dataset, tmp_path):
    add_image(dataset, 'a.jpg')
    add_label(dataset, 'a.txt', content='7 0.5 0.5 0.2 0.2\n')

    fixed_labels = tmp_path / 'fixed'
    fixed_labels.mkdir()
    (fixed_labels / 'a.txt').write_text('0 0.5 0.5 0.2 0.2\n', encoding='utf-8')

    assert validate_dataset(dataset, labels_dir=fixed_labels) == []
    assert [i.code for i in validate_dataset(dataset)] == ['unknown_class']