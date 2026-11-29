from pathlib import Path

import pytest

from src.validate_labels import check_label_file


def write_label(tmp_path: Path, content: str | bytes, name: str = 'frame.txt') -> Path:
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding='utf-8', newline='')
    return path


def summary(path: Path, n_classes: int = 3) -> list[tuple]:
    return [(i.line, i.code, i.severity) for i in check_label_file(path, n_classes=n_classes)]


def test_valid_file_has_no_issues(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n')

    assert summary(path) == []


def test_file_without_trailing_newline(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2')

    assert summary(path) == []


def test_windows_line_endings(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\r\n1 0.3 0.3 0.1 0.1\r\n')

    assert summary(path) == []


def test_utf8_bom_is_ignored(tmp_path):
    path = write_label(tmp_path, '﻿0 0.5 0.5 0.2 0.2\n')

    assert summary(path) == []


@pytest.mark.parametrize('content', [
    pytest.param('', id='zero_bytes'),
    pytest.param('\n\n', id='only_newlines'),
    pytest.param('   \n \t \n', id='only_whitespace'),
])
def test_empty_file_is_single_warning(tmp_path, content):
    path = write_label(tmp_path, content)

    assert summary(path) == [(None, 'label_empty', 'warning')]


def test_not_utf8_file(tmp_path):
    path = write_label(tmp_path, b'\xff\xfe\x00\x81 binary garbage')

    assert summary(path) == [(None, 'bad_encoding', 'error')]


def test_line_numbers_start_from_one(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n7 0.5 0.5 0.2 0.2\n0 0.5 0.5 0.2\n')

    assert summary(path) == [(2, 'unknown_class', 'error'), (3, 'bad_format', 'error')]


def test_blank_line_in_the_middle(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n\n1 0.3 0.3 0.1 0.1\n')

    assert summary(path) == [(2, 'blank_line', 'warning')]


def test_duplicate_box_reported_on_repeat(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n1 0.3 0.3 0.1 0.1\n0 0.5 0.5 0.2 0.2\n')

    assert summary(path) == [(3, 'duplicate_box', 'warning')]


def test_duplicate_ignores_extra_spaces(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n  0  0.5 0.5 0.2 0.2 \n')

    assert summary(path) == [(2, 'duplicate_box', 'warning')]


def test_blank_lines_are_not_duplicates(tmp_path):
    path = write_label(tmp_path, '0 0.5 0.5 0.2 0.2\n\n\n1 0.3 0.3 0.1 0.1\n')

    assert summary(path) == [(2, 'blank_line', 'warning'), (3, 'blank_line', 'warning')]


def test_issue_uses_file_name(tmp_path):
    path = write_label(tmp_path, '9 0.5 0.5 0.2 0.2\n', name='Снимок экрана 01.txt')

    issues = check_label_file(path, n_classes=3)

    assert [i.file for i in issues] == ['Снимок экрана 01.txt']