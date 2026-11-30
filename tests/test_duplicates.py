import hashlib
from pathlib import Path

from src.prepare_dataset import find_duplicates
from src.utils import file_sha256


def write(tmp_path: Path, name: str, data: bytes) -> Path:
    path = tmp_path / name
    path.write_bytes(data)
    return path


def test_sha256_matches_hashlib(tmp_path):
    path = write(tmp_path, 'a.bin', b'hello')

    assert file_sha256(path) == hashlib.sha256(b'hello').hexdigest()


def test_sha256_depends_on_content_not_name(tmp_path):
    first = write(tmp_path, 'a.jpg', b'same bytes')
    second = write(tmp_path, 'Снимок экрана 01.png', b'same bytes')
    other = write(tmp_path, 'c.jpg', b'same bytez')

    assert file_sha256(first) == file_sha256(second)
    assert file_sha256(first) != file_sha256(other)


def test_no_duplicates(tmp_path):
    paths = [write(tmp_path, f'{i}.jpg', bytes([i])) for i in range(3)]

    assert find_duplicates(paths) == []


def test_one_group_of_duplicates(tmp_path):
    a = write(tmp_path, 'a.jpg', b'x')
    b = write(tmp_path, 'b.jpg', b'y')
    copy_of_a = write(tmp_path, 'copy_of_a.jpg', b'x')

    assert find_duplicates([copy_of_a, b, a]) == [[a, copy_of_a]]


def test_several_groups_are_sorted(tmp_path):
    a1 = write(tmp_path, 'a1.jpg', b'a')
    a2 = write(tmp_path, 'a2.jpg', b'a')
    b1 = write(tmp_path, 'b1.jpg', b'b')
    b2 = write(tmp_path, 'b2.jpg', b'b')
    b3 = write(tmp_path, 'b3.jpg', b'b')

    assert find_duplicates([b3, a2, b1, a1, b2]) == [[a1, a2], [b1, b2, b3]]


def test_empty_input():
    assert find_duplicates([]) == []