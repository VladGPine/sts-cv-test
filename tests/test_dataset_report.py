import hashlib
from collections import Counter
from pathlib import Path

from PIL import Image

from src.dataset_report import collect_stats, read_review, write_manifest

CLASSES = ['car', 'bus', 'person']


def test_manifest_lines_are_sorted_sha256sum_format(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (Path('processed/labels/val')).mkdir(parents=True)
    (Path('processed/images/train')).mkdir(parents=True)
    Path('processed/labels/val/Снимок 01.txt').write_bytes(b'0 0.5 0.5 0.2 0.2\n')
    Path('processed/images/train/a.jpg').write_bytes(b'image bytes')
    Path('processed/dataset.yaml').write_bytes(b'names: {}\n')
    Path('processed/.DS_Store').write_bytes(b'\x00')   # скрытые файлы не попадают в manifest

    count = write_manifest(Path('processed'), Path('reports/manifest.sha256'))

    lines = Path('reports/manifest.sha256').read_text(encoding='utf-8').splitlines()
    yaml_hash = hashlib.sha256(b'names: {}\n').hexdigest()
    image_hash = hashlib.sha256(b'image bytes').hexdigest()
    label_hash = hashlib.sha256(b'0 0.5 0.5 0.2 0.2\n').hexdigest()

    assert count == 3
    assert lines == [
        f'{yaml_hash}  processed/dataset.yaml',
        f'{image_hash}  processed/images/train/a.jpg',
        f'{label_hash}  processed/labels/val/Снимок 01.txt',
    ]


def test_read_review_counts_statuses(tmp_path):
    path = tmp_path / 'review.csv'
    path.write_text('image,status,comment\na.jpg,ok,\nb.jpg,fixed,"box 1: bus -> car"\nc.jpg,ok,\n', encoding='utf-8')

    assert read_review(path) == Counter({'ok': 2, 'fixed': 1})


def test_read_review_without_file(tmp_path):
    assert read_review(tmp_path / 'missing.csv') == Counter()


def test_collect_stats(tmp_path):
    for split in ('train', 'val', 'test'):
        (tmp_path / 'images' / split).mkdir(parents=True)
        (tmp_path / 'labels' / split).mkdir(parents=True)
    Image.new('RGB', (200, 100)).save(tmp_path / 'images' / 'train' / 'a.jpg')
    (tmp_path / 'labels' / 'train' / 'a.txt').write_text('0 0.5 0.5 0.5 0.5\n2 0.5 0.5 0.1 0.1\n', encoding='utf-8')
    Image.new('RGB', (200, 100)).save(tmp_path / 'images' / 'test' / 'b.png')
    (tmp_path / 'labels' / 'test' / 'b.txt').write_text('1 0.5 0.5 0.2 0.2\n', encoding='utf-8')

    stats = collect_stats(tmp_path, CLASSES)

    assert stats['images'] == Counter({'train': 1, 'test': 1})
    assert stats['boxes'] == Counter({'train': 2, 'test': 1})
    assert stats['classes']['train'] == Counter({'car': 1, 'person': 1})
    assert stats['classes']['test'] == Counter({'bus': 1})
    assert stats['resolutions'] == Counter({'200×100': 2})
    assert stats['boxes_per_image'] == [2, 1]
    assert stats['box_min_side_px'] == [50.0, 10.0, 20.0]
