from pathlib import Path

import pytest
import yaml
from PIL import Image

from src.prepare_dataset import DatasetValidationError, prepare_dataset
from src.utils import file_sha256

CLASSES = ['car', 'bus', 'person']
VALID_BOX = '0 0.5 0.5 0.2 0.2\n'


def make_image(path: Path, color: tuple[int, int, int]) -> None:
    Image.new('RGB', (64, 48), color=color).save(path)


@pytest.fixture
def source(tmp_path: Path) -> tuple[Path, Path]:
    input_dir = tmp_path / 'input'
    annotations_dir = tmp_path / 'annotations'
    (input_dir / 'images').mkdir(parents=True)
    (input_dir / 'labels').mkdir()
    annotations_dir.mkdir()
    (input_dir / 'classes.txt').write_text('\n'.join(CLASSES) + '\n', encoding='utf-8')

    stems = [f'img_{i:02d}' for i in range(16)] + [f'{i}_video' for i in range(1, 5)]
    for i, stem in enumerate(stems):
        make_image(input_dir / 'images' / f'{stem}.jpg', color=(i * 10, 0, 0))
        (input_dir / 'labels' / f'{stem}.txt').write_text('7 0.5 0.5 0.2 0.2\n', encoding='utf-8')
        (annotations_dir / f'{stem}.txt').write_text(VALID_BOX, encoding='utf-8')
    return input_dir, annotations_dir


def all_files(folder: Path) -> dict[str, str]:
    return {path.relative_to(folder).as_posix(): file_sha256(path) for path in folder.rglob('*') if path.is_file()}


def test_dataset_structure(source, tmp_path):
    input_dir, annotations_dir = source
    output_dir = tmp_path / 'processed'

    result = prepare_dataset(input_dir, annotations_dir, output_dir, seed=42)

    for split in ('train', 'val', 'test'):
        images = sorted(p.stem for p in (output_dir / 'images' / split).iterdir())
        labels = sorted(p.stem for p in (output_dir / 'labels' / split).iterdir())
        assert images == labels
        assert images == sorted(s for s, sp in result.assignment.items() if sp == split)

    assert len(result.assignment) == 20


def test_corrected_labels_are_used(source, tmp_path):
    input_dir, annotations_dir = source
    output_dir = tmp_path / 'processed'

    prepare_dataset(input_dir, annotations_dir, output_dir, seed=42)

    texts = {p.read_text(encoding='utf-8') for p in (output_dir / 'labels').rglob('*.txt')}
    assert texts == {VALID_BOX}


def test_dataset_yaml(source, tmp_path):
    input_dir, annotations_dir = source
    output_dir = tmp_path / 'processed'

    prepare_dataset(input_dir, annotations_dir, output_dir, seed=42)

    content = yaml.safe_load((output_dir / 'dataset.yaml').read_text(encoding='utf-8'))
    assert content == {
        'train': 'images/train',
        'val': 'images/val',
        'test': 'images/test',
        'names': {0: 'car', 1: 'bus', 2: 'person'},
    }


def test_same_seed_gives_byte_identical_output(source, tmp_path):
    input_dir, annotations_dir = source

    prepare_dataset(input_dir, annotations_dir, tmp_path / 'first', seed=42)
    prepare_dataset(input_dir, annotations_dir, tmp_path / 'second', seed=42)

    assert all_files(tmp_path / 'first') == all_files(tmp_path / 'second')


def test_rerun_removes_files_of_previous_split(source, tmp_path):
    input_dir, annotations_dir = source
    output_dir = tmp_path / 'processed'

    prepare_dataset(input_dir, annotations_dir, output_dir, seed=1)
    prepare_dataset(input_dir, annotations_dir, output_dir, seed=2)

    assert len(list((output_dir / 'images').rglob('*.jpg'))) == 20


def test_series_stays_in_one_split(source, tmp_path):
    input_dir, annotations_dir = source

    result = prepare_dataset(input_dir, annotations_dir, tmp_path / 'processed', seed=42)

    assert len({result.assignment[f'{i}_video'] for i in range(1, 5)}) == 1


def test_duplicate_image_is_dropped(source, tmp_path):
    input_dir, annotations_dir = source
    original = input_dir / 'images' / 'img_00.jpg'
    (input_dir / 'images' / 'img_99.jpg').write_bytes(original.read_bytes())
    (annotations_dir / 'img_99.txt').write_text(VALID_BOX, encoding='utf-8')

    result = prepare_dataset(input_dir, annotations_dir, tmp_path / 'processed', seed=42)

    assert result.duplicates == [['img_00.jpg', 'img_99.jpg']]
    assert 'img_99' not in result.assignment
    assert not list((tmp_path / 'processed').rglob('img_99.*'))


def test_validation_errors_stop_the_build(source, tmp_path):
    input_dir, _ = source
    output_dir = tmp_path / 'processed'

    with pytest.raises(DatasetValidationError) as exc_info:
        prepare_dataset(input_dir, input_dir / 'labels', output_dir, seed=42)

    assert {issue.code for issue in exc_info.value.issues} == {'unknown_class'}
    assert not output_dir.exists()