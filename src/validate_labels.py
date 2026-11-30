import argparse
import sys
from collections import Counter
from pathlib import Path
from PIL import Image
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator, ValidationError, ValidationInfo
from pydantic_core import PydanticCustomError


Coord = Field(ge=0.0, le=1.0, allow_inf_nan=False)
BOUNDS_GAP = 1e-6
FIELDS = ['class_id', 'x', 'y', 'w', 'h']
PARSING_ERRORS = {'int_parsing', 'int_from_float', 'float_parsing'}
CUSTOM_ERRORS = {'unknown_class', 'size_error', 'outside_of_image'}
IMAGE_FORMATS = {'.jpg': 'JPEG', '.jpeg': 'JPEG', '.png': 'PNG', '.bmp': 'BMP'}
EXIF_ORIENTATION = 0x0112


class YoloBox(BaseModel):
    model_config = ConfigDict(frozen=True)

    class_id: int = Field(ge=0)
    x: float = Coord
    y: float = Coord
    w: float = Coord
    h: float = Coord

    @field_validator('class_id')
    @classmethod
    def check_class_known(cls, value: int, info: ValidationInfo) -> int:
        if not info.context or 'n_classes' not in info.context:
            raise ValueError('n_classes key not found')

        n_classes = info.context['n_classes']

        if value >= n_classes:
            raise PydanticCustomError(
                'unknown_class',
                'class_id {class_id} is not in classes.txt',
                {'class_id': value},
            )

        return value

    @model_validator(mode='after')
    def check_box_geometry(self) -> 'YoloBox':
        left = self.x - self.w / 2
        right = self.x + self.w / 2
        top = self.y - self.h / 2
        bottom = self.y + self.h / 2

        if self.w == 0 or self.h == 0:
            raise PydanticCustomError(
                'size_error',
                '0-size box'
            )

        if left < -BOUNDS_GAP or top < -BOUNDS_GAP or right > 1 + BOUNDS_GAP or bottom > 1 + BOUNDS_GAP:
            raise PydanticCustomError(
                'outside_of_image',
                'a border is outside of image'
            )

        return self


class Issue(BaseModel):
    model_config = ConfigDict(frozen=True)

    file: str
    line: int | None = None
    code: str
    severity: Literal['error', 'warning']
    message: str


def _error_code(err: dict) -> str:
    if err['type'] in CUSTOM_ERRORS:
        return err['type']
    if err['type'] in PARSING_ERRORS:
        return 'bad_format'
    if err['loc'] == ('class_id',):
        return 'unknown_class'

    return 'coord_out_of_range'


def check_line(file: str, line: str, line_number: int, n_classes: int) -> list[Issue]:
    tokens = line.split()

    if not tokens:
        return [Issue(
            file=file,
            line=line_number,
            code='blank_line',
            severity='warning',
            message='blank line'
        )]

    if len(tokens) != len(FIELDS):
        return [Issue(
            file=file,
            line=line_number,
            code='bad_format',
            severity='error',
            message=f'bad format, line contains {len(tokens)} tokens'
        )]

    try:
        YoloBox.model_validate(
            dict(zip(FIELDS, tokens)),
            context={'n_classes': n_classes},
        )
    except ValidationError as exc:
        return [
            Issue(
                file=file,
                line=line_number,
                code=_error_code(err),
                severity='error',
                message=err['msg']
            ) for err in exc.errors()
        ]

    return []


def check_label_file(path: Path, n_classes: int) -> list[Issue]:
    file = path.name

    try:
        text = path.read_text(encoding='utf-8-sig')
    except UnicodeDecodeError:
        return [Issue(
            file=file,
            code='bad_encoding',
            severity='error',
            message='file has not an utf encoding'
        )]

    if not text.strip():
        return [Issue(
            file=file,
            code='label_empty',
            severity='warning',
            message='file has no data'
        )]

    lines = text.splitlines()
    issues = []
    lines_without_duplicates = set()

    for line_number, line in enumerate(lines, start=1):
        issues.extend(check_line(
            file=file,
            line=line,
            line_number=line_number,
            n_classes=n_classes
        ))

        tokens = tuple(line.split())

        if not tokens:
            continue

        if tokens in lines_without_duplicates:
            issues.append(
                Issue(
                    file=file,
                    line=line_number,
                    code='duplicate_box',
                    severity='warning',
                    message='the box is duplicated'
                )
            )
        else:
            lines_without_duplicates.add(tokens)

    return issues


def check_image(path: Path) -> list[Issue]:
    file = path.name

    if path.stat().st_size == 0:
        return [Issue(
            file=file,
            code='image_corrupt',
            severity='error',
            message='file is empty'
        )]

    try:
        with Image.open(path) as img:
            img.verify()
        with Image.open(path) as img:
            img.load()
            image_format = img.format
            orientation = img.getexif().get(EXIF_ORIENTATION, 1)
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        return [Issue(
            file=file,
            code='image_corrupt',
            severity='error',
            message=str(exc)
        )]

    issues = []
    expected_extension = IMAGE_FORMATS.get(path.suffix.lower())

    if image_format != expected_extension:
        issues.append(Issue(
            file=file,
            code='extension_mismatch',
            severity='warning',
            message=f'expected extension: {path.suffix}, actual extension: {image_format}'
        ))

    if orientation != 1:
        issues.append(Issue(
            file=file,
            code='exif_rotated',
            severity='warning',
            message=f'EXIF orientation is {orientation}'
        ))

    return issues


def load_classes(path: Path) -> list[str]:
    file = path.name
    text = path.read_text(encoding='utf-8-sig')
    lines = [line.strip() for line in text.splitlines()]

    while len(lines) != 0 and not lines[-1]:
        lines.pop()

    if not lines:
        raise ValueError(f'{file}: no classes found')

    if '' in lines:
        raise ValueError(f'{file}: blank line in the middle')

    if len(lines) != len(set(lines)):
        raise ValueError(f'{file}: duplicate class names')

    return lines


def validate_dataset(dataset_dir: Path, labels_dir: Path | None = None) -> list[Issue]:
    classes = load_classes(dataset_dir / 'classes.txt')
    images_dir = dataset_dir / 'images'
    labels_dir = dataset_dir / 'labels' if not labels_dir else labels_dir

    issues = []
    images = {}

    for path in sorted(images_dir.iterdir()):
        if path.name.startswith('.'):
            continue

        if path.suffix.lower() not in IMAGE_FORMATS:
            issues.append(Issue(
                file=path.name,
                code='unexpected_file',
                severity='warning',
                message=f'unsupported extension {path.suffix!r}',
            ))
            continue

        if path.stem in images:
            issues.append(Issue(
                file=path.name,
                code='duplicate_stem',
                severity='error',
                message=f'same name as {images[path.stem].name}, both would use {path.stem}.txt',
            ))
            continue

        images[path.stem] = path

    labels = {path.stem: path for path in sorted(labels_dir.glob('*.txt'))}

    for stem, image_path in images.items():
        issues.extend(check_image(image_path))

        if stem not in labels:
            issues.append(Issue(
                file=image_path.name,
                code='label_missing',
                severity='error',
                message='no label file, image needs to be reviewed and annotated',
            ))
        else:
            issues.extend(check_label_file(labels[stem], n_classes=len(classes)))

    for stem in sorted(labels.keys() - images.keys()):
        issues.append(Issue(
            file=labels[stem].name,
            code='orphan_label',
            severity='warning',
            message='label file has no matching image',
        ))

    return issues


def main() -> None:
    parser = argparse.ArgumentParser(description='Validate YOLO dataset: images, labels, classes.txt')
    parser.add_argument('dataset_dir', type=Path)
    parser.add_argument('--labels', type=Path, default=None)
    args = parser.parse_args()

    issues = validate_dataset(args.dataset_dir, labels_dir=args.labels)

    if not issues:
        print('No issues found')
        return

    for issue in issues:
        location = f'{issue.file}:{issue.line}' if issue.line else issue.file
        print(f'[{issue.severity}] {issue.code:<20} {location:<50}  {issue.message}')

    print('-----------------')
    print('Summary:')

    for code, count in Counter(issue.code for issue in issues).most_common():
        print(f'  {code:<20} {count}')

    if any(issue.severity == 'error' for issue in issues):
        sys.exit(1)


if __name__ == '__main__':
    main()
