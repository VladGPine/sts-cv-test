import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

from PIL import Image

from src.utils import file_sha256
from src.validate_labels import Issue

SPLITS = ('train', 'val', 'test')
SMALL_BOX_PX = 32


def write_manifest(output_dir: Path, manifest_path: Path) -> int:
    files = sorted(path for path in output_dir.rglob('*') if path.is_file() and not path.name.startswith('.'))
    lines = [f'{file_sha256(path)}  {path.as_posix()}' for path in files]
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    return len(files)


def read_boxes(label_path: Path) -> list[tuple[int, float, float, float, float]]:
    boxes = []

    for line in label_path.read_text(encoding='utf-8-sig').splitlines():
        tokens = line.split()
        if tokens:
            boxes.append((int(tokens[0]), *(float(token) for token in tokens[1:])))

    return boxes


def collect_stats(output_dir: Path, classes: list[str]) -> dict:
    stats = {
        'images': Counter(),
        'boxes': Counter(),
        'classes': {split: Counter() for split in SPLITS},
        'resolutions': Counter(),
        'boxes_per_image': [],
        'box_min_side_px': [],
    }

    for split in SPLITS:
        for image_path in sorted((output_dir / 'images' / split).iterdir()):
            with Image.open(image_path) as image:
                width, height = image.size
            boxes = read_boxes(output_dir / 'labels' / split / f'{image_path.stem}.txt')

            stats['images'][split] += 1
            stats['boxes'][split] += len(boxes)
            stats['resolutions'][f'{width}×{height}'] += 1
            stats['boxes_per_image'].append(len(boxes))
            for class_id, _, _, w, h in boxes:
                stats['classes'][split][classes[class_id]] += 1
                stats['box_min_side_px'].append(min(w * width, h * height))

    return stats


def read_review(review_path: Path) -> Counter:
    if not review_path.exists():
        return Counter()

    with open(review_path, encoding='utf-8', newline='') as f:
        return Counter(row['status'] for row in csv.DictReader(f))


def _table(header: list[str], rows: list[list]) -> list[str]:
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '---|' * len(header)]
    lines += ['| ' + ' | '.join(str(cell) for cell in row) + ' |' for row in rows]

    return lines


def build_report(*, command: str, classes: list[str], assignment: dict[str, str], groups: dict[str, str],
                 duplicates: list[list[str]], source_issues: list[Issue], warnings: list[Issue],
                 review: Counter, stats: dict, manifest_files: int) -> str:
    total = len(assignment)
    lines = ['# Отчёт по датасету', '', 'Сгенерирован `src.prepare_dataset`, не редактировать вручную.', '',
             '```bash', command, '```', '']

    lines += ['## Итог', '']
    lines += _table(
        ['Выборка', 'Изображений', 'Доля', 'Боксов'],
        [[split, stats['images'][split], f'{stats["images"][split] / total:.0%}', stats['boxes'][split]]
         for split in SPLITS]
        + [['**всего**', total, '100%', sum(stats['boxes'].values())]],
    )
    lines += ['']

    lines += ['## Объекты по классам', '']
    lines += _table(
        ['ID', 'Класс'] + list(SPLITS) + ['всего'],
        [[class_id, name] + [stats['classes'][split][name] for split in SPLITS]
         + [sum(stats['classes'][split][name] for split in SPLITS)]
         for class_id, name in enumerate(classes)],
    )
    missing = [name for name in classes if all(stats['classes'][split][name] == 0 for split in ('val', 'test'))]
    if missing:
        lines += ['', f'Классы без объектов в val и test: {", ".join(missing)}. '
                      'Метрики по ним на этой выборке не посчитать.']
    lines += ['']

    lines += ['## Проверка исходной разметки', '',
              'Результат `src.validate_labels` на исходных данных (`test_data/`), до исправлений.', '']
    source_counts = Counter(issue.code for issue in source_issues)
    lines += _table(['Код', 'Количество'], [[f'`{code}`', count] for code, count in source_counts.most_common()]) \
        if source_counts else ['Проблем не найдено.']
    lines += ['']

    lines += ['## Ручная проверка и исправление', '',
              'Каждое изображение просмотрено с нарисованными боксами (`python -m src.utils`); '
              'разметка исправлена и дополнена в CVAT по правилам из '
              '[`data/annotations/README.md`](../data/annotations/README.md). '
              'Журнал по каждому изображению: [`data/annotations/review.csv`](../data/annotations/review.csv).', '']
    if review:
        lines += _table(['Статус', 'Изображений'], [[f'`{status}`', count] for status, count in review.most_common()])
        lines += ['', '`ok` — разметка верна; `fixed` — исправлены боксы или классы, добавлены пропущенные объекты; '
                      '`annotated` — разметки не было, размечено с нуля.']
    lines += ['', 'После экспорта из CVAT разметка повторно проверена `src.validate_labels`: '
                  f'ошибок нет, предупреждений: {len(warnings)}.', '']
    if warnings:
        lines += _table(['Код', 'Файл', 'Сообщение'],
                        [[f'`{i.code}`', f'{i.file}:{i.line}' if i.line else i.file, i.message] for i in warnings])
        lines += ['']

    lines += ['## Дубликаты и разбиение', '']
    if duplicates:
        lines += ['Побайтовые дубликаты изображений (оставлен первый файл группы):', '']
        lines += [f'- {", ".join(group)}' for group in duplicates]
    else:
        lines += ['Побайтовых дубликатов изображений не найдено (сравнение по SHA-256).']
    group_sizes = Counter(groups.values())
    series = {key: size for key, size in group_sizes.items() if size > 1}
    lines += ['',
              'Изображения сгруппированы по имени файла (кадры одного видео, скриншоты одного дня — '
              'правила в `GROUP_RULES` в `src/prepare_dataset.py`); группа целиком попадает в одну выборку, '
              'чтобы почти одинаковые кадры не оказались одновременно в train и test.',
              f'Групп: {len(group_sizes)}, из них серий из нескольких изображений: {len(series)}.', '']
    lines += _table(
        ['Серия', 'Изображений', 'Выборка'],
        [[key, size, assignment[next(stem for stem, k in groups.items() if k == key)]]
         for key, size in sorted(series.items())],
    )
    lines += ['']

    sides = stats['box_min_side_px']
    per_image = stats['boxes_per_image']
    lines += ['## Изображения и боксы', '']
    lines += _table(['Разрешение', 'Изображений'], [[res, n] for res, n in stats['resolutions'].most_common()])
    lines += ['',
              f'Боксов на изображение: мин. {min(per_image)}, медиана {median(per_image):g}, '
              f'среднее {mean(per_image):.1f}, макс. {max(per_image)}.',
              f'Мелкие объекты (меньшая сторона бокса < {SMALL_BOX_PX} px): '
              f'{sum(side < SMALL_BOX_PX for side in sides)} из {len(sides)} '
              f'({sum(side < SMALL_BOX_PX for side in sides) / len(sides):.0%}).', '']

    lines += ['## Воспроизводимость', '',
              f'SHA-256 всех {manifest_files} файлов датасета: [`reports/manifest.sha256`](manifest.sha256). '
              'Проверка из корня репозитория: `shasum -a 256 -c reports/manifest.sha256` (macOS) '
              'или `sha256sum -c reports/manifest.sha256` (Linux).', '']

    return '\n'.join(lines)
