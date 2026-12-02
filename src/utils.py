import hashlib
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont


CLASS_COLORS = [
    (230, 25, 75), (60, 180, 75), (255, 225, 25), (0, 130, 200), (245, 130, 48),
    (145, 30, 180), (70, 240, 240), (240, 50, 230), (210, 245, 60), (250, 190, 212),
    (0, 128, 128), (220, 190, 255), (170, 110, 40), (255, 250, 200), (128, 0, 0),
]
UNKNOWN_CLASS_COLOR = (255, 0, 255)
BANNER_COLOR = (200, 0, 0)
TEXT_COLOR = (0, 0, 0)
BANNER_TEXT_COLOR = (255, 255, 255)


def _parse_label_lines(label_path: Path) -> list[tuple[int, int, float, float, float, float]]:
    boxes = []
    text = label_path.read_text(encoding='utf-8-sig', errors='replace')

    for line_number, line in enumerate(text.splitlines(), start=1):
        tokens = line.split()
        if len(tokens) != 5:
            continue
        try:
            class_id = int(float(tokens[0]))
            x, y, w, h = (float(token) for token in tokens[1:])
        except ValueError:
            continue
        boxes.append((line_number, class_id, x, y, w, h))
    return boxes


def _draw_caption(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str,
                  font: ImageFont.FreeTypeFont, fill: tuple[int, int, int],
                  text_color: tuple[int, int, int]) -> None:
    left, top, right, bottom = draw.textbbox(xy, text, font=font)
    pad = 2
    draw.rectangle((left - pad, top - pad, right + pad, bottom + pad), fill=fill)
    draw.text(xy, text, fill=text_color, font=font)


def draw_boxes(image_path: Path, label_path: Path | None, classes: list[str], output_path: Path) -> None:
    with Image.open(image_path) as source:
        image = source.convert('RGB')

    width, height = image.size
    line_width = max(2, round(min(width, height) / 300))
    font = ImageFont.load_default(size=max(12, round(min(width, height) / 45)))
    draw = ImageDraw.Draw(image)

    if label_path is None:
        boxes = []
        banner = 'NO LABEL'
    else:
        boxes = _parse_label_lines(label_path)
        banner = 'EMPTY LABEL' if not boxes else None

    for line_number, class_id, x, y, w, h in boxes:
        left = (x - w / 2) * width
        top = (y - h / 2) * height
        right = (x + w / 2) * width
        bottom = (y + h / 2) * height

        if 0 <= class_id < len(classes):
            color = CLASS_COLORS[class_id % len(CLASS_COLORS)]
            caption = f'{line_number}: {classes[class_id]}'
        else:
            color = UNKNOWN_CLASS_COLOR
            caption = f'{line_number}: UNKNOWN({class_id})'

        draw.rectangle((left, top, right, bottom), outline=color, width=line_width)

        caption_height = draw.textbbox((0, 0), caption, font=font)[3]
        caption_y = top - caption_height - 4 if top - caption_height - 4 >= 0 else max(top, 0) + 2
        _draw_caption(draw, (max(left, 0) + 2, caption_y), caption, font, color, TEXT_COLOR)

    if banner:
        _draw_caption(draw, (10, 10), banner, font, BANNER_COLOR, BANNER_TEXT_COLOR)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path, quality=90)


def render_samples(images_dir: Path, labels_dir: Path, output_dir: Path, classes: list[str]) -> list[Path]:
    saved = []

    for image_path in sorted(images_dir.iterdir()):
        if image_path.name.startswith('.') or image_path.suffix.lower() not in {'.jpg', '.jpeg', '.png', '.bmp'}:
            continue

        label_path = labels_dir / f'{image_path.stem}.txt'
        output_path = output_dir / f'{image_path.stem}.jpg'
        draw_boxes(image_path, label_path if label_path.exists() else None, classes, output_path)
        saved.append(output_path)

    return saved


def file_sha256(path: Path) -> str:
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def git_commit() -> str:
    result = subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True)

    return result.stdout.strip() if result.returncode == 0 else 'nogit'


def git_is_dirty() -> bool:
    result = subprocess.run(['git', 'status', '--porcelain'], capture_output=True, text=True)

    return result.returncode == 0 and bool(result.stdout.strip())


if __name__ == '__main__':
    import argparse

    from src.validate_labels import load_classes

    parser = argparse.ArgumentParser(description='Draw YOLO boxes on every image of a dataset for visual review')
    parser.add_argument('dataset_dir', type=Path, help='folder with classes.txt, images/, labels/')
    parser.add_argument('output_dir', type=Path, help='where to save images with boxes')
    parser.add_argument('--labels', type=Path, default=None, help='labels folder, default: <dataset_dir>/labels')
    args = parser.parse_args()

    saved_files = render_samples(args.dataset_dir, args.output_dir, load_classes(args.dataset_dir / 'classes.txt'))
    print(f'Saved {len(saved_files)} images to {args.output_dir}')
