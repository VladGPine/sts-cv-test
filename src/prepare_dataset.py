import re
from collections import defaultdict
from pathlib import Path

from src.utils import file_sha256


GROUP_RULES = [
    (re.compile(r'^(?:Снимок экрана от|Screenshot from) (\d{4}-\d{2}-\d{2})\b'), 'screenshot {0}'),
    (re.compile(r'^(\d{2}-\d{2}-\d{4}) \d{6}$'), '{0}'),
    (re.compile(r'^\d+_(.+)$'), '{0}'),
    (re.compile(r'^(.+)_\d{6,}$'), '{0}'),
]


def find_duplicates(paths: list[Path]) -> list[list[Path]]:
    by_hash = defaultdict(list)

    for path in sorted(paths):
        by_hash[file_sha256(path)].append(path)

    return [l for l in by_hash.values() if len(l) > 1]


def group_key(stem: str) -> str:
    for pattern, template in GROUP_RULES:
        match = pattern.match(stem)
        if match:
            return template.format(*match.groups())

    return stem