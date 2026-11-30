from collections import defaultdict
from pathlib import Path

from src.utils import file_sha256


def find_duplicates(paths: list[Path]) -> list[list[Path]]:
    by_hash = defaultdict(list)

    for path in sorted(paths):
        by_hash[file_sha256(path)].append(path)

    return [l for l in by_hash.values() if len(l) > 1]