# data

- `raw/` — место для полного датасета; в git не хранится.
- `annotations/` — исправленная разметка мини-выборки:
  - `labels/` — разметка после проверки и исправления в CVAT (используется `src.prepare_dataset`);
  - `README.md` — правила разметки;
  - `review.csv` — результат проверки каждого изображения (`ok` / `fixed` / `annotated`).
- `processed/` — датасет для обучения: `images/` и `labels/` по выборкам train/val/test и `dataset.yaml`.
  Создаётся командой:

  ```bash
  python -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42
  ```

  Хеши файлов — `reports/manifest.sha256`.