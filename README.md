# sts-cv-test

Подготовка мини-выборки дорожной сцены и воспроизводимый эксперимент детекции объектов
на Ultralytics YOLO с локальным логированием в TensorBoard.

Все команды выполняются **из корня репозитория**.

## Установка

Python 3.12, зависимости зафиксированы в `requirements.txt`.

```bash
git clone https://github.com/VladGPine/sts-cv-test.git
cd sts-cv-test
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

При первом запуске эксперимента Ultralytics скачает веса `yolo26n.pt` (~5 МБ) и шрифт для графиков,
нужен доступ в интернет.

Проверка:

```bash
python -m pytest
```

## Быстрый старт

```bash
# 1. Подготовка данных: проверка, split, dataset.yaml, отчёт, визуализация, manifest
python -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42

# 2. Проверка конвейера обучения (1 эпоха, 320 px, половина train)
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml --dry-run

# 3. Короткое обучение (20 эпох)
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml

# 4. Просмотр результатов: http://localhost:6006
tensorboard --logdir runs
```

## 1. Подготовка данных

Исходная выборка — `test_data/traffic_v5_mini/` (40 изображений, 11 классов в `classes.txt`),
в репозитории не изменяется.

### Что найдено и как исправлено

1. **Автоматическая проверка** — `src/validate_labels.py`:
   изображения (битые, обрезанные, расширение не совпадает с форматом, EXIF-поворот),
   файлы разметки (кодировка, пустые, дубликаты строк), каждая строка
   (5 значений, `class_id` из `classes.txt`, координаты в [0, 1], ненулевой размер, бокс не выходит за кадр),
   соответствие изображений и разметки.

   ```bash
   python -m src.validate_labels test_data/traffic_v5_mini
   ```

   На исходных данных: 10 изображений без разметки, 4 бокса за пределами кадра, 2 бокса с неизвестным классом 11.
   Битых изображений нет.

2. **Ручная проверка каждого изображения** с нарисованными боксами:

   ```bash
   python -m src.utils test_data/traffic_v5_mini reports/samples
   ```

   Ошибки найдены в 14 из 30 размеченных изображений: неверные классы (чаще всего `bus` вместо `car`),
   пропущенные объекты (в основном пешеходы), смещённые и неплотные боксы, боксы без объекта.
   Все 4 бокса за пределами кадра оказались неверно нарисованными, а не объектами у края.
   Отсутствие `.txt` не считалось подтверждением фона: все 10 изображений без разметки размечены.

3. **Исправление в CVAT** (формат Ultralytics YOLO Detection 1.0) по правилам
   [`data/annotations/README.md`](data/annotations/README.md); результат по каждому изображению —
   [`data/annotations/review.csv`](data/annotations/review.csv) (16 `ok`, 14 `fixed`, 10 `annotated`).
   После экспорта ID классов сверены с `classes.txt`, разметка повторно проверена валидатором — ошибок нет:

   ```bash
   python -m src.validate_labels test_data/traffic_v5_mini --labels data/annotations/labels
   ```

### Сборка датасета

`src/prepare_dataset.py` берёт изображения из `--input`, исправленную разметку из `data/annotations/labels/`
(параметр `--annotations`) и:

- останавливается, если валидация находит ошибки;
- удаляет побайтовые дубликаты изображений (SHA-256; в выборке не найдены);
- делит на train/val/test 70/15/15 **по группам**: кадры одного видео и скриншоты одного дня
  (правила по именам файлов — `GROUP_RULES`) попадают в одну выборку целиком, чтобы почти одинаковые
  кадры не оказались и в train, и в test;
- пишет `data/processed/{images,labels}/{train,val,test}` и `data/processed/dataset.yaml`
  (без поля `path`: Ultralytics ищет выборки относительно самого файла, абсолютных путей нет).

Результаты:

| Путь | Что |
|---|---|
| `data/processed/` | готовый датасет: 28 / 6 / 6 изображений |
| `reports/dataset_report.md` | отчёт: статистика по выборкам и классам, найденные проблемы, разбиение |
| `reports/samples/{train,val,test}/` | изображения с боксами (генерируются, в git не хранятся) |
| `reports/manifest.sha256` | SHA-256 каждого файла `data/processed/` |

### Воспроизводимость данных

Тот же `--seed` даёт побайтово тот же датасет и отчёт (в отчёте нет дат). Проверка:

```bash
python -m src.prepare_dataset --input test_data/traffic_v5_mini --output data/processed --seed 42
git status                                  # nothing to commit
shasum -a 256 -c reports/manifest.sha256    # macOS; на Linux: sha256sum -c reports/manifest.sha256
```

`.gitattributes` запрещает git менять окончания строк в `data/` и `test_data/`, иначе хеши manifest
разошлись бы с файлами после клонирования (одна исходная разметка в `test_data/` в CRLF — сохранена как есть).

### Ограничения выборки

- Сильный дисбаланс: `car` — 62% объектов, `pedestrian` — 26%, у `bicycle`, `lorry`, `fire_truck` меньше 10 объектов.
- `bicycle` и `lorry` нет в val и test — метрики по ним не считаются. Seed не подбирался под состав test.
- Половина боксов меньше 32 px по меньшей стороне.
- Серия `screenshot 2023-06-05` целиком в test, поэтому пешеходов в test непропорционально много —
  цена разбиения по группам.

## 2. Эксперимент YOLO + TensorBoard

```bash
python -m src.run_experiment --config configs/yolo.yaml --data data/processed/dataset.yaml [--dry-run]
```

- **Конфигурация** — `configs/yolo.yaml`: модель, параметры `model.train()` (секция `train`),
  переопределения для `--dry-run` (секция `dry_run`), число примеров предсказаний. Опечатка в ключе — ошибка.
- **Модель** — `yolo26n.pt`, предобучена на COCO. Ultralytics переносит веса головы для классов
  с совпадающими именами (`bicycle`, `car`, `motorcycle`, `bus`, `truck`); `pedestrian` (в COCO — `person`)
  учится с нуля.
- **Папка запуска** — `runs/<YYYYmmdd-HHMMSS>_<name>_<git-хеш>/`, новая на каждый запуск.
- **Checkpoint'ы** — `weights/last.pt`, `weights/best.pt` и каждые 5 эпох (`save_period`).
- **Логи** — собственный `SummaryWriter` (`src/tensorboard_logger.py`), подключённый к колбэкам Ultralytics;
  встроенная интеграция Ultralytics с TensorBoard не используется. Сервер и аккаунт не нужны.

### Состав логов TensorBoard

```bash
tensorboard --logdir runs
```

| Вкладка | Теги | Когда пишется |
|---|---|---|
| Scalars | `loss/{box,cls,l1}_{train,val}` | после каждой эпохи |
| Scalars | `metrics/precision`, `metrics/recall`, `metrics/mAP50`, `metrics/mAP50-95` (val) | после каждой эпохи |
| Scalars | `lr/pg0..pg2` — learning rate групп параметров | после каждой эпохи |
| Scalars | `best/*` — те же 4 метрики для `best.pt` | один раз, после обучения |
| Images | `confusion_matrix/confusion_matrix`, `confusion_matrix/confusion_matrix_normalized` | после обучения |
| Images | `predictions/<имя>` — первые 4 изображения val с предсказанными боксами (`conf ≥ 0.25`) | после обучения |
| Text | `config` — итоговый конфиг; `run_info` — git-коммит и флаг незакоммиченных изменений, хеш `dataset.yaml` и `manifest.sha256` (версия датасета), версии Python, torch, Ultralytics | при старте |
| HParams | параметры запуска + итоговые метрики — сравнение запусков | после обучения |

Шаг по оси X — номер эпохи. Те же сведения о версиях — в `run_info.yaml` в папке запуска;
там же стандартные файлы Ultralytics (`results.csv`, графики, `args.yaml`).

### Результаты

На M1 Pro (`device: mps`):

| Запуск | Эпохи | imgsz | Время | P | R | mAP@0.5 | mAP@0.5:0.95 |
|---|---|---|---|---|---|---|---|
| dry-run | 1 | 320 | ~15 с | 0.61 | 0.16 | 0.148 | 0.082 |
| baseline | 20 | 640 | ~1.5 мин | 0.43 | 0.28 | 0.215 | 0.150 |

Лучший класс — `car` (mAP@0.5 0.56). `pedestrian` не обнаруживается (R = 0): мелкие объекты и нет
перенесённых из COCO весов. Следующий шаг — `imgsz: 1280`. На 6 изображениях val метрики по редким
классам статистически незначимы.

### Воспроизводимость обучения

`seed: 42`, `deterministic: true`. На MPS часть операций PyTorch не имеет детерминированной реализации
(предупреждение `index_put_with_accumulate_mps`), поэтому повторный запуск может дать немного другие веса
и метрики; подготовка данных при этом воспроизводима побайтово.

### Логи эксперимента

По регламенту логи и веса в git не хранятся (`runs/*` и `*.pt` в `.gitignore`).
Логи запусков приложены отдельным архивом `runs.zip` (без весов); распаковать в корень репозитория
и открыть `tensorboard --logdir runs`. Архив создан командой:

```bash
zip -r runs.zip runs -x '*.pt'
```

## Структура

```text
configs/yolo.yaml            конфигурация эксперимента
src/validate_labels.py       проверка изображений и YOLO-разметки
src/prepare_dataset.py       сборка датасета: дубликаты, группы, split, dataset.yaml
src/dataset_report.py        отчёт, статистика, manifest
src/utils.py                 визуализация боксов, хеши, git
src/run_experiment.py        CLI эксперимента: конфиг, папка запуска, обучение
src/tensorboard_logger.py    логирование в TensorBoard через SummaryWriter
tests/                       pytest: валидация, split, сборка датасета, отчёт, логгер, конфиг
test_data/traffic_v5_mini/   исходная мини-выборка (не изменяется)
data/annotations/            исправленная разметка, правила разметки, журнал проверки
data/processed/              готовый датасет
reports/                     отчёт, manifest, визуализация
runs/                        папки запусков (в git только .gitkeep)
```

`src/dataset_report.py` и `data/annotations/` добавлены к структуре из задания.

### Логи эксперимента

По регламенту логи и веса в git не хранятся (`runs/*` и `*.pt` в `.gitignore`).
Чтобы получить логи, повторите запуски из раздела «Быстрый старт» (шаги 2–3) и откройте
`tensorboard --logdir runs`. На Apple M1 Pro оба запуска занимают около двух минут.
Результаты исходных запусков приведены в таблице выше.