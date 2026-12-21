# PPG models comparison

Оценка ЧСС по PPG-сигналу Galaxy Watch и сравнение двух предобученных моделей (PaPaGei, PulsePPG) с простым базовым алгоритмом по пикам.

<details>
<summary>Ссылки на используемые модели/датасеты</summary>

- [PaPaGei repo](https://github.com/Nokia-Bell-Labs/papagei-foundation-model)
- [PaPaGei предобученные веса](https://zenodo.org/records/13983110)
- [PulsePPG repo](https://github.com/maxxu05/pulseppg)
- [PulsePPG предобученные веса](https://zenodo.org/records/17345536)
- [датасет GalaxyPPG](https://zenodo.org/records/14635823)
- [репозиторий с дополнительным кодом](https://github.com/Kaist-ICLab/GalaxyPPG-Supplementary-Code)

</details>

## 1. Установка

### 1.1. Клонирование репозитория

```powershell
git clone https://github.com/Aster0N/ppg-models-comparison.git
cd ppg-models-comparison
```

### 1.2. Виртуальное окружение

**Рекомендуется Python 3.10.**

```powershell
py -3.10 -m venv .venv
```

**Активация .venv:**

<u>powershell</u>

```powershell
.\venv\Scripts\Activate.ps1
```

<u>cmd</u>

```cmd
venv\Scripts\activate.bat
```

<u>bash</u>

```bash
source venv/bin/activate
```

**Установка пакетного менеджера pip**

```
python -m pip install --upgrade pip
```

### 1.3. Установка зависимостей

```powershell
pip install -r requirements.txt
```

Для CPU-версии PyTorch при необходимости:

```powershell
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

Для проверки установки можно выполнить:

```powershell
python -c "import torch, numpy, scipy, pandas, sklearn; print(torch.__version__)"
python -c "import pyPPG; print('pyPPG ok')"
```

### 1.4. Данные и веса моделей

Перед запуском нужно разместить исходный [датасет GalaxyPPG](https://zenodo.org/records/14635823) в папке `data_raw/Dataset/`.

Веса моделей должны находиться по путям:

- `src/models/papagei-foundation-model/weights/papagei_s.pt`;
- `src/models/pulseppg/weights/pulseppg/checkpoint_best.pkl`.

## 2. Структура проекта

```text
data_raw/
  Dataset/                          исходные данные GalaxyPPG
  *                                 выполнение и доработка Supplementary-Code
data_processed/
  windows.csv                       исходные окна
  windows_resampled.csv             окна, приведённые к 25 Гц
  windows_for_papagei.npz           входы PaPaGei: (N, 1, 1250)
  windows_for_pulseppg.npz          входы PulsePPG: (N, 1, 500)
  embeddings_papagei_s.npz          эмбеддинги PaPaGei: (N, 512)
  embeddings_pulseppg.npz           эмбеддинги PulsePPG: (N, 512)

notebooks/
  preprocessing.ipynb               1. запуск инспекции и предобработки данных
  baseline.ipynb                    2. запуск самописного алгоритма peak-baseline
  train_models.ipynb                3. подготовка входов, эмбеддинги, обучение регрессоров
  evaluate_hr_predictions.ipynb     4. расчёт метрик и отображение графиков

results/
  galaxyPPG_inspection/             схемы и список исходных CSV-файлов
  timestamps/                       сводки по временным меткам и выравниванию
  baseline/                         предсказания базового алгоритма
  trained_regressors/               метрики и предсказания обученных регрессоров
  evaluation/                       итоговые метрики и графики

src/
  config.py                         пути к данным и результатам
  preprocessing/
    inspect_source_data.py          инспекция исходных файлов
    prepare_data.py                 выравнивание, окна, метки, ресемплинг
  baseline/
    peak_hr.py                      базовый алгоритм ЧСС по пикам
  models/
    prepare_model_inputs.py         1. подготовка входов для моделей
    extract_papagei_embeddings.py   2. извлечение эмбеддингов PaPaGei
    extract_pulseppg_embeddings.py  3. извлечение эмбеддингов PulsePPG
    train_hr_regressors.py          4. обучение Ridge/RF/HistGB по эмбеддингам
    evaluate_hr_predictions.py      5. итоговые метрики и графики
    papagei-foundation-model/       клонированный репозиторий PaPaGei
    pulseppg/                       клонированный репозиторий PulsePPG

requirements.txt                    основные зависимости
requirements-step3.txt              зависимости для шага 3
отчёт.txt                           краткий отчёт по сравнению моделей
```

## 3. Как запускать проект

### 3.1. Рекомендуемый способ

Запускать ноутбуки нужно по порядку:

1. `notebooks/preprocessing.ipynb` - инспекция исходных файлов, выравнивание меток времени, создание окон и ресемплинг
2. `notebooks/baseline.ipynb` - запуск базового алгоритма по пикам
3. `notebooks/train_models.ipynb` - подготовка входов для моделей, извлечение эмбеддингов и обучение регрессоров
4. `notebooks/evaluate_hr_predictions.ipynb` - расчёт метрик и отображение всех графиков

### 3.2. Запуск скриптов вручную

Все команды выполняются из корня проекта при активированном `.venv` в следующем порядке.
_(выполнение скрипта `src\preprocessing\inspect_source_data.py`) - опционально_

```powershell
python src\preprocessing\inspect_source_data.py
python src\preprocessing\prepare_data.py

python src\baseline\peak_hr.py

python src\models\prepare_model_inputs.py
python src\models\extract_papagei_embeddings.py
python src\models\extract_pulseppg_embeddings.py
python src\models\train_hr_regressors.py

python src\models\evaluate_hr_predictions.py
```

## 4. Задачи скриптов

### `src/preprocessing/inspect_source_data.py`

Обходит папки участников, собирает список CSV-файлов и схемы колонок.

Ожидаемые результаты:

- `results/galaxyPPG_inspection/source_file_inspection.csv`;
- `results/galaxyPPG_inspection/source_file_schemas.csv`.

### `src/preprocessing/prepare_data.py`

Выравнивает метки времени Galaxy Watch и Polar, формирует 10-секундные окна с шагом 2 секунды, вычисляет метку ЧСС как медиану эталонных значений в окне и выполняет ресемплинг к 25 Гц.

Ожидаемые результаты:

- `results/timestamps/participant_ppg_hr_timestamps.csv`;
- `results/timestamps/participant_ppg_hr_timestamps_alignment.csv`;
- `data_processed/windows.csv`;
- `data_processed/windows_resampled.csv`.

### `src/baseline/peak_hr.py`

Фильтрует PPG полосовым фильтром 0.7–3.5 Гц, находит пики, переводит медианный интервал между пиками в ЧСС и сохраняет предсказанные значения.

Ожидаемый результат:

- `results/baseline/peak_hr_predictions.csv` с колонками участника, номерами окон, эталонной и предсказанной ЧСС.

### `src/models/prepare_model_inputs.py`

Готовит входы для обеих моделей по `windows_resampled.csv`:

- PaPaGei: 25 -> 125 Гц, 1250 отсчётов на окно, предобработка pyPPG;
- PulsePPG: 25 -> 50 Гц, 500 отсчётов на окно, per-window z-score.

Ожидаемые результаты:

- `data_processed/windows_for_papagei.npz`;
- `data_processed/windows_for_pulseppg.npz`.

### `src/models/extract_papagei_embeddings.py`

Загружает `papagei_s.pt`, запускает модель в режиме инференса и извлекает 512-мерные эмбеддинги.

Ожидаемый результат:

- `data_processed/embeddings_papagei_s.npz`.

### `src/models/extract_pulseppg_embeddings.py`

Загружает `checkpoint_best.pkl`, запускает PulsePPG в режиме инференса и извлекает 512-мерные эмбеддинги.

Ожидаемый результат:

- `data_processed/embeddings_pulseppg.npz`.

### `src/models/train_hr_regressors.py`

Обучает Ridge, Random Forest и HistGradientBoosting по эмбеддингам. Используется `GroupKFold(5)` с группировкой по `participant_id`.

Ожидаемые результаты:

- `results/trained_regressors/regressor_summary_metrics.csv`;
- `results/trained_regressors/regressor_fold_metrics.csv`;
- `results/trained_regressors/regressor_predictions.csv`.

### `src/models/evaluate_hr_predictions.py`

Пересчитывает MAE и RMSE по сохранённым out-of-fold предсказаниям и базовому методу, после чего строит графики рассеяния, гистограммы ошибок и диаграммы Бланда–Алтмана.

Ожидаемые результаты:

- `results/evaluation/metrics_comparison.csv`;
- `results/evaluation/metrics_per_participant.csv`;
- `results/evaluation/plots/*.png`.
