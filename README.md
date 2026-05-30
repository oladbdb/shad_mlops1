# ML Fraud Detection Service

Docker-сервис для batch inference модели обнаружения мошеннических транзакций.

Сервис принимает файл `test.csv` в директории `./input`, выполняет preprocessing, применяет предобученную CatBoost-модель и сохраняет результат в формате `sample_submission.csv` в директорию `./output`.

## Что делает сервис

1. Загружает входной файл `test.csv` из директории `./input`.
2. Выполняет preprocessing данных.
3. Применяет предобученную модель CatBoost.
4. Сохраняет файл `sample_submission.csv` в директорию `./output`.
5. Дополнительно сохраняет:
   - `feature_importances_top5.json` — топ-5 feature importances модели;
   - `prediction_scores_density.png` — график распределения предсказанных моделью скоров.


## Архитектура решения
```
├── app/
│ └── app.py # Ядро сервиса с обработчиком файлов
├── artifacts/
│   └── preprocessor.pkl # Сохранённые preprocessing-артефакты, рассчитанные по train.csv заранее
├── models/
│ └── my_catboost.cbm # Сериализованная модель CatBoost
├── scripts/
│   └── build_preprocessor_artifacts.py # Скрипт для локальной подготовки preprocessor.pkl
├── src/
│ ├── preprocessing.py # Пайплайн обработки данных
│ └── scorer.py # Модуль применения модели и сохранения дополнительных результатов
└── input/ # Директория для загрузки test.csv на скоринг
│   └── .gitkeep
└── output/ # Директория с результатами скоринга
│   └── .gitkeep
├── .dockerignore
├── .gitignore
├── Dockerfile
├── README.md
├── requirements.txt
```

## Ключевые особенности

### Многоуровневое логирование
- Регистрация всех событий в файл `/app/logs/service.log`
- Консольный вывод для мониторинга в реальном времени
- 3 уровня детализации:
  - `INFO`: Основные этапы обработки
  - `DEBUG`: Детали преобразования данных
  - `ERROR`: Критические сбои с трейсбэками

### Пайплайн обработки данных (`preprocessing.py`)
1. **Временные признаки**:
   - Извлечение часа, дня недели, месяца
   - Удаление исходного timestamp
   
2. **Геопространственные расчеты**:
   - Расчет расстояния (км) между клиентом и мерчантом
   - Использование формулы гаверсинусов

3. **Категориальные переменные**:
   - Группировка редких категорий (N+1 кодирование)
   - Mean-encoding с учетом целевой переменной

4. **Числовые признаки**:
   - Импутация средними значениями
   - Логарифмирование с добавлением эпсилон-коррекции

### Модельный слой (`scorer.py`)
- Автоматическая загрузка модели CatBoost из `models/my_catboost.cbm`
- Порог классификации: `0.98`
- Батчевая обработка через `predict_proba`
- Формирование файла `sample_submission.csv`
- Дополнительная выгрузка:
  - `feature_importances_top5.json`
  - `prediction_scores_density.png`

### Preprocessing-артефакты
- Файл `train.csv` не нужен для запуска контейнера
- Все необходимые данные для обработки сохранены в `artifacts/preprocessor.pkl`
- Скрипт `scripts/build_preprocessor_artifacts.py` используется только для пересоздания артефактов


## Быстрый старт

### Требования
- Docker 20.10+
- 2 ГБ свободного места
- GPU не требуется, inference выполняется на CPU

### Запуск сервиса

1. Соберите образ

```bash
docker build -t fraud-detector .
```

2. Подготовьте входной файл

Перед запуском контейнера разместите файл формата `test.csv` из соревнования https://www.kaggle.com/competitions/teta-ml-1-2025 в директории `./input`.

Сервис автоматически обработает все `.csv` файлы, которые уже находятся в `./input` на момент запуска контейнера.

3. Запустите контейнер с монтированием томов

```bash
docker run -it --rm \
  -v ./input:/app/input \
  -v ./output:/app/output \
  fraud-detector
```

Для Windows PowerShell:
```powershell
docker run -it --rm `
  -v ${PWD}/input:/app/input `
  -v ${PWD}/output:/app/output `
  fraud-detector
```

4. После запуска контейнер обработает файл `test.csv` из директории `./input` и сохранит результаты в директорию `./output`.

Также сервис продолжит работать и будет отслеживать появление новых `.csv` файлов в директории `./input`.

 ## Формат результата

После обработки входного файла в директории `./output` появятся:

```text
sample_submission.csv
feature_importances_top5.json
prediction_scores_density.png
```

Основной файл результата:

```text
sample_submission.csv
```

Содержит два столбца:

```csv
index,prediction
```

## Дополнительные результаты

### feature_importances_top5.json

Файл содержит топ-5 наиболее важных признаков модели.

Формат:

```json
{
  "feature_name_1": 12.34,
  "feature_name_2": 10.15,
  "feature_name_3": 8.91,
  "feature_name_4": 7.42,
  "feature_name_5": 6.33
}
```

### prediction_scores_density.png

Файл содержит график плотности распределения предсказанных моделью скоров по загруженному датасету.



## Пересборка preprocessing-артефактов

Обычному пользователю сервиса этот шаг не нужен.

Если необходимо заново создать `artifacts/preprocessor.pkl`, нужно разместить `train.csv` в директории:

```text
./train_data/train.csv
```

Затем выполнить:

```bash
python scripts/build_preprocessor_artifacts.py
```

После этого файл `train.csv` не требуется для запуска Docker-сервиса.
