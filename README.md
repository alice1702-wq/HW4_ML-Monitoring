# ML-Monitoring · мониторинг модели выживания Titanic

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB)
![CatBoost 1.2.8](https://img.shields.io/badge/CatBoost-1.2.8-FFCC00)
![Evidently 0.7.21](https://img.shields.io/badge/Evidently-0.7.21-7C3AED)
![Prometheus 3.5.0](https://img.shields.io/badge/Prometheus-3.5.0-E6522C)

Практическое задание № 4 по MLOps, УрФУ. Одна обученная модель бинарной классификации, четыре сценария искусственного сдвига, мониторинг качества и групповых различий. Не реальная система принятия решений.

**Главный результат:** при снижении доли выживших с 30% до 10% F1 падает с 0,7000 до 0,5000, хотя Accuracy увеличивается с 0,8400 до 0,8800. При сочетании с возрастным сдвигом F1 = 0,5405. Сравнение с независимым reference даёт F1 0,8254 → 0,5405. В реальном запуске Prometheus сработал для `target_drift` и `combined_drift`; чистый контроль и возрастной сценарий тревогу не вызвали.

## Архитектура

```mermaid
flowchart LR
  A[Titanic · 891] --> B[Split · seed 42]
  B --> C[Train · CatBoost]
  B --> R[Reference]
  B --> D[Current pool]
  D --> S[Baseline / age +5 / target 10% / combined]
  C --> P[Predictions]
  R --> P
  S --> P
  P --> Q[Quality + fairness]
  P --> E[Evidently + statistical tests]
  Q --> J[Monitoring JSON]
  J --> H[HTTP exporter]
  H --> M[Prometheus]
  M --> L[LowModelF1]
  L --> V[verify.py]
```

| Требование ДЗ | Реализация и доказательства |
|---|---|
| Датасет и модель | [data.py](src/data.py), [run.py](run.py), [паспорт](reports/metrics/dataset.json) |
| Возраст +5 лет; изменение долей классов | [Сценарии](src/data.py), [проверка сдвига](reports/metrics/paired_age_shift.json) |
| Evidently | [Сигналы](reports/metrics/evidently_signals.csv), четыре HTML/JSON ниже |
| Fairness по sex | [Группы](reports/metrics/fairness_groups.csv), [сводка](reports/metrics/fairness_summary.csv) |
| F1 и алерт Prometheus | [Экспортер](exporter.py), [правило](rules.yml), [фактические ответы API](reports/metrics/prometheus_evidence.json), [promtool](reports/metrics/promtool.log) |
| Воспроизводимость | [Poetry](pyproject.toml), [lock](poetry.lock), [тесты](tests/test_monitoring.py) |

## 1. Данные и методология

Используется обучающая таблица [Kaggle Titanic](https://www.kaggle.com/competitions/titanic), 891 историческое наблюдение. При отсутствии локального CSV скрипт получает копию из [демо Gradio](https://github.com/gradio-app/hub-titanic/blob/b2159830d88e2e36daa5e2792f3382293e51b3b6/train.csv) с закреплённой ревизией и проверяет SHA-256 исходного файла. Содержимое девяти оставленных столбцов совпало с предоставленной исходной таблицей. Условия дальнейшего распространения исходной таблицы отдельно не подтверждены: CSV не включён в репозиторий; можно также скачать `train.csv` непосредственно с Kaggle и передать его через `--data`. Имена, номера билетов, каюты не используются и не сохраняются при автоматической подготовке.

- Цель: survived = 1 (выжил), отрицательный класс = 0.
- Входы: pclass, sex, age, sibsp, parch, fare, embarked. PassengerId используется только для проверки разбиений; не подаётся в модель.
- 177 пропусков Age; 2 Embarked. Числовые NaN обрабатывает CatBoost, категориальные пропуски заменяются на отдельную категорию Unknown. Sex участвует в модели и затем используется для группового аудита.
- 891 уникальный ID; 127 строк с повторяющимися наборами модельных признаков (разные пассажиры). Пересечения ID между train, reference, current pool нет. Сходство семейных/групповых записей остаётся возможным ограничением случайного разбиения.
- Стратификация по survived: train = 445, reference = 178, current pool = 268. Seed = 42 для разбиений, отбора и обучения; CatBoost CPU, 350 итераций, depth=4, learning rate=0,05, порог прогноза 0,5. Модель обучается один раз, не обновляется на оценочных данных.
- Baseline: случайные 150 строк current pool (45 выживших). Age drift: те же записи, +5 к известному возрасту. Target drift: отбор без повторов 15 выживших и 135 погибших из current pool, метки не меняются. Combined: тот же целевой пакет, +5 лет. Сценарии пересекаются и не независимы друг от друга.

Согласно лекции «Мониторинг моделей машинного обучения» (слайды 5, 7–8, 10, 13), разделяем сдвиг P(X), долю P(Y), качество и изменение P(Y|X). Эксперимент искусственный, не временной; не доказывает concept drift.

## 2. Качество модели

| Выборка | N | Доля класса 1 | Accuracy | Precision | Recall | F1 | ROC-AUC | ΔF1 к baseline |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Reference | 178 | 38,20% | 0,8764 | 0,8966 | 0,7647 | 0,8254 | 0,9092 | +0,1254 |
| Baseline | 150 | 30% | 0,8400 | 0,8000 | 0,6222 | 0,7000 | 0,8215 | 0 |
| Age drift | 150 | 30% | 0,8400 | 0,8000 | 0,6222 | 0,7000 | 0,8255 | 0 |
| Target drift | 150 | 10% | 0,8800 | 0,4286 | 0,6000 | 0,5000 | 0,8153 | −0,2000 |
| Combined | 150 | 10% | 0,8867 | 0,4545 | 0,6667 | 0,5405 | 0,8217 | −0,1595 |

[Все метрики и матрицы ошибок (CSV)](reports/metrics/quality.csv). F1 — гармоническое среднее precision и recall класса выживших. Accuracy вырастает из-за доминирующего отрицательного класса; ROC-AUC меняется заметно меньше, чем F1. Различие между reference и baseline отражает обычную вариативность составов выборок; эффект вмешательства оценивается относительно baseline.

![Качество модели](reports/figures/quality.png)

## 3. Обнаружение сдвигов

![Распределения возраста и целевого класса](reports/figures/drift.png)

Evidently 0.7.21: `Dataset.from_pandas → DataDefinition → Report(DataDriftPreset) → run`. Числовые распределения проверяются KS, бинарные — z-тестом, pclass — χ². Для редких категорий embarked и parch используется расстояние Jensen–Shannon с демонстрационным порогом 0,1. При первичном запуске штатный χ² для embarked из-за отсутствующей в reference редкой категории дал нулевое p-значение и предупреждение деления на ноль, поэтому этот сигнал нельзя интерпретировать буквально. Расстояние позволяет сравнить распределения без этого вырожденного теста. Это диагностический порог, не p-значение; не оптимизировался под результат.

| Сценарий | Число сигналов / 10 | Отчёт HTML | JSON |
|---|---:|---|---|
| Baseline | 0 | [HTML](reports/evidently/baseline.html) | [JSON](reports/evidently/baseline.json) |
| Age drift | 0 | [HTML](reports/evidently/age_drift.html) | [JSON](reports/evidently/age_drift.json) |
| Target drift | 5 | [HTML](reports/evidently/target_drift.html) | [JSON](reports/evidently/target_drift.json) |
| Combined | 6 | [HTML](reports/evidently/combined_drift.html) | [JSON](reports/evidently/combined_drift.json) |

HTML скачать и открыть в браузере (GitHub не исполняет его интерактивный JavaScript). Сдвиг возраста +5 подтверждён построчно, но отдельный age drift относительно независимого reference не достиг значимости (p=0,13745). В combined age p=0,04143 — пограничный сигнал; при поправке Бонферрони p<0,005 не выполнено. По доле survived в обоих целевых сценариях p≈4,84×10⁻⁹. Изменились и связанные признаки/выходы sex, parch, prediction, score. Общая доля сигналов — 50% и 60%; этот показатель включает входы, истинные метки и предсказания, поэтому не равен исключительно feature drift.

Дополнительные [KS/χ²-тесты SciPy](reports/metrics/additional_drift_tests.csv) расчётны отдельно от Evidently, с поправкой Бонферрони на 10 сравнений внутри каждого сценария. После поправки в target и combined остаются survived, prediction, score, sex. Малые ожидаемые частоты (embarked), зависимость дискретных признаков и общий источник окон ограничивают интерпретацию. Не подменяем эффект сдвига значимостью: факт добавления 5 лет известен из дизайна, обнаруживаемость зависит от мощности теста.

## 4. Fairness по sex

Групповые метрики: численность, доля фактических выживших, доля положительных прогнозов (selection rate), Precision, TPR = Recall, FPR, F1. DI = min(selection rate) / max(selection rate); DPD = разница доли положительных прогнозов female−male; EOD = TPR female−male. Нулевые знаменатели обозначаются NaN; малые группы (<30) и малое число положительных/отрицательных исходов (<10) отмечаются отдельно. Сводные показатели не являются самостоятельным доказательством дискриминации.

| Выборка | DI | DPD | EOD |
|---|---:|---:|---:|
| Reference | 0,0752 | 0,7487 | 0,5499 |
| Baseline | 0,0122 | 0,7633 | 0,8750 |
| Age drift | 0,0122 | 0,7633 | 0,8750 |
| Target drift | 0,0274 | 0,5961 | 0,8182 |
| Combined | 0,0411 | 0,5877 | 0,5682 |

![Метрики fairness по группам](reports/figures/fairness.png)

В combined 4 выживших среди 119 мужчин, поэтому male TPR=0,25 нестабилен. В исходных данных значительно различается фактическая доля выживших в группах; исторические обстоятельства эвакуации, малый размер и использование sex моделью важны для интерпретации. Замена модели не следует автоматически из DI. [Все групповые показатели](reports/metrics/fairness_groups.csv).

## 5. Prometheus: метрики и алерт

HTTP-экспортер читает атомарно обновляемый `reports/metrics/monitoring.json`, отдаёт `model_f1_score{scenario="..."}`, размеры пакетов, F1 reference, baseline и порог. Это статический replay пакетных результатов с доступной разметкой, а не поток новых предсказаний; для нового пакета нужен новый расчёт. Предупреждение: F1 рассчитывается только при наличии фактических исходов.

Правило `LowModelF1`: `model_f1_score < scalar(model_f1_threshold)` в течение 15 секунд при scrape/evaluation каждые 5 секунд. Порог = clean baseline F1 − 0,05 = **0,65**. Допуск в пять абсолютных пунктов перенесён из первоначальной версии эксперимента; точка отсчёта заменена на чистый контроль, чтобы не смешивать эффект сдвига и разницу между независимыми окнами. Это учебный SLA, не универсальная бизнес-норма.

| Сценарий | F1 | Фактическое состояние |
|---|---:|---|
| baseline | 0,7000 | нет firing |
| age_drift | 0,7000 | нет firing |
| target_drift | 0,5000 | firing |
| combined_drift | 0,5405 | firing |

Проверка выполнена через настоящий нативный Prometheus 3.5.0: target UP, четыре значения F1 совпали с расчётом, порог совпал; обе ожидаемые тревоги активны. Проверены синтаксис правил и тест переходов pending→firing→resolved, включая равенство порогу. [Сырые ответы API](reports/metrics/prometheus_evidence.json), [вывод promtool](reports/metrics/promtool.log). Docker Compose подготовлен, но в среде фактической проверки Docker не был установлен. Контейнерный запуск проверяется CI при наличии доступа к GitHub Actions.

Governance: сигнал требует проверить полноту меток, состав окна, ошибки по классам и группам, затем зафиксировать вывод и согласовать действие с владельцем модели; отдельно проверяется пригодность любых исправлений. Автоматического переобучения нет.

## 6. Воспроизведение

Python 3.12 (проверено 3.12.16), Poetry 2.2.1, Docker Desktop/Engine с Compose v2 для контейнерной проверки.

```powershell
git clone https://github.com/alice1702-wq/ML-Monitoring.git
cd ML-Monitoring
py -3.12 -m pip install poetry==2.2.1
poetry install
poetry run python run.py
poetry run pytest -q
docker compose up --build -d
poetry run python verify.py
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose exec -w /etc/prometheus prometheus promtool test rules rules_test.yml
docker compose down
```

Для Linux/macOS вместо `py -3.12` — `python3.12`; остальные команды общие. Если работаешь с архивом, распакуй его и перейди в корень вместо git clone. При первой загрузке данных нужен интернет; можно положить исходную локальную копию в `data/titanic.csv` или указать путь `poetry run python run.py --data path/to/train.csv`.

- <http://localhost:8000/metrics> — метрики;
- <http://localhost:9090/targets> — UP;
- <http://localhost:9090/alerts> — тревоги;
- <http://localhost:9090/query> — запрос `model_f1_score`.

Без Docker на Linux: установить Prometheus 3.5.0 и promtool в PATH, затем `poetry run bash native.sh`. Нативная проверка запускает сервисы на 127.0.0.1:18000 и :19090, сохраняет JSON и завершает процессы. [Notebook](notebooks/HW4_monitoring.ipynb) только анализирует результаты единого запуска (при желании `poetry install --with notebook` и `poetry run jupyter lab`). Не нужно выполнять эксперимент по ячейкам.

## Ограничения

Небольшой исторический датасет, синтетические сдвиги, отсутствует независимая временная/внешняя проверка и учёт групп семей. Возрастной сдвиг наблюдаем по конструкции, но статистический тест может его пропустить. Нет оценки последствий реальных решений, задержанных меток, real-time serving, автоматического переобучения и уведомлений Alertmanager. Результаты не подходят для реальной системы принятия решений.

[Сценарий защиты и вопросы](docs/DEFENSE.md) • [Паспорт мониторинга](docs/METHODOLOGY.md)
