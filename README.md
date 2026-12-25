# Мониторинг модели машинного обучения

Практическое задание № 4 по MLOps, УрФУ. Цель работы — проверить, как изменение распределения данных влияет на качество модели классификации, и настроить мониторинг с помощью Evidently и Prometheus.

## 1. Данные и модель

Используется датасет [Titanic](https://www.kaggle.com/competitions/titanic) (891 наблюдение). Целевая переменная — факт выживания пассажира (survived).

- Модель: CatBoostClassifier.
- Признаки: класс билета, пол, возраст, количество родственников на борту, стоимость билета и порт посадки.
- Разбиение данных: обучение — 445 наблюдений, контрольная выборка (reference) — 178, данные для формирования текущих выборок — 268.
- Модель обучается один раз, с фиксированным seed = 42. Во всех сценариях используется одна и та же модель.

Для эксперимента сформированы четыре текущие выборки по 150 наблюдений:

| Сценарий | Изменение |
|---|---|
| Baseline | Без искусственного сдвига, доля выживших 30% |
| Age drift | Возраст увеличен на 5 лет |
| Target drift | Доля выживших снижена до 10% |
| Combined drift | Оба изменения одновременно |

Возрастной сдвиг применяется к тем же записям. Для изменения доли классов производится отбор наблюдений, исходные метки не меняются.

```mermaid
flowchart LR
  A[Titanic] --> B[Разбиение данных]
  B --> C[Обучение CatBoost]
  B --> D[Четыре сценария]
  C --> E[Предсказания]
  D --> E
  E --> F[Метрики и Evidently]
  F --> G[Экспортер]
  G --> H[Prometheus]
```

## 2. Оценка качества модели

| Выборка | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Reference | 0,8764 | 0,8966 | 0,7647 | 0,8254 | 0,9092 |
| Baseline | 0,8400 | 0,8000 | 0,6222 | 0,7000 | 0,8215 |
| Age drift | 0,8400 | 0,8000 | 0,6222 | 0,7000 | 0,8255 |
| Target drift | 0,8800 | 0,4286 | 0,6000 | 0,5000 | 0,8153 |
| Combined drift | 0,8867 | 0,4545 | 0,6667 | 0,5405 | 0,8217 |

![Качество модели](reports/figures/quality.png)

При изменении доли классов Accuracy увеличивается, тогда как F1 снижается с 0,70 до 0,50. Это связано с преобладанием отрицательного класса. F1 учитывает одновременно Precision и Recall положительного класса, поэтому в данной работе используется как основная метрика для мониторинга.

[Полная таблица метрик](reports/metrics/quality.csv)

## 3. Мониторинг сдвига данных

Для сравнения распределений с reference используется Evidently. Для каждого сценария сформирован отдельный отчёт.

![Распределения возраста и целевого класса](reports/figures/drift.png)

| Сценарий | Обнаружено сигналов из 10 | Отчёт |
|---|---:|---|
| Baseline | 0 | [HTML](reports/evidently/baseline.html) |
| Age drift | 0 | [HTML](reports/evidently/age_drift.html) |
| Target drift | 5 | [HTML](reports/evidently/target_drift.html) |
| Combined drift | 6 | [HTML](reports/evidently/combined_drift.html) |

Отдельный возрастной сдвиг не достиг статистической значимости относительно reference (p = 0,137), хотя изменение возраста действительно внесено. При изменении доли классов обнаружено больше сигналов. Список включает признаки, метки и предсказания.

HTML-отчёты можно скачать и открыть в браузере.

## 4. Оценка fairness

Метрики рассчитываются отдельно для мужчин и женщин. Для сравнения групп используются:

- DI — отношение меньшей доли положительных прогнозов к большей;
- DPD — разность долей положительных прогнозов;
- EOD — разность Recall.

DPD и EOD рассчитываются как разность показателей женщин и мужчин.

| Выборка | DI | DPD | EOD |
|---|---:|---:|---:|
| Reference | 0,0752 | 0,7487 | 0,5499 |
| Baseline | 0,0122 | 0,7633 | 0,8750 |
| Age drift | 0,0122 | 0,7633 | 0,8750 |
| Target drift | 0,0274 | 0,5961 | 0,8182 |
| Combined drift | 0,0411 | 0,5877 | 0,5682 |

![Метрики fairness по группам](reports/figures/fairness.png)

Модель показывает разные результаты для двух групп. При интерпретации необходимо учитывать исторический характер данных и небольшое число наблюдений в отдельных группах.

[Групповые метрики](reports/metrics/fairness_groups.csv)

## 5. Prometheus и Docker

Экспортер передаёт рассчитанные значения F1 из файла `monitoring.json` в Prometheus. Настроено правило `LowModelF1`: если F1 ниже 0,65 в течение 15 секунд, срабатывает алерт. Порог выбран на 0,05 ниже F1 чистой текущей выборки.

| Сценарий | F1 | Алерт |
|---|---:|---|
| Baseline | 0,7000 | Нет |
| Age drift | 0,7000 | Нет |
| Target drift | 0,5000 | Да |
| Combined drift | 0,5405 | Да |

Работа экспортера, правила алерта и запуск обоих контейнеров проверены. [GitHub Actions](https://github.com/alice1702-wq/HW4_ML-Monitoring/actions/runs/51788330056) успешно выполнил обучение, три автотеста, сборку Docker Compose и проверку правил Prometheus.

[Результаты проверки Prometheus](reports/metrics/prometheus_evidence.json) · [Проверка правил](reports/metrics/promtool.log)

## 6. Воспроизведение

Для запуска необходимы Python 3.12, Poetry 2.2.1 и Docker с Compose v2.

```powershell
git clone https://github.com/alice1702-wq/HW4_ML-Monitoring.git
cd HW4_ML-Monitoring
py -3.12 -m pip install poetry==2.2.1
poetry install
poetry run python run.py
poetry run pytest -q
docker compose up --build -d
poetry run python verify.py
```

Для Linux/macOS вместо `py -3.12` используется `python3.12`. Исходный CSV не входит в репозиторий: при первом запуске данные загружаются из [закреплённой версии копии Titanic](https://github.com/gradio-app/hub-titanic/blob/b2159830d88e2e36daa5e2792f3382293e51b3b6/train.csv), либо можно указать собственный файл через `--data path/to/train.csv`.

После запуска контейнеров доступны:

- [Метрики экспортера](http://localhost:8000/metrics)
- [Prometheus Targets](http://localhost:9090/targets)
- [Prometheus Alerts](http://localhost:9090/alerts)

Проверка конфигурации и правил Prometheus:

```bash
docker compose exec prometheus promtool check config /etc/prometheus/prometheus.yml
docker compose exec -w /etc/prometheus prometheus promtool test rules rules_test.yml
```

Для остановки контейнеров:

```bash
docker compose down
```

Основные файлы: [run.py](run.py), [data.py](src/data.py), [exporter.py](exporter.py), [rules.yml](rules.yml), [тесты](tests/test_monitoring.py). [Ноутбук](notebooks/HW4_monitoring.ipynb) содержит анализ результатов.

## Выводы

Изменение доли классов привело к снижению F1, несмотря на рост Accuracy. Prometheus обнаружил оба сценария с F1 ниже установленного порога. Сдвиг распределений и качество модели следует анализировать отдельно.

Эксперимент проведён на небольшом историческом датасете с искусственными сдвигами. Результаты не следует переносить на реальную систему принятия решений.

[Дополнительные методологические пояснения](docs/METHODOLOGY.md)
