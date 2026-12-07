# Как повторить эксперименты

Python 3.11. Обучение и основные замеры запускал на MPS.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python setup.py
python run.py --split validation
python scripts/prepare_extra_test.py
python scripts/replay_experiments.py --part all
python experiment_table.py
```

Настройки лежат в [config.json](experiments/config.json), состав выборок в `manifests`, результаты в CSV в `experiments`. `requirements-local.lock.txt` сохраняет точные версии всего моего окружения.

`setup.py` скачивает веса и данные, `run.py` удаляет слои, `train.py` дообучает модели, `extra.py` проверяет int8 и усечение энкодера. `experiment_table.py` пересчитывает таблицы после запусков.

Аудио, веса, адаптеры и промежуточные файлы создаются при запуске и исключены из Git.
