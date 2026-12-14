# Recommender Systems — домашнее задание №2

**ФИО: Сабитов Артём Андреевич.**

Работа находится в [hw2/](hw2/): основной файл —
[experiments.ipynb](hw2/experiments.ipynb), подготовка данных и запуск описаны
в [DATA.md](hw2/DATA.md). Пайплайн: sparse LightGCN (BPR), TF-IDF и FAISS,
авторазметка multilingual MiniLM, CatBoost для релевантности,
аттрактивности (PairLogit) и персонального ранжирования.

Из этой директории:

```bash
source ~/torch_env/bin/activate
python hw2/run.py --mode smoke
python hw2/run.py --mode full
```

Данные, веса и промежуточные файлы исключены из Git.

Репозиторий: [sabitovartyom/RecSys_hw2](https://github.com/sabitovartyom/RecSys_hw2).
