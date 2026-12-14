"""Build the readable experiment notebook; execute_notebook.py fills real outputs."""
from pathlib import Path
import nbformat as nbf

ROOT = Path(__file__).resolve().parent
cells = []


def md(text):
    cells.append(nbf.v4.new_markdown_cell(text.strip()))


def code(text):
    cells.append(nbf.v4.new_code_cell(text.strip()))


md('''
# Домашнее задание №2: рекомендательный пайплайн Дзена

**Сабитов Артём Андреевич** · Recommender Systems

Sparse LightGCN с BPR → объединение collaborative и TF-IDF кандидатов через FAISS →
CatBoostClassifier для релевантности → CatBoostRanker с PairLogit для аттрактивности →
персональный CatBoostRanker. Базовый вариант — популярность из истории.

Все таблицы и рисунки ниже получены локально. Полный эксперимент означает запуск
всех этапов на описанной подвыборке, а не обучение на всём архиве.
''')
md('''
## 1. Запуск и параметры

Из корня репозитория: `python hw2/run.py --mode smoke`, затем
`python hw2/run.py --mode full`. Зависимости: `hw2/requirements.txt`,
подготовка данных: `hw2/DATA.md`. Для повторного обучения после изменения параметров
добавьте `--refresh`. Исходные данные находятся в `../data/` относительно этого ноутбука.

Здесь `MODE='full'`; для быстрой проверки замените на `smoke`.
Seed зафиксирован; кеш каждого режима хранится отдельно. При первом запуске нужны
бесплатные веса MiniLM; дальше интернет не требуется. На GPU выполняются LightGCN
и MiniLM, на CPU — FAISS и CatBoost. Матрицы user–item и item–item в плотном виде
не строятся: граф и TF-IDF разреженные, сходства вычисляются только для нужных пар.
''')
code('''
import os, json, pickle
from pathlib import Path
ROOT = Path.cwd()
if not (ROOT / 'configs').exists():
    ROOT = ROOT / 'hw2'
os.chdir(ROOT)
os.environ['HF_HOME'] = str(ROOT / 'cache' / 'huggingface')
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
os.environ['MPLCONFIGDIR'] = '/tmp/recsys-matplotlib'
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown
from models.data import prepare_data
from pipeline import run
MODE = 'full'
config = json.loads((ROOT / 'configs' / f'{MODE}.json').read_text())
np.random.seed(config['seed'])
figures = ROOT / 'results' / MODE / 'figures'
figures.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({'figure.figsize': (10, 4), 'axes.grid': True, 'grid.alpha': .2})
pd.set_option('display.max_colwidth', 90)
display(pd.Series(config, name='value').to_frame())
''')
md('''
## 2. Загрузка и анализ данных

CSV читается частями. В `trainRatings` и `testRatings` находятся словари
`itemId → 0/1`, метаданные содержат `title` и `content`. Безымянный индекс CSV
не является признаком. Временных меток нет. `item_counts.csv` не используем:
без знания его происхождения нельзя гарантировать отсутствие тестовых данных.

Ниже — статистика **всех trainRatings**, затем отбор и каталог эксперимента.
Тестовые словари на этом этапе сохраняются как исходные строки; их значения
не участвуют в отборе пользователей, каталога, признаков или параметров моделей.
''')
code('''
cache = ROOT / 'cache' / MODE
cache.mkdir(parents=True, exist_ok=True)
data = prepare_data(ROOT.parent / 'data', cache, config)
stats = data['stats']
file_table = pd.DataFrame([
    {'file': p.name, 'compressed_MiB': round(p.stat().st_size / 2**20, 2)}
    for p in (ROOT.parent / 'data').iterdir() if p.is_file()
])
display(file_table)
display(pd.DataFrame([
    {'stage': 'Весь архив (train)', 'users': stats['users'], 'items': stats['train_items'],
     'interactions': stats['train_interactions']},
    {'stage': 'Отобранные пользователи, до каталога', 'users': stats['sampled_users'],
     'items': stats['sampled_train_items'], 'interactions': stats['sampled_train_interactions']},
    {'stage': 'После ограничения каталога', 'users': len(data['history']),
     'items': len(data['meta']), 'interactions': sum(stats['split_interactions'])}
]))
display(pd.Series({k: stats[k] for k in ['metadata_rows', 'missing_title', 'missing_content']},
                  name='metadata').to_frame())
display(data['meta'][['itemId', 'title']].head())
''')
code('''
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
counts = {str(k): v for k, v in stats['rating_counts'].items()}
ax[0].bar(counts.keys(), counts.values(), color=['#6c87a1', '#dc9458'])
ax[0].set(title='Оценки в trainRatings', xlabel='Оценка', ylabel='Число взаимодействий')
ax[1].hist(stats['history_lengths'], bins=np.geomspace(min(stats['history_lengths']), max(stats['history_lengths']) + 1, 45))
ax[1].set(xscale='log', title='Длины обучающих историй', xlabel='Взаимодействия', ylabel='Пользователи')
frequency = np.sort(stats['item_frequencies'])[::-1]
ax[2].plot(np.arange(1, len(frequency) + 1), frequency)
ax[2].set(xscale='log', yscale='log', title='Популярность объектов в train', xlabel='Ранг объекта', ylabel='Число наблюдений')
plt.tight_layout()
plt.savefig(figures / 'eda.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
display(pd.DataFrame({'history_length': pd.Series(stats['history_lengths']).describe(),
                      'item_frequency': pd.Series(stats['item_frequencies']).describe()}))
''')
md('''
## 3. Протокол без утечки

1. Пользователь должен иметь в train не менее 40 оценок, 10 единиц и 10 нулей.
   Выбираем минимальные BLAKE2b-хеши `42:userId`: 2 000 пользователей в full,
   первые 120 из них в smoke. Отбор полностью независим от testRatings.
2. С отдельным seed для каждого пользователя перемешиваем его train-взаимодействия:
   H — 60% для графа, популярности и признаков; A — 20% для аттрактивности;
   V — оставшиеся 20% для оценки аттрактивности и обучения последнего ранкера.
3. Доступный каталог — до 15 000 наиболее частых объектов **H** с метаданными.
   Ограничение основано только на H и уменьшает локальные затраты на текстовый энкодер.
4. Опорные объекты — фиксированная случайная подвыборка положительных H
   (до 8 на пользователя в full). Профиль пользователя — среднее MiniLM всех положительных H.
5. Для V исключаем просмотренное H∪A. Для финального теста исключаем весь исходный train.
   Опорные объекты и модели к моменту теста уже зафиксированы.
6. Все шесть методов оцениваем на одних пользователях с хотя бы одной допустимой
   положительной тестовой целью. Непопавшие в кандидаты **допустимые** цели
   остаются в знаменателях Recall и IDCG. Пустая выдача даёт ноль.
   Цели вне доступного каталога и уже просмотренные исключаются с отдельным учётом.

Релевантность проверяется на независимых по **опорному объекту** парах.
Порог фильтра выбирается по F1 только на валидационной части авторазметки.
Последний ранкер обучается на наблюдённых V-кандидатах: 80% пользователей для fit,
20% для early stopping. Неоценённые пользователем объекты не считаются отрицательными
при обучении CatBoost. V не является независимым тестом финального ранкера.
''')
code('''
split_table = []
for name in ['history', 'attraction', 'validation']:
    split = data[name]
    split_table.append({'split': name, 'users': len(split), 'interactions': sum(map(len, split)),
                        'positive': sum(sum(y == 1 for y in h.values()) for h in split),
                        'items': len(set().union(*(set(h) for h in split)))})
display(pd.DataFrame(split_table))
assert all(not (set(h) & set(a) or set(h) & set(v) or set(a) & set(v))
           for h, a, v in zip(data['history'], data['attraction'], data['validation']))
print('H, A и V не пересекаются по взаимодействиям внутри пользователя.')
''')
md('''
## 4. Обучение и построение i2i

LightGCN самостоятельно реализован в `models/lightgcn.py`: симметричный
нормированный COO-граф по единицам H, два шага `torch.sparse.mm`, усреднение
слоёв и BPR: `softplus(−u·(i⁺−i⁻))` с L2-регуляризацией исходных эмбеддингов.
Половина отрицательных примеров — известные нули H, половина — случайные объекты,
не являющиеся известными единицами H. A, V и тест не входят в граф.

Из item embeddings через FAISS HNSW получаем collaborative соседей по cosine.
Для контента используем TF-IDF (title дважды + первые 1 200 символов content),
SVD и FAISS для короткого списка; затем сортируем этот список по **точному
разреженному TF-IDF cosine**. Это приближённый поиск, точность ANN отдельно
не измеряется. Источники объединяем по паре anchor–item без дубликатов,
сохраняем флаги, ранги и сходства. Исходный порядок — reciprocal rank fusion.

У всех вариантов один лимит пользовательских кандидатов M. После фильтрации
заново выбираем top-M по тому же retrieval score. Варианты с relevance,
attractiveness и final ranking переставляют **один и тот же** отфильтрованный
набор top-M, без дополнения популярными объектами.
''')
code('''
results = run(MODE)
summary = json.loads((results / 'summary.json').read_text())
display(pd.Series(summary['hardware'], name='actual_run').to_frame())
print(f"Время основного пайплайна: {summary['seconds']:.1f} с (первый streaming-анализ выполнен отдельно).")
loss = pd.read_csv(results / 'bpr_loss.csv')
ax = loss.plot(x='epoch', y=['bpr', 'loss'], title='Реальный ход обучения LightGCN', ylabel='Loss')
plt.savefig(figures / 'lightgcn_loss.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
''')
md('''
## 5. Оценка релевантности

Авторазметка: пара связана, если TF-IDF cosine ≥ 0.08 **и** cosine
нормированных multilingual MiniLM embeddings ≥ 0.55. Это операционное
определение слабой релевантности, не экспертная разметка. Минимальный encoder
обрабатывает до 128 токенов, ревизия весов фиксирована в конфигурации.

Основной CatBoostClassifier использует collaborative cosine, популярность,
сглаженную долю положительных оценок и различия длин текстов. Он **не получает**
ни два cosine из правила, ни их ранги. Разбиение размеченных пар 60/20/20
делается по хешу anchor, ограничиваем выборку 150 000 парами.
Для контроля отдельно обучен вариант с обоими teacher-признаками;
он не используется дальше. Высокое качество этого варианта показывает согласие
с правилом, само по себе не доказывая полезность фильтра для пользователей.
''')
code('''
relevance = pd.read_csv(results / 'relevance_metrics.csv')
display(relevance.round(4))
lengths = pd.read_csv(results / 'i2i_lengths.csv')
display(lengths[['before', 'after']].agg(['mean', 'median', 'min', 'max']).round(2))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
ax[0].hist([lengths.before, lengths.after], bins=25, label=['До фильтра', 'После фильтра'])
ax[0].set(title='Длины i2i-списков, включая пустые', xlabel='Кандидаты', ylabel='Опорные объекты')
ax[0].legend()
teacher_free = relevance.iloc[0]
ax[1].bar(['До фильтра', 'После фильтра'], [teacher_free.related_before, teacher_free.related_after])
ax[1].set(title='Доля связанных пар: отложенные anchor', ylabel='Доля по авторазметке', ylim=(0, 1))
plt.tight_layout()
plt.savefig(figures / 'relevance.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
''')
code('''
candidate_recall = pd.read_csv(results / 'candidate_recall.csv')
M = config['candidate_limit']
display(pd.DataFrame({
    'stage': ['До фильтра', 'После фильтра'],
    f'Recall@{M}': [candidate_recall.recall_before.mean(), candidate_recall.recall_after.mean()],
    'mean_candidates': [candidate_recall.candidates_before.mean(), candidate_recall.candidates_after.mean()],
    'users': [len(candidate_recall)] * 2
}).round(5))
print('Recall рассчитан на финальном тесте после фиксации всех моделей. Лимит M одинаков.')
examples = pd.read_csv(results / 'relevance_examples.csv')
for decision in ['discarded', 'retained']:
    display(examples.loc[examples.decision == decision,
        ['decision', 'anchor_title', 'candidate_title', 'lexical_cosine', 'semantic_cosine', 'relevance']].head(4))
''')
md('''
## 6. Оценка аттрактивности

Из A берём до 8 положительных и 24 отрицательных наблюдений пользователя,
сопоставляем их с его опорными объектами H. Для каждой группы user–anchor
явно передаём CatBoost пары: winner имеет оценку 1, loser — 0;
до 6 случайных losers на каждый winner. Группы без обоих классов не дают пар.
Для обучения используем эти наблюдения, в том числе не попавшие в i2i-списки,
чтобы не ограничивать обучение только редкими пересечениями с retrieval.
Тестовые и неоценённые объекты в качестве нулей не используются.

CatBoostRanker с **PairLogit** получает признаки пары, прогноз релевантности,
флаги источников и пользовательские признаки LightGCN/MiniLM. Прямые текстовые
сходства здесь допустимы: цель — наблюдённая оценка A, а не правило авторазметки.

На V сравниваем порядок по релевантности и аттрактивности на **одних и тех же
наблюдённых парах после фильтра** внутри user–anchor. `NDCG10_conditional`
использует IDCG этих пар; отдельно показаны группы с обоими классами, где
порядок действительно различим. `NDCG10_all_targets` сортирует весь список
данного anchor и использует все допустимые единицы V в IDCG, включая
не найденные кандидаты. Группы, где не найдено ни одной цели, дают ноль;
в среднем учитываются все группы с допустимыми V-целями. Условную метрику нельзя сравнивать напрямую с финальным NDCG.
''')
code('''
display(pd.read_csv(results / 'attractiveness_training.csv', index_col=0))
attractiveness = pd.read_csv(results / 'attractiveness_metrics.csv')
display(attractiveness.round(5))
example_pairs = pd.read_csv(results / 'attractiveness_examples.csv')
if not example_pairs.empty:
    grouped = example_pairs.groupby(['user', 'anchor'])
    chosen = None
    for key, group in grouped:
        before = group.sort_values(['relevance', 'item'], ascending=[False, True]).item.tolist()
        after = group.sort_values(['attractiveness', 'item'], ascending=[False, True]).item.tolist()
        if before != after:
            chosen = group.copy()
            break
    if chosen is None:
        chosen = next(iter(grouped))[1].copy()
    chosen['title'] = data['meta'].title.iloc[chosen.item].to_numpy()
    print('Одна и та же группа user–anchor:')
    for order in ['relevance', 'attractiveness']:
        display(chosen.sort_values([order, 'item'], ascending=[False, True])[
            ['user', 'anchor', 'item', 'title', 'label', 'relevance', 'attractiveness']].head(10))
fig, ax = plt.subplots(1, 2, figsize=(12, 4))
for panel, metric in zip(ax, ['NDCG10_mixed_groups', 'NDCG10_all_targets']):
    panel.bar(attractiveness.order, attractiveness[metric])
    panel.set(title=metric, ylabel='NDCG@10', ylim=(0, max(.01, attractiveness[metric].max() * 1.2)))
plt.tight_layout()
plt.savefig(figures / 'attractiveness.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
''')
md('''
## 7. Финальное персональное ранжирование и тест

По отфильтрованным i2i-спискам собираем кандидатов пользователя, объединяя
повторы по item. Признаки: максимальные и средние relevance/attractiveness,
число опорных объектов, флаги источников, популярность, CTR из H,
LightGCN user–item score, близость item к текстовому профилю и длина истории.
Последний **CatBoostRanker (YetiRank)** обучается на наблюдённых оценках V.

Recall@10 — доля найденных допустимых единиц теста; NDCG@10 учитывает
позиции попаданий. Бинарный IDCG определяется **всеми допустимыми** единицами,
не только попавшими в список. По пользователям берём macro-average.
`Recall10_all_original_targets` дополнительно сохраняет в знаменателе все
исходные единицы теста, включая недоступные в каталоге, на том же наборе пользователей.
Это показывает влияние ограничения каталога. Тестовые оценки нужны только для
метрик и отмеченных тестовых попаданий в примерах, после заморозки моделей.
''')
code('''
audit = json.loads((results / 'test_audit.json').read_text())
display(pd.Series(audit, name='count').to_frame())
print(f"Доля сохранённых допустимых тестовых целей: {audit['eligible_targets'] / audit['original_test_positive']:.2%}")
print('Строк обучения финального ранкера:', summary['final_training_rows'],
      '; пользователей с наблюдёнными V-кандидатами:', summary['final_training_users'])
final = pd.read_csv(results / 'final_metrics.csv')
display(final.round(6))
fig, ax = plt.subplots(1, 2, figsize=(15, 5))
short = ['Popularity', 'I2I raw', 'I2I filter', 'Relevance', 'Attractiveness', 'Personal']
for panel, metric in zip(ax, ['Recall10', 'NDCG10']):
    panel.barh(short, final[metric], color=['#a2acb8'] + ['#668eae'] * 4 + ['#d8915b'])
    panel.invert_yaxis()
    panel.set(title=metric + ' · исходный тест', xlabel=metric)
plt.tight_layout()
plt.savefig(figures / 'final_metrics.png', dpi=150, bbox_inches='tight')
plt.show(block=False)
bootstrap = pd.read_csv(results / 'bootstrap_vs_popularity.csv')
display(bootstrap.round(6))
print('Парный bootstrap, 1000 повторов; интервалы разности с Popularity, без поправки на множественные сравнения.')
''')
code('''
# Проверка фактически сохранённых выдач: единый набор пользователей и отсутствие просмотренного.
predictions = pd.read_json(results / 'recommendations.jsonl', lines=True)
sets = predictions.groupby('variant').user.apply(set)
assert all(users == sets.iloc[0] for users in sets)
for row in predictions.itertuples(index=False):
    seen = set().union(*(set(data[part][row.user]) for part in ['history', 'attraction', 'validation']))
    assert not (set(row.items) & seen)
    assert len(row.items) == len(set(row.items))
print('Все 6 вариантов: одни пользователи; просмотренных объектов и дубликатов в выдачах нет.')
personal_examples = pd.read_csv(results / 'personal_examples.csv')
personal_examples['title'] = data['meta'].title.iloc[personal_examples.item].to_numpy()
display(personal_examples[['user', 'title', 'relevance', 'attractiveness', 'personal', 'test_positive']].head(10))
''')
md('''
## 8. Выводы по выполненным вычислениям

Текст ниже формируется из сохранённых чисел, а не из ожидаемого поведения моделей.
''')
code('''
by_name = final.set_index('variant')
raw, filtered = by_name.iloc[1], by_name.iloc[2]
base, last = by_name.iloc[0], by_name.iloc[-1]
best = final.loc[final.NDCG10.idxmax()]
rel = relevance.iloc[0]
attr_by = attractiveness.set_index('order')
attr_delta = attr_by.loc['attractiveness', 'NDCG10_mixed_groups'] - attr_by.loc['relevance', 'NDCG10_mixed_groups']
filter_delta = filtered.NDCG10 - raw.NDCG10
conclusions = f"""
* **Масштаб.** {stats['sampled_users']:,} пользователей, {len(data['meta']):,} объектов;
  тест оценивается на {audit['sampled_users'] - audit['users_without_eligible_target']:,} пользователях.
  Исключено {audit['excluded_targets_outside_catalog']:,} положительных целей вне каталога
  и {audit['excluded_targets_seen']:,} уже просмотренных целей.
* **Релевантность.** На отложенных anchor доля связанных пар изменилась с
  {rel.related_before:.3f} до {rel.related_after:.3f}; сохранено {rel.retained_fraction:.1%} пар.
  Средняя длина i2i: {lengths.before.mean():.1f} → {lengths.after.mean():.1f}.
  Это согласие со слабой разметкой; оно не заменяет проверку по пользовательским оценкам.
* **Полнота кандидатов.** При M={M} Recall@M: {candidate_recall.recall_before.mean():.4f} →
  {candidate_recall.recall_after.mean():.4f}. Отсечение может потерять полезные пользователю
  объекты, даже если связанные по авторазметке пары становятся чаще.
* **Аттрактивность.** Разность NDCG@10 на V-группах с обоими классами
  (attractiveness − relevance) = {attr_delta:+.4f}. Это отдельный эксперимент
  на одинаковых парах; он не является итоговой пользовательской метрикой.
* **Фильтр в выдаче.** Разность тестового NDCG@10 (filtered − raw) = {filter_delta:+.5f}.
* **Итог.** Лучший по среднему NDCG@10 вариант — **{best['variant']}**:
  Recall@10={best.Recall10:.5f}, NDCG@10={best.NDCG10:.5f}.
  Популярность: {base.Recall10:.5f}/{base.NDCG10:.5f};
  финальный ранкер: {last.Recall10:.5f}/{last.NDCG10:.5f} (Recall/NDCG).
  Разность финального NDCG с популярностью = {last.NDCG10 - base.NDCG10:+.5f}.
"""
display(Markdown(conclusions))
if last.NDCG10 <= base.NDCG10:
    display(Markdown('Персональный финальный ранкер **не превзошёл популярность** по среднему NDCG в этом запуске. '
        'Усложнение пайплайна само по себе не обеспечило улучшение. Среди ограничений — обучение на '
        'подвыборке, мало размеченных наблюдений среди кандидатов V и несовпадение слабой текстовой '
        'релевантности с пользовательским интересом. Их причинный вклад здесь не измерен.'))
else:
    display(Markdown('Финальный ранкер превзошёл популярность по среднему NDCG в этом запуске. '
        'Размер и устойчивость разницы нужно оценивать с учётом bootstrap-интервала выше.'))
interval = bootstrap.loc[(bootstrap.variant == by_name.index[-1]) & (bootstrap.metric == 'ndcg10')].iloc[0]
if interval.ci_low <= 0 <= interval.ci_high:
    display(Markdown(f'95% bootstrap-интервал разницы финального NDCG с популярностью: '
        f'[{interval.ci_low:+.5f}, {interval.ci_high:+.5f}]. Он включает ноль, поэтому устойчивое улучшение не подтверждено.'))
''')
md('''
Ограничения интерпретации: воспроизводимая подвыборка пользователей и усечённый каталог;
небольшое число положительных отложенных наблюдений в некоторых user–anchor группах;
автоматическая текстовая релевантность без экспертной проверки; приблизительный FAISS-поиск;
один seed эксперимента. Оценки не являются причинным эффектом рекомендаций и не заменяют A/B-тест.
Bootstrap отражает разброс по пользователям данной подвыборки, а не по переобучениям моделей.

Возможные следующие эксперименты: увеличить покрытие каталога и число опорных объектов,
проверить на V число соседей и порог фильтра, собрать ручную контрольную выборку релевантности.
Эти эксперименты здесь не выполнялись; результаты финального теста для подбора параметров
не использовались. Популярность остаётся обязательной точкой сравнения.
''')

notebook = nbf.v4.new_notebook(cells=cells, metadata={
    'kernelspec': {'display_name': 'Python (torch_env)', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python', 'version': '3.12.3'}
})
nbf.write(notebook, ROOT / 'experiments.ipynb')
print(f'Created {len(cells)} cells')
