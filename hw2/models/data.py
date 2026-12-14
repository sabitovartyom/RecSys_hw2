"""Streaming analysis, train-only user sampling and per-user random split."""
import ast
import hashlib
import heapq
import pickle
from collections import Counter

import numpy as np
import pandas as pd


def stable_seed(value, seed=42):
    return int.from_bytes(hashlib.blake2b(f'{seed}:{value}'.encode(), digest_size=8).digest(), 'little')


def scan_data(data_dir, cache_dir, config):
    """Keep testRatings as opaque original strings, never use them for sampling."""
    sample_size = max(2000, config['users'])
    sample_key = stable_seed(tuple(config[k] for k in ['seed', 'min_train', 'min_positive', 'min_negative']) + (sample_size,))
    path = cache_dir.parent / f'raw_sample_{sample_key}.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    users, ratings, items, lengths, sample = 0, Counter(), Counter(), [], []
    for chunk in pd.read_csv(data_dir / 'user_ratings.gz', chunksize=500,
                             usecols=['userId', 'trainRatings', 'testRatings']):
        for row in chunk.itertuples(index=False):
            train = ast.literal_eval(row.trainRatings)
            counts = Counter(train.values())
            users += 1
            ratings.update(counts)
            items.update(train.keys())
            lengths.append(len(train))
            if (len(train) >= config['min_train'] and counts[1] >= config['min_positive']
                    and counts[0] >= config['min_negative']):
                entry = (-stable_seed(row.userId, config['seed']), int(row.userId),
                         train, row.testRatings)
                if len(sample) < sample_size:
                    heapq.heappush(sample, entry)
                elif entry[0] > sample[0][0]:
                    heapq.heapreplace(sample, entry)
        if users % 10000 == 0:
            print(f'Scanned {users:,} users', flush=True)
    sample.sort(reverse=True)
    stats = dict(users=users, train_interactions=sum(ratings.values()), train_items=len(items),
                 rating_counts=dict(ratings), history_lengths=lengths,
                 item_frequencies=list(items.values()))
    result = ([(u, t, test) for _, u, t, test in sample], stats)
    path.write_bytes(pickle.dumps(result))
    return result


def prepare_data(data_dir, cache_dir, config):
    path = cache_dir / 'dataset.pkl'
    if path.exists():
        return pickle.loads(path.read_bytes())
    sample, stats = scan_data(data_dir, cache_dir, config)
    sample = sample[:config['users']]
    stats = dict(stats)
    parts, frequency = [], Counter()
    for user, train, test in sample:
        events = list(train.items())
        rng = np.random.default_rng(stable_seed(user, config['seed']))
        rng.shuffle(events)
        h = int(len(events) * config['history_fraction'])
        a = h + int(len(events) * config['train_fraction'])
        splits = [dict(events[:h]), dict(events[h:a]), dict(events[a:])]
        frequency.update(splits[0].keys())
        parts.append((user, splits, test))
    # Catalog is defined only by history frequency and available metadata.
    pool = set(frequency)
    metadata, meta_rows, missing_title, missing_content = [], 0, 0, 0
    title_lengths, content_lengths = [], []
    for chunk in pd.read_csv(data_dir / 'item_meta.gz', chunksize=1000,
                             usecols=['itemId', 'title', 'content'], dtype={'itemId': str}):
        meta_rows += len(chunk)
        missing_title += int(chunk.title.isna().sum())
        missing_content += int(chunk.content.isna().sum())
        title_lengths.extend(chunk.title.fillna('').str.len().tolist())
        content_lengths.extend(chunk.content.fillna('').str.len().tolist())
        for row in chunk.itertuples(index=False):
            if row.itemId in pool:
                title = '' if pd.isna(row.title) else row.title
                content = '' if pd.isna(row.content) else row.content
                metadata.append((row.itemId, title, content[:1200]))
    metadata.sort(key=lambda r: (-frequency[r[0]], r[0]))
    meta = pd.DataFrame(metadata[:config['catalog_size']], columns=['itemId', 'title', 'content'])
    meta = meta.drop_duplicates('itemId').reset_index(drop=True)
    mapping = {item: i for i, item in enumerate(meta.itemId)}
    histories, attraction, validation, tests, raw_seen, ids = [], [], [], [], [], []
    for user, splits, test in parts:
        ids.append(user)
        raw_seen.append(set().union(*(set(s) for s in splits)))
        for target, split in zip((histories, attraction, validation), splits):
            target.append({mapping[k]: int(v) for k, v in split.items() if k in mapping})
        tests.append(test)  # Original dictionaries are parsed in final evaluation only.
    stats.update(metadata_rows=meta_rows, missing_title=missing_title, missing_content=missing_content,
                 title_lengths=title_lengths, content_lengths=content_lengths,
                 sampled_users=len(ids), sampled_train_interactions=sum(len(s) for _, ss, _ in parts for s in ss),
                 sampled_train_items=len(set().union(*(seen for seen in raw_seen))),
                 catalog_items=len(meta), split_interactions=[sum(map(len, x)) for x in (histories, attraction, validation)])
    result = dict(meta=meta, user_ids=ids, history=histories, attraction=attraction,
                  validation=validation, test_raw=tests, raw_seen=raw_seen, stats=stats)
    path.write_bytes(pickle.dumps(result))
    return result
