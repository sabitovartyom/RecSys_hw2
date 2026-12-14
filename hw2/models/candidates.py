"""Sparse TF-IDF and FAISS retrieval; no dense item-item matrices."""
import gc

import faiss
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize


def text_features(meta, config, cache, device):
    import joblib
    tf_path = cache / 'tfidf.joblib'
    texts = (meta.title + ' ' + meta.title + ' ' + meta.content).tolist()
    if tf_path.exists():
        vectorizer, tfidf, reduced = joblib.load(tf_path)
    else:
        vectorizer = TfidfVectorizer(max_features=config['tfidf_features'], min_df=2,
                                    sublinear_tf=True, dtype=np.float32)
        tfidf = vectorizer.fit_transform(texts)
        svd = TruncatedSVD(n_components=config['svd_dim'], random_state=config['seed'])
        reduced = normalize(svd.fit_transform(tfidf)).astype('float32')
        joblib.dump((vectorizer, tfidf, reduced), tf_path)
    path = cache / 'minilm.npy'
    if path.exists():
        semantic = np.load(path)
    else:
        model = SentenceTransformer(config['text_model'], revision=config['text_revision'], device=device)
        model.max_seq_length = config['text_max_length']
        semantic = model.encode(texts, batch_size=config['text_batch'], show_progress_bar=True,
                                normalize_embeddings=True, convert_to_numpy=True)
        np.save(path, semantic)
        del model
        gc.collect()
        if device == 'cuda':
            torch.cuda.empty_cache()
    return tfidf, reduced, semantic


def faiss_neighbors(embeddings, count):
    vectors = np.ascontiguousarray(normalize(embeddings), dtype='float32')
    # HNSW stores vectors + a sparse search graph, never a full similarity matrix.
    index = faiss.IndexHNSWFlat(vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 100
    index.hnsw.efSearch = max(100, count * 2)
    faiss.omp_set_num_threads(1)  # reproducible index construction
    index.add(vectors)
    scores, ids = index.search(vectors, min(count + 1, len(vectors)))
    return scores, ids


def build_i2i(item_embeddings, tfidf, reduced, semantic, data, config, cache):
    path = cache / 'i2i.pkl'
    if path.exists():
        return pd.read_pickle(path)
    k = config['neighbors']
    _, collab = faiss_neighbors(item_embeddings, k)
    _, content = faiss_neighbors(reduced, k * 4)
    rows = []
    for anchor in range(len(item_embeddings)):
        cf = [int(i) for i in collab[anchor] if i != anchor][:k]
        shortlist = content[anchor][content[anchor] != anchor]
        # Rerank SVD/FAISS shortlist using exact sparse TF-IDF cosine.
        sims = np.asarray((tfidf[shortlist] @ tfidf[anchor].T).toarray()).ravel()
        cb = shortlist[np.argsort(-sims, kind='stable')[:k]].tolist()
        cf_ranks, cb_ranks = {i: r + 1 for r, i in enumerate(cf)}, {i: r + 1 for r, i in enumerate(cb)}
        for item in sorted(set(cf) | set(cb)):
            rows.append((anchor, item, int(item in cf_ranks), int(item in cb_ranks),
                         cf_ranks.get(item, k + 1), cb_ranks.get(item, k + 1)))
    frame = pd.DataFrame(rows, columns=['anchor', 'item', 'source_cf', 'source_content', 'cf_rank', 'content_rank'])
    for col in frame:
        frame[col] = frame[col].astype('int32')
    del rows
    frame = describe_pairs(frame, item_embeddings, tfidf, semantic, data, config)
    frame.to_pickle(path)
    return frame


def describe_pairs(frame, item_embeddings, tfidf, semantic, data, config):
    norm_items = normalize(item_embeddings)
    a, b = frame.anchor.to_numpy(), frame.item.to_numpy()
    cf = np.empty(len(frame), 'float32')
    for start in range(0, len(frame), 4000):
        sl = slice(start, start + 4000)
        cf[sl] = np.einsum('ij,ij->i', norm_items[a[sl]], norm_items[b[sl]])
    frame['cf_cosine'] = cf
    lexical, sem = np.empty(len(frame), 'float32'), np.empty(len(frame), 'float32')
    for start in range(0, len(frame), 4000):
        sl = slice(start, start + 4000)
        lexical[sl] = np.asarray(tfidf[a[sl]].multiply(tfidf[b[sl]]).sum(1)).ravel()
        sem[sl] = np.einsum('ij,ij->i', semantic[a[sl]], semantic[b[sl]])
    frame['lexical_cosine'], frame['semantic_cosine'] = lexical, sem
    frame['auto_label'] = ((lexical >= config['relevance_lexical'])
                           & (sem >= config['relevance_semantic'])).astype('int8')
    positives = np.zeros(len(item_embeddings), dtype='float32')
    exposures = np.zeros_like(positives)
    for h in data['history']:
        for i, y in h.items():
            exposures[i] += 1
            positives[i] += y == 1
    frame['anchor_pop'] = np.log1p(positives[a])
    frame['item_pop'] = np.log1p(positives[b])
    frame['item_ctr'] = (positives[b] + 1) / (exposures[b] + 5)
    lengths = data['meta'].title.str.len().to_numpy()
    frame['title_length_diff'] = np.abs(lengths[a] - lengths[b]).astype('float32')
    lengths = data['meta'].content.str.len().to_numpy()
    frame['content_length_diff'] = np.abs(lengths[a] - lengths[b]).astype('float32')
    # Reciprocal rank fusion gives an unsupervised order before relevance filtering.
    frame['retrieval'] = frame.source_cf / (60 + frame.cf_rank) + frame.source_content / (60 + frame.content_rank)
    for col in frame.select_dtypes('float64'):
        frame[col] = frame[col].astype('float32')
    return frame
