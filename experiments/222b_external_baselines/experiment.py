import numpy as np
from scipy.stats import ttest_1samp
from sklearn.metrics import roc_auc_score
SEEDS = (42, 2023, 2024, 2025, 3407)
DATASETS = ('Aizu Java', 'BePKT', 'CSEDM S19')
DISPLAY_BASELINES = ('AKT', 'UKT', 'simpleKT', 'IICE-PKT', 'DKT', 'PST', 'Code-DKT', 'SPKT_STRICT_NEXT', 'DKT-P')
EXTERNAL_FAMILY = ('DKT', 'AKT', 'simpleKT', 'UKT', 'DKT-P', 'Code-DKT', 'PST', 'SPKT', 'IICE-PKT', 'LGS_CAUSAL_ADAPTED', 'LGS_NO_GRAPH', 'CODA_HDS_PREFIX')

def load_aligned(paths, target_ids, labels):
    predictions = []
    for path in paths:
        with np.load(path, allow_pickle=False) as z:
            ids = z['interaction_ids']
            assert len(ids) == len(target_ids) == len(np.unique(ids))
            order = np.argsort(ids)
            positions = np.searchsorted(ids[order], target_ids)
            assert np.all(positions < len(ids))
            ix = order[positions]
            assert np.array_equal(ids[ix], target_ids) and np.array_equal(z['labels'][ix], labels)
            p = z['probabilities'][ix].astype(float)
            assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
            predictions.append(p)
    return np.stack(predictions)

def seed_auc(labels, predictions):
    return np.array([roc_auc_score(labels, p) for p in predictions])

def auc_kernel(labels, probabilities, group, n_groups):
    order = np.argsort(probabilities, kind='stable')
    p, y, g = (probabilities[order], labels[order], group[order])
    negatives = np.zeros((len(y), n_groups))
    negatives[np.arange(len(y)), g] = 1 - y
    cumulative = np.vstack([np.zeros((1, n_groups)), negatives.cumsum(axis=0)])
    positive = np.flatnonzero(y)
    left = np.searchsorted(p, p[positive], side='left')
    right = np.searchsorted(p, p[positive], side='right')
    kernel = np.zeros((n_groups, n_groups))
    np.add.at(kernel, g[positive], (cumulative[left] + cumulative[right]) / 2)
    return kernel

def paired_result(labels, a, b, groups, n_groups, rng, reps=5000):
    assert a.shape == b.shape and a.shape[1] == len(labels)
    n_seeds = len(a)
    av, bv = (seed_auc(labels, a), seed_auc(labels, b))
    delta = 100 * (av - bv)
    weights = rng.multinomial(n_groups, np.full(n_groups, 1 / n_groups), size=reps).astype(float)
    seed_weights = rng.multinomial(n_seeds, np.full(n_seeds, 1 / n_seeds), size=reps) / n_seeds
    positives = np.bincount(groups, weights=labels, minlength=n_groups)
    negatives = np.bincount(groups, weights=1 - labels, minlength=n_groups)
    denominator = weights @ positives * (weights @ negatives)
    samples = []
    for pa, pb in zip(a, b):
        ka, kb = (auc_kernel(labels, pa, groups, n_groups), auc_kernel(labels, pb, groups, n_groups))
        with np.errstate(divide='ignore', invalid='ignore'):
            samples.append(100 * (np.sum(weights @ ka * weights, axis=1) / denominator - np.sum(weights @ kb * weights, axis=1) / denominator))
    low, high = np.quantile((np.stack(samples, axis=1) * seed_weights).sum(axis=1)[denominator > 0], [0.025, 0.975])
    p = 1.0 if np.all(delta == 0) else float(ttest_1samp(delta, 0).pvalue)
    return dict(auc_a_pct=100 * av.mean(), auc_b_pct=100 * bv.mean(), delta_auc_pp=delta.mean(), ci95_low_pp=low, ci95_high_pp=high, p_raw=p, seed_pairs=n_seeds, targets=len(labels))

def holm(rows):
    running = 0.0
    for i, row in enumerate(sorted(rows, key=lambda r: r['p_raw'])):
        running = max(running, min(1.0, (len(rows) - i) * row['p_raw']))
        row['p_holm'] = running

def analyze(metadata, prediction_paths):
    external, strict = ([], [])
    for i, dataset in enumerate(DATASETS):
        meta = metadata[dataset]
        ids, y, students = (meta['interaction_ids'], meta['labels'], meta['students'])
        transition = ~meta['within_problem'].astype(bool)
        predictions = {model: load_aligned([paths[s] for s in SEEDS], ids, y) for model, paths in prediction_paths[dataset].items()}
        _, groups = np.unique(students[transition], return_inverse=True)
        n_groups = len(np.unique(students[transition]))
        for model in EXTERNAL_FAMILY:
            result = paired_result(y[transition], predictions['HDS_FIXED_FULL'][:, transition], predictions[model][:, transition], groups, n_groups, np.random.default_rng(20261280 + i))
            external.append(dict(dataset=dataset, model_a='HDS-PKT', model_b=model, scope='First submission after a switch', **result))
        _, all_groups = np.unique(students, return_inverse=True)
        n_all = len(np.unique(students))
        for reference in ('HDS_FIXED_FULL', 'PAPER_FULL'):
            rng = np.random.default_rng(20261407 + i)
            for _ in range(2):
                rng.multinomial(n_all, np.full(n_all, 1 / n_all), size=5000)
                rng.multinomial(5, np.full(5, 0.2), size=5000)
            result = paired_result(y[transition], predictions[reference][:, transition], predictions['SPKT_STRICT_NEXT'][:, transition], all_groups[transition], n_all, rng)
            strict.append(dict(dataset=dataset, model_a=reference, model_b='SPKT_STRICT_NEXT', scope='First submission after a switch', **result))
    assert len(external) == 36 and len(strict) == 6
    holm(external)
    holm(strict)
    rows = [r for r in external if r['model_b'] in DISPLAY_BASELINES]
    for r in strict:
        if r['model_a'] == 'HDS_FIXED_FULL':
            r['model_a'] = 'HDS-PKT'
            r['model_b'] = 'SPKT (pre-submission)'
            rows.append(r)
    return rows
