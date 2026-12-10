import numpy as np
from sklearn.metrics import roc_auc_score
SEEDS = (42, 2023, 2024, 2025, 3407)

def transition_targets(chunks):
    targets, lengths = ([], [])
    for chunk in chunks:
        run = 1
        for t in range(1, len(chunk)):
            changed = chunk[t]['question_id'] != chunk[t - 1]['question_id']
            targets.append(chunk[t])
            lengths.append(run if changed else 0)
            run = 1 if changed else run + 1
    return dict(interaction_ids=np.array([r['interaction_id'] for r in targets]), labels=np.array([r['label'] for r in targets]), students=np.array([r['student'] for r in targets]), previous_episode_length=np.array(lengths))

def analyze(chunks_by_dataset, prediction_paths):
    rows = []
    for dataset, chunks in chunks_by_dataset.items():
        meta = transition_targets(chunks)
        ids, y, students, lengths = [meta[k] for k in ('interaction_ids', 'labels', 'students', 'previous_episode_length')]
        predictions = []
        for seed in SEEDS:
            with np.load(prediction_paths[dataset][seed], allow_pickle=False) as z:
                observed = z['interaction_ids']
                assert len(observed) == len(ids) == len(np.unique(observed))
                order = np.argsort(observed)
                positions = np.searchsorted(observed[order], ids)
                assert np.all(positions < len(observed))
                ix = order[positions]
                assert np.array_equal(observed[ix], ids) and np.array_equal(z['labels'][ix], y)
                p = z['probabilities'][ix].astype(float)
                assert np.isfinite(p).all() and np.all((p >= 0) & (p <= 1))
                predictions.append(p)
        reference = None
        for name, mask in [('1', lengths == 1), ('2-3', (lengths >= 2) & (lengths <= 3)), ('4+', lengths >= 4)]:
            auc = 100 * np.mean([roc_auc_score(y[mask], p[mask]) for p in predictions])
            if reference is None:
                reference = auc
            rows.append(dict(dataset=dataset, attempts_in_preceding_observed_episode=name, targets=int(mask.sum()), students=len(np.unique(students[mask])), correct_targets=int(y[mask].sum()), hds_pkt_auc_pct=float(auc), delta_vs_one_attempt_pp=None if name == '1' else float(auc - reference)))
    return rows
