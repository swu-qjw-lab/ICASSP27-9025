import copy
import math
import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import ttest_1samp
from sklearn.metrics import roc_auc_score
from spkt.model import SPKT, SPKTAblation, _masked_softmax
SEEDS = (42, 2023, 2024, 2025, 3407)
RECIPES = {'Aizu Java': dict(lr=0.001, batch_size=128), 'BePKT': dict(lr=0.001, batch_size=32), 'CSEDM S19': dict(lr=0.001, batch_size=128)}
HDS_REFERENCES = ('HDS_FIXED_FULL', 'PAPER_FULL')

class StrictNextSPKT(SPKT):

    def _pkr(self, question_features, interactions, questions, attempts, elapsed_minutes, strict_mask):
        query = self.pkr_query(question_features)
        key = self.pkr_key(interactions)
        value = self.pkr_value(interactions)
        scores = torch.einsum('btd,bsd->bts', query, key) / math.sqrt(self.d_model)
        if elapsed_minutes is None:
            pos = torch.arange(questions.shape[1], device=questions.device)
            distance = (pos[:, None] - pos[None, :]).clamp_min(0).to(scores.dtype).unsqueeze(0)
        else:
            elapsed = elapsed_minutes.to(scores.dtype) / self.time_scale_minutes
            query_clock = torch.zeros_like(elapsed)
            query_clock[:, 1:] = elapsed[:, :-1]
            distance = (query_clock[:, :, None] - elapsed[:, None, :]).clamp_min(0)
        lam = self.difficulty[questions].unsqueeze(-1)
        practice = (attempts.to(scores.dtype) + 1).unsqueeze(1) * torch.log(1 + F.softplus(self.raw_gain))
        decay = torch.exp(-F.softplus(self.raw_pkr_decay) * distance)
        weights = _masked_softmax(scores * (lam * practice + (1 - lam) * decay), strict_mask)
        return (self.pkr_norm(torch.einsum('bts,bsd->btd', weights, value)), weights)

def payload(raw, device):
    q, users, answers, ids, code, proximity, attempts, elapsed = [v.to(device) for v in raw]
    return (dict(questions=q.long(), user_ids=users.long(), answers=answers.long(), code_semantic=code.float(), proximity=proximity.float(), attempt_counts=attempts.long(), elapsed_minutes=elapsed.float(), valid_mask=ids >= 0), ids)

def build(num_questions, num_users, skill_matrix, difficulty, initial_ability, proximity_vocab_size):
    return StrictNextSPKT(num_questions=num_questions, num_users=num_users, skill_matrix=skill_matrix, difficulty=difficulty, initial_ability=initial_ability, d_model=64, num_heads=4, dropout=0.2, proximity_embedding_mode='discrete', proximity_vocab_size=proximity_vocab_size, current_code_context=False, predictor_mode='additive_logits', initialization_mode='legacy', ablation=SPKTAblation())

def fit(model, train_loader, validation_loader, device, lr=0.001):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-05)
    best, best_epoch, checkpoint = (-np.inf, 0, None)
    for epoch in range(1, 201):
        model.train()
        for raw in train_loader:
            batch, _ = payload(raw, device)
            mask = batch['valid_mask'].clone()
            mask[:, 0] = False
            logits = model(batch)['logits']
            loss = F.binary_cross_entropy_with_logits(logits[mask], batch['answers'][mask].float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
        model.eval()
        labels, probabilities = ([], [])
        with torch.inference_mode():
            for raw in validation_loader:
                batch, _ = payload(raw, device)
                mask = batch['valid_mask'].clone()
                mask[:, 0] = False
                logits = model(batch)['logits']
                labels.extend(batch['answers'][mask].cpu().numpy())
                probabilities.extend(logits[mask].sigmoid().cpu().numpy())
        auc = roc_auc_score(labels, probabilities)
        if auc > best:
            best, best_epoch, checkpoint = (auc, epoch, copy.deepcopy(model.state_dict()))
        if epoch - best_epoch >= 20:
            break
    model.load_state_dict(checkpoint)
    return model.eval()

def paired_significance(seed_aucs):
    output = []
    for dataset, values in seed_aucs.items():
        for reference in HDS_REFERENCES:
            delta = 100 * (np.asarray(values[reference]) - np.asarray(values['SPKT_STRICT_NEXT']))
            assert delta.shape == (5,)
            output.append(dict(dataset=dataset, reference=reference, delta_pp=float(delta.mean()), p_raw=float(ttest_1samp(delta, 0).pvalue)))
    assert len(output) == 6
    running = 0.0
    for i, row in enumerate(sorted(output, key=lambda r: r['p_raw'])):
        running = max(running, min(1.0, (6 - i) * row['p_raw']))
        row['p_holm'] = running
    return output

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

def historical_spkt_comparison(labels, hds_predictions, spkt_predictions, students):
    _, groups = np.unique(students, return_inverse=True)
    rng = np.random.default_rng(20261207)
    for n in [86] * 4 + [84] * 4:
        rng.multinomial(n, np.full(n, 1 / n), size=5000)
        rng.multinomial(5, np.full(5, 0.2), size=5000)
    return paired_result(labels, hds_predictions, spkt_predictions, groups, len(np.unique(students)), rng)
