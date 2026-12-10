import random
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from dataset_search.hds_review_20261207_controls import build
ASSIGNMENTS = {'A1': '439', 'A2': '487', 'A3': '492', 'A4': '494', 'A5': '502'}
SEEDS = (42, 2023, 2024, 2025, 3407)
SCREEN_SEEDS = SEEDS[:2]
SELECTED_CONFIGS = {'A1': 'c00', 'A2': 'c00', 'A3': 'n008', 'A4': 'c07', 'A5': 'c21'}
FINAL_RECIPES = {'c00': dict(lr=0.005, dropout=0.3, weight_decay=0.0001, batch_size=64), 'n008': dict(lr=0.008, dropout=0.5, weight_decay=0.0001, batch_size=64), 'c07': dict(lr=0.001, dropout=0.1, weight_decay=0.0, batch_size=64), 'c21': dict(lr=0.005, dropout=0.3, weight_decay=0.0, batch_size=64)}
SEARCH = dict(budget_seconds=21600, completed_screen_configs=63, top_k=3, selection='mean_validation_overall_auc', previous_test_results_inspected=True)
PROTOCOL = dict(outer_split_seed=1, outer_test_fraction=0.2, inner_validation_fraction=0.25, max_length=50, padding='left', local_cohort_students=413, published_cohort_students=410, exact_author_membership_and_split=False, locally_trained_model='HDS-PKT')

def assignment_sequences(records_in_source_order, raw_features, semantic_ids):
    groups = {}
    for row in records_in_source_order:
        groups.setdefault(row['raw_user_id'], []).append(row)
    users = list(groups)
    qids = sorted({r['question_id'] for r in records_in_source_order})
    qmap = {q: i + 1 for i, q in enumerate(qids)}
    assert len(qids) == 10
    shape = (len(users), 50)
    data = {k: np.zeros(shape, np.int64) for k in ('questions', 'answers', 'error_types')}
    data['error_types'][:] = 8
    data['interaction_ids'] = np.full(shape, -1, np.int64)
    data['semantic_ids'] = np.full(shape, -1, np.int64)
    data['code_features_raw'] = np.zeros((*shape, 6), np.float32)
    for i, user in enumerate(users):
        tail = sorted(groups[user], key=lambda r: r['student_sequence_position'])[-50:]
        for j, row in enumerate(tail, 50 - len(tail)):
            iid = row['interaction_id']
            data['questions'][i, j] = qmap[row['question_id']]
            data['answers'][i, j] = row['response']
            data['error_types'][i, j] = row['error_type_id']
            data['interaction_ids'][i, j] = iid
            data['semantic_ids'][i, j] = semantic_ids[iid]
            data['code_features_raw'][i, j] = raw_features[iid]
    data['trainval_indices'], data['test_indices'] = train_test_split(np.arange(len(users)), test_size=0.2, random_state=1)
    for seed in SEEDS:
        data[f'train_indices_seed{seed}'], data[f'val_indices_seed{seed}'] = train_test_split(data['trainval_indices'], test_size=0.25, random_state=seed)
    return (data, [0] + qids)

class Inputs:

    def __init__(self, data, seed, phase, code_embeddings, question_embeddings, question_mask, skills, device):
        assert phase in ('select', 'refit', 'evaluate')
        self.data = data
        self.n_problems = len(question_embeddings) - 1
        self.effective_n_skills = skills.shape[1]
        self.question_inputs = SimpleNamespace(pretrained_embeddings=question_embeddings, text_available=question_mask)
        fit = data[f'train_indices_seed{seed}'] if phase == 'select' else data['trainval_indices']
        self.allowed = set(data['test_indices'] if phase == 'evaluate' else data['trainval_indices'])
        valid = data['interaction_ids'] >= 0
        raw = data['code_features_raw']
        available = raw[fit, :, 5].astype(bool)
        values = raw[fit, :, :5][available].astype(np.float64)
        self.mean, self.std = (values.mean(0), values.std(0))
        self.std[self.std < 1e-06] = 1
        features = raw.copy()
        features[valid, :5] = (features[valid, :5] - self.mean) / self.std
        semantic = np.zeros((*valid.shape, 769), np.float32)
        semantic[valid, :768] = code_embeddings[data['semantic_ids'][valid]]
        semantic[valid, 768] = 1
        batch = dict(questions=data['questions'], answers=data['answers'], error_types=data['error_types'], code_features=features, code_semantic=semantic, skill_features=skills[data['questions']], padding_mask=~valid)
        self.tensors = {k: torch.from_numpy(v.copy()).to(device) for k, v in batch.items()}
        self.device = device

    def batch(self, indices):
        assert set(np.asarray(indices).tolist()) <= self.allowed
        ix = torch.as_tensor(indices, device=self.device)
        return {k: v[ix] for k, v in self.tensors.items()}

def epoch(model, ds, indices, batch_size, optimizer=None, rng=None):
    model.train(optimizer is not None)
    order = rng.permutation(indices) if optimizer is not None else indices
    labels, scores = ([], [])
    total, targets = (0.0, 0)
    with torch.set_grad_enabled(optimizer is not None):
        for start in range(0, len(order), batch_size):
            batch = ds.batch(order[start:start + batch_size])
            mask = ~batch['padding_mask']
            mask[:, 0] = False
            logits = model.forward_batch(**batch)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], batch['answers'][mask].float())
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                labels.extend(batch['answers'][mask].cpu().numpy())
                scores.extend(logits[mask].sigmoid().cpu().numpy())
            total += float(loss.detach()) * int(mask.sum())
            targets += int(mask.sum())
    return dict(loss=total / targets, auc=None if optimizer is not None else float(roc_auc_score(labels, scores)))

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def train_selection(inputs_factory, assignment, seed, hp, device):
    seed_all(seed)
    ds = inputs_factory(assignment, seed, 'select', device)
    model = build(ds, 'FULL', dropout=hp['dropout']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    rng = np.random.default_rng(seed)
    best, best_epoch = (-np.inf, 0)
    for e in range(1, 201):
        epoch(model, ds, ds.data[f'train_indices_seed{seed}'], hp['batch_size'], optimizer, rng)
        auc = epoch(model, ds, ds.data[f'val_indices_seed{seed}'], hp['batch_size'])['auc']
        if auc > best:
            best, best_epoch = (auc, e)
        if e - best_epoch >= 20:
            break
    return dict(best_validation_auc=best, best_epoch=best_epoch)

def shortlist(validation_trials, previous_winners):
    trials = {(r['assignment'], r['config_id'], int(r['seed'])): float(r['best_validation_auc_pct']) for r in validation_trials}
    complete = [c for c in sorted({r['config_id'] for r in validation_trials}) if all(((a, c, s) in trials for a in ASSIGNMENTS for s in SCREEN_SEEDS))]
    result = {}
    for a in ASSIGNMENTS:
        ranked = sorted(complete, key=lambda c: (-np.mean([trials[a, c, s] for s in SCREEN_SEEDS]), c != 'c00', c))
        result[a] = list(dict.fromkeys(ranked[:3] + ['c00', previous_winners[a]]))
    return result

def choose_configurations(validation_trials, shortlisted):
    trials = {(r['assignment'], r['config_id'], int(r['seed'])): float(r['best_validation_auc_pct']) for r in validation_trials}
    chosen = {}
    for a in ASSIGNMENTS:
        complete = [c for c in shortlisted[a] if all(((a, c, s) in trials for s in SEEDS))]
        chosen[a] = min(complete, key=lambda c: (-np.mean([trials[a, c, s] for s in SEEDS]), c != 'c00', c))
    return chosen

def refit(inputs_factory, assignment, seed, hp, selected_epoch, device):
    seed_all(seed)
    ds = inputs_factory(assignment, seed, 'refit', device)
    model = build(ds, 'FULL', dropout=hp['dropout']).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=hp['lr'], weight_decay=hp['weight_decay'])
    rng = np.random.default_rng(seed)
    for _ in range(selected_epoch):
        epoch(model, ds, ds.data['trainval_indices'], hp['batch_size'], optimizer, rng)
    return model.eval()

def evaluate_final_models(models, inputs_factory, device):
    assert set(models) == {(a, s) for a in ASSIGNMENTS for s in SEEDS}
    results = []
    for a in ASSIGNMENTS:
        hp = FINAL_RECIPES[SELECTED_CONFIGS[a]]
        for s in SEEDS:
            ds = inputs_factory(a, s, 'evaluate', device)
            auc = epoch(models[a, s], ds, ds.data['test_indices'], hp['batch_size'])['auc']
            results.append(dict(assignment=a, seed=s, auc_pct=100 * auc))
    return results

def summarize(seed_metrics):
    scores = np.array([[next((float(r['auc_pct']) for r in seed_metrics if r['assignment'] == a and int(r['seed']) == s)) for a in ASSIGNMENTS] for s in SEEDS])
    return dict(assignment_mean=scores.mean(0), assignment_sd=scores.std(0, ddof=1), macro_mean=scores.mean(1).mean(), macro_sd=scores.mean(1).std(ddof=1))
