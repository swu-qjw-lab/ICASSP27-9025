import copy
import random
from types import SimpleNamespace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader
from dataset_search.hds_review_20261207_controls import build
SEEDS = (42, 2023, 2024, 2025, 3407)
SPLIT_SEEDS = (42, 2026, 2027, 2028)
MAXLEN = 200
RECIPE = {'Aizu Java': (0.001, 64, 0.3), 'BePKT': (0.005, 32, 0.5), 'CSEDM S19': (0.005, 64, 0.3)}
PROTOCOL = dict(split_unit='student', fractions=(0.6, 0.2, 0.2), frozen_encoder='GraphCodeBERT', unchanged_full_model=True, hyperparameter_search=False, carry_state_across_chunks=False, comparison='descriptive_across_different_test_students', cold_start_or_cross_dataset=False)

def partition(students, seed):
    trainval, test = train_test_split(sorted(students), test_size=0.2, random_state=seed)
    train, val = train_test_split(trainval, test_size=0.25, random_state=seed)
    assert not (set(train) & set(val) or set(train) & set(test) or set(val) & set(test))
    assert set(train) | set(val) | set(test) == set(students)
    return {**dict.fromkeys(train, 'train'), **dict.fromkeys(val, 'val'), **dict.fromkeys(test, 'test')}

def chunk_rows(groups, parts, split, scope=None):
    chunks = []
    dropped = 0
    excluded = 0
    for user in sorted(groups):
        if parts[user] != split:
            continue
        seq = groups[user]
        if scope is not None:
            seq = [r for r in seq if r['question_id'] in scope]
            excluded += len(groups[user]) - len(seq)
        for start in range(0, len(seq), MAXLEN):
            c = seq[start:start + MAXLEN]
            if len(c) >= 2:
                chunks.append(c)
            else:
                dropped += len(c)
    return (chunks, dropped, excluded)

def scaler(records, raw, parts):
    ids = np.array([r['interaction_id'] for r in records if parts[r['canonical_student_key']] == 'train' and r['source_available']], np.int64)
    values = raw[ids, :5].astype(np.float64)
    mean, std = (values.mean(0), values.std(0))
    std[std < 1e-06] = 1
    return (mean, std, ids)

def prepare_split(records, raw_features, split_seed):
    groups = {}
    for r in records:
        groups.setdefault(r['canonical_student_key'], []).append(r)
    for seq in groups.values():
        seq.sort(key=lambda r: (r['student_sequence_position'], r['interaction_id']))
    parts = partition(groups, split_seed)
    mean, std, fit_ids = scaler(records, raw_features, parts)
    normalized = raw_features.copy()
    available = normalized[:, 5].astype(bool)
    normalized[available, :5] = (normalized[available, :5].astype(np.float64) - mean) / std
    scope = {r['question_id'] for r in records if parts[r['canonical_student_key']] != 'test'}
    chunks = {s: chunk_rows(groups, parts, s, scope if s == 'test' else None)[0] for s in ('train', 'val', 'test')}
    return dict(chunks=chunks, features=normalized, parts=parts, mean=mean, std=std, fit_ids=fit_ids)

class Inputs:

    def __init__(self, chunks, normalized_features, semantic_ids, code_embeddings, question_embeddings, question_mask, skills):
        shape = (len(chunks), MAXLEN)
        data = {k: np.zeros(shape, np.int64) for k in ('questions', 'answers', 'error_types')}
        data['error_types'][:] = 8
        data['interaction_ids'] = np.full(shape, -1, np.int64)
        data['semantic_ids'] = np.full(shape, -1, np.int64)
        data['code_features'] = np.zeros((*shape, 6), np.float32)
        data['seq_lens'] = np.array([len(c) for c in chunks])
        data['student_keys'] = np.array([c[0]['canonical_student_key'] for c in chunks])
        for i, chunk in enumerate(chunks):
            ids = np.array([r['interaction_id'] for r in chunk])
            for name, field in [('questions', 'question_id'), ('answers', 'response'), ('error_types', 'error_type_id')]:
                data[name][i, :len(chunk)] = [r[field] for r in chunk]
            data['interaction_ids'][i, :len(chunk)] = ids
            data['semantic_ids'][i, :len(chunk)] = semantic_ids[ids]
            data['code_features'][i, :len(chunk)] = normalized_features[ids]
        self.data, self.code, self.skill_matrix = (data, code_embeddings, skills)
        self.n_problems = len(question_embeddings) - 1
        self.effective_n_skills = skills.shape[1]
        self.question_inputs = SimpleNamespace(pretrained_embeddings=question_embeddings, text_available=question_mask)

    def __len__(self):
        return len(self.data['seq_lens'])

    def __getitem__(self, index):
        return index

    def batch(self, indices, device):
        ix = np.asarray(indices)
        d = self.data
        q, sid = (d['questions'][ix], d['semantic_ids'][ix])
        valid = d['interaction_ids'][ix] >= 0
        semantic = np.zeros((*q.shape, 769), np.float32)
        available = valid & (sid >= 0)
        semantic[available, :768] = self.code[sid[available]]
        semantic[available, 768] = 1
        batch = dict(questions=q, answers=d['answers'][ix], error_types=d['error_types'][ix], padding_mask=~valid, code_features=d['code_features'][ix], code_semantic=semantic, skill_features=self.skill_matrix[q])
        return {k: torch.from_numpy(v.copy()).to(device) for k, v in batch.items()}

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def epoch(model, ds, device, loader, optimizer=None):
    model.train(optimizer is not None)
    yy, pp, ii, uu, ww = ([], [], [], [], [])
    total = 0.0
    targets = 0
    with torch.set_grad_enabled(optimizer is not None):
        for indices in loader:
            ix = np.asarray(indices)
            b = ds.batch(ix, device)
            mask = ~b['padding_mask']
            mask[:, 0] = False
            logits = model.forward_batch(**b)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], b['answers'][mask].float())
            assert torch.isfinite(loss)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            else:
                m = mask.cpu().numpy()
                yy.extend(b['answers'][mask].cpu().numpy())
                pp.extend(logits[mask].sigmoid().cpu().numpy())
                ii.extend(ds.data['interaction_ids'][ix][m])
                uu.extend(np.broadcast_to(ds.data['student_keys'][ix, None], m.shape)[m])
                within = np.zeros(m.shape, bool)
                q = ds.data['questions'][ix]
                within[:, 1:] = q[:, 1:] == q[:, :-1]
                ww.extend(within[m])
            n = int(mask.sum())
            total += float(loss.detach()) * n
            targets += n
    return (total / targets, dict(labels=np.asarray(yy), probabilities=np.asarray(pp), interaction_ids=np.asarray(ii), student_keys=np.asarray(uu), within_problem=np.asarray(ww)))

def fit(dataset, train, validation, seed, device):
    seed_all(seed)
    lr, batch_size, dropout = RECIPE[dataset]
    model = build(train, 'FULL', dropout=dropout).to(device)
    train_loader = DataLoader(train, batch_size=batch_size, shuffle=True, generator=torch.Generator().manual_seed(seed))
    validation_loader = DataLoader(validation, batch_size=32, shuffle=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)
    best, best_epoch, checkpoint = (-np.inf, 0, None)
    for e in range(1, 201):
        epoch(model, train, device, train_loader, optimizer)
        _, predictions = epoch(model, validation, device, validation_loader)
        auc = roc_auc_score(predictions['labels'], predictions['probabilities'])
        if auc > best:
            best, best_epoch, checkpoint = (auc, e, copy.deepcopy(model.state_dict()))
        if e - best_epoch >= 20:
            break
    model.load_state_dict(checkpoint)
    return (model.eval(), dict(best_epoch=best_epoch, validation_auc=best))

def evaluate(model, test, device):
    _, predictions = epoch(model, test, device, DataLoader(test, batch_size=16, shuffle=False))
    return dict(auc_pct=100 * roc_auc_score(predictions['labels'], predictions['probabilities']), n_test_students=len(set(predictions['student_keys'])), n_targets=len(predictions['labels']))

def summarize(seed_metrics):
    rows = []
    for dataset in RECIPE:
        baseline = [float(r['auc_pct']) for r in seed_metrics if r['dataset'] == dataset and int(r['split_seed']) == 42]
        assert len(baseline) == 5
        for split in SPLIT_SEEDS:
            group = [r for r in seed_metrics if r['dataset'] == dataset and int(r['split_seed']) == split]
            assert len(group) == 5 and {int(r['training_seed']) for r in group} == set(SEEDS)
            values = [float(r['auc_pct']) for r in group]
            rows.append(dict(dataset=dataset, split_seed=split, n_seeds=5, auc_mean_pct=float(np.mean(values)), auc_sd_pp=float(np.std(values, ddof=1)), descriptive_delta_vs42_pp=float(np.mean(values) - np.mean(baseline))))
    return rows
