import copy
from dataclasses import replace
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from lgs_kt.model import LGSKT, LGSKTConfig
from lgs_kt.features import grammar_score
SEEDS = (42, 2023, 2024, 2025, 3407)
NATIVE_SEEDS = (1025, 42, 3407)
UNIFIED_SPLIT = dict(unit='student', seed=42, fractions=(0.6, 0.2, 0.2), max_length=200)
NATIVE_SPLIT = dict(unit='sequence', seed=1025, fractions=(0.64, 0.16, 0.2), max_length={'C': 180, 'Java': 230, 'Python': 220, 'JavaScript': 90})
UNIFIED_LGS = dict(lr=0.003, batch_size=32, max_epochs=100, patience=15, weight_decay=0.0)
NATIVE_TEN_EPOCHS = dict(languages=('C', 'JavaScript'), max_epochs=10, HDS_batch_size=64, LGS_batch_size=32)

def lgs_config(n_problems):
    return LGSKTConfig(feature_dim=768, hidden_dim=256, dropout=0.03, grammar_similarity_threshold=0.8, center_problem_similarity=False, logical_distance='euclidean', logical_edge_mode='adjacent', logical_weight_normalization='causal_prefix_max', logical_degree_normalization='weighted_in', use_logical_graph=True, use_grammar_graph=True, paper_score_paths=False, released_score_paths=True, binary_grammar_edges=True, num_problems=n_problems, use_pretrained_problem=False, use_code_input=True, logical_graph_dropout=0.2, grammar_graph_dropout=0.6, use_graph_alpha=False, graph_activation='elu')

def forward(model, method, batch):
    if method == 'HDS':
        logits = model.forward_batch(**batch)[:, 1:]
        valid = ~batch['padding_mask']
        q, y = (batch['questions'], batch['answers'])
    else:
        logits = model(**batch)
        valid = batch['valid']
        q, y = (batch['problem_ids'], batch['responses'])
    mask = valid[:, 1:] & valid[:, :-1]
    return (logits, y[:, 1:], mask, q[:, 1:] == q[:, :-1])

def make_unified_lgs_inputs(hds_batch, problem_embeddings, proxy_grammar):
    return dict(code_features=hds_batch['code_semantic'][..., :768], problem_features=problem_embeddings, problem_similarity_features=problem_embeddings, problem_ids=hds_batch['questions'], grammar_scores=proxy_grammar, quality_scores=torch.zeros_like(hds_batch['answers'], dtype=torch.float32), responses=hds_batch['answers'], valid=~hds_batch['padding_mask'])

def make_reconstructed_lgs_inputs(hds_batch, problem_embeddings, problem_mean, grammar_scores, quality_scores):
    valid = ~hds_batch['padding_mask']
    similarity = torch.where(valid[..., None], problem_embeddings - problem_mean, torch.zeros_like(problem_embeddings))
    return dict(code_features=hds_batch['code_semantic'][..., :768], problem_features=problem_embeddings, problem_similarity_features=similarity, problem_ids=hds_batch['questions'], grammar_scores=grammar_scores, quality_scores=quality_scores, responses=hds_batch['answers'], valid=valid)

def grammar_proxy(source, language):
    score, _ = grammar_score(source, language)
    return float(np.tanh(score / 100.0))

def build_lgs(num_problems, no_graph=False):
    config = lgs_config(num_problems)
    config = replace(config, use_logical_graph=not no_graph, use_grammar_graph=not no_graph)
    return LGSKT(config)

def batch_order(n, seed, batch_size):
    rng = np.random.default_rng(seed)
    while True:
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            yield order[start:start + batch_size]

def fit_equal_budget(model, method, train_data, validation_auc, seed, device):
    lr, weight_decay = (0.001, 0.0001) if method == 'HDS' else (0.003, 0.0)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    batches = batch_order(len(train_data), seed, 32)
    best, best_step, stale, checkpoint = (-np.inf, 0, 0, None)
    for step in range(1, 2601):
        batch, _, _ = train_data.batch(next(batches), device)
        model.train()
        logits, y, mask, _ = forward(model, method, batch)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], y[mask].float())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if step % 13:
            continue
        model.eval()
        with torch.inference_mode():
            auc = validation_auc(model)
        if auc > best:
            best, best_step, stale, checkpoint = (auc, step, 0, copy.deepcopy(model.state_dict()))
        else:
            stale += 1
        if stale == 20:
            break
    model.load_state_dict(checkpoint)
    return (model.eval(), dict(stop_step=step, best_step=best_step, validation_auc=best))

def fit_epochs(model, train_epoch, validation_auc, lr, weight_decay, max_epochs, patience):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    best, best_epoch, checkpoint = (-np.inf, 0, None)
    for epoch in range(1, max_epochs + 1):
        model.train()
        train_epoch(model, optimizer, epoch)
        model.eval()
        with torch.inference_mode():
            auc = validation_auc(model)
        if auc > best:
            best, best_epoch, checkpoint = (auc, epoch, copy.deepcopy(model.state_dict()))
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(checkpoint)
    return model.eval()

def evaluate(model, method, batches):
    labels, probabilities, transitions = ([], [], [])
    model.eval()
    with torch.inference_mode():
        for batch in batches:
            logits, y, mask, within = forward(model, method, batch)
            labels.extend(y[mask].cpu().numpy())
            probabilities.extend(logits[mask].sigmoid().cpu().numpy())
            transitions.extend((~within)[mask].cpu().numpy())
    labels, probabilities, transitions = (np.asarray(labels), np.asarray(probabilities), np.asarray(transitions))
    return dict(overall_auc_pct=100 * roc_auc_score(labels, probabilities), transition_auc_pct=100 * roc_auc_score(labels[transitions], probabilities[transitions]))
