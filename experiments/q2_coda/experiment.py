import copy
import warnings
import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from coda_models import DKT, CODA, GraphCluster
SEEDS = (42, 2023, 2024, 2025, 3407)
BACKBONES = {'DKT': dict(input_dim=768, hidden_dim=768, layer_dim=3, output_dim=1), 'HDS': dict(pre_head_dim=832)}
ADAPTER_TRAINING = dict(lr=0.001, batch_targets=3200, max_epochs=100, patience=15, gradient_clip=1.0)

class ReleasedFusion(torch.nn.Module):

    def __init__(self, d):
        super().__init__()
        self.cluster_encoder = torch.nn.Embedding(4, d)
        self.fusion_encoder = torch.nn.Linear(2 * d, d)
        self.status_predictor = torch.nn.Sequential(torch.nn.Linear(d, 256), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(256, 1))

    def forward(self, h, c):
        return self.status_predictor(self.fusion_encoder(torch.cat([h, self.cluster_encoder(c)], -1))).squeeze(-1)

class ConstantProblem(torch.nn.Module):

    def forward(self, q):
        return torch.zeros(768, device=q.device)

class ConstantClassifier(torch.nn.Module):

    def __init__(self, value):
        super().__init__()
        self.value = value

    def forward(self, *args):
        return torch.tensor(self.value)

def graph_labels(codes, qids):
    labels = []
    groups = {}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for t, (code, q) in enumerate(zip(codes, qids)):
            groups.setdefault(int(q), []).append(code)
            prefix = np.stack(groups[int(q)])
            lab = GraphCluster(ConstantProblem(), ConstantClassifier(1.0), torch.tensor(int(q)), prefix, denoise=True)
            labels.append(int(lab[-1]))
    return np.array(labels, np.int64)

def freeze_backbone(backbone):
    backbone.eval().requires_grad_(False)
    return backbone

def build_adapter(backbone, backbone_name, seed):
    freeze_backbone(backbone)
    if backbone_name == 'DKT':
        torch.manual_seed(seed + 10000)
        return CODA(backbone)
    if backbone_name == 'HDS':
        torch.manual_seed(seed + 20000)
        return ReleasedFusion(832)
    raise ValueError(backbone_name)

def fit_code_dkt(model, training_batches, validation_batches, seed):
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    best, best_epoch, checkpoint = (-np.inf, 0, None)
    for epoch in range(1, 101):
        model.train()
        for code, answers, valid in training_batches(seed + epoch, batch_size=16):
            mask = valid[:, 1:]
            logits = model(code)[:, :-1]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits[mask], answers[:, 1:][mask].float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        model.eval()
        labels, scores = ([], [])
        with torch.inference_mode():
            for code, answers, valid in validation_batches(batch_size=16):
                mask = valid[:, 1:]
                labels.extend(answers[:, 1:][mask].cpu().numpy())
                scores.extend(model(code)[:, :-1][mask].sigmoid().cpu().numpy())
        auc = roc_auc_score(labels, scores)
        if auc > best:
            best, best_epoch, checkpoint = (auc, epoch, copy.deepcopy(model.state_dict()))
        if epoch - best_epoch >= 15:
            break
    model.load_state_dict(checkpoint)
    return freeze_backbone(model)

def frozen_dkt_features(backbone, code, answers, valid, prefix_clusters):
    freeze_backbone(backbone)
    with torch.inference_mode():
        hidden = backbone(code, with_coda=True)[:, :-1]
    mask = valid[:, 1:]
    return (hidden[mask], answers[:, 1:][mask].float(), prefix_clusters[:, :-1][mask])

def frozen_hds_features(backbone, batch, prefix_clusters):
    freeze_backbone(backbone)
    inputs = []
    hook = backbone.predict_head.register_forward_pre_hook(lambda module, args: inputs.append(args[0].detach()))
    try:
        with torch.inference_mode():
            logits = backbone.forward_batch(**batch)
            hidden = torch.stack(inputs, dim=1)
            mask = ~batch['padding_mask'][:, 1:]
            assert torch.allclose(backbone.predict_head(hidden).squeeze(-1)[mask], logits[:, 1:][mask], atol=2e-06, rtol=0)
    finally:
        hook.remove()
    return (hidden[mask], batch['answers'][:, 1:][mask].float(), prefix_clusters[:, :-1][mask])

def fusion_logits(adapter, hidden, clusters, constant=False):
    if constant:
        clusters = torch.ones_like(clusters)
    fused = adapter.fusion_encoder(torch.cat([hidden, adapter.cluster_encoder(clusters)], dim=-1))
    return adapter.status_predictor(fused).squeeze(-1)

def fit_adapter(adapter, train_cache, validation_cache, seed, device, constant=False):
    optimizer = torch.optim.Adam([p for p in adapter.parameters() if p.requires_grad], lr=0.001)
    best, best_epoch, checkpoint = (-np.inf, 0, None)
    for step in range(1, 101):
        adapter.train()
        if hasattr(adapter, 'KT_model'):
            adapter.KT_model.eval()
        rng = np.random.default_rng(seed + step)
        order = rng.permutation(len(train_cache['labels']))
        for start in range(0, len(order), 3200):
            ix = order[start:start + 3200]
            hidden, labels, clusters = [train_cache[k][ix].to(device) for k in ('hidden', 'labels', 'clusters')]
            logits = fusion_logits(adapter, hidden, clusters, constant)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in adapter.parameters() if p.requires_grad], 1.0)
            optimizer.step()
        adapter.eval()
        scores = []
        with torch.inference_mode():
            for start in range(0, len(validation_cache['labels']), 3200):
                h, c = [validation_cache[k][start:start + 3200].to(device) for k in ('hidden', 'clusters')]
                scores.extend(fusion_logits(adapter, h, c, constant).sigmoid().cpu().numpy())
        auc = roc_auc_score(validation_cache['labels'].numpy(), scores)
        if auc > best:
            best, best_epoch, checkpoint = (auc, step, copy.deepcopy(adapter.state_dict()))
        if step - best_epoch >= 15:
            break
    adapter.load_state_dict(checkpoint)
    return adapter.eval()
