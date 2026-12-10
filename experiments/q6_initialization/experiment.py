import copy
from typing import Any
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from dataset_search.full_hds_adapter import HybridQuestionMPKTDualState
SEEDS = (42, 2023, 2024, 2025, 3407)
FIXED_RECIPE = {'Aizu Java': dict(lr=0.001, batch_size=64, dropout=0.3), 'BePKT': dict(lr=0.005, batch_size=32, dropout=0.5), 'CSEDM S19': dict(lr=0.005, batch_size=64, dropout=0.3)}

def build_model_kwargs(dataset, *, d_h: int=256, dropout: float=0.3) -> dict[str, Any]:
    q = dataset.question_inputs
    return {'n_questions': dataset.n_problems, 'd_h': d_h, 'dropout': dropout, 'pretrained_question_embeddings': torch.from_numpy(q.pretrained_embeddings.astype('float32', copy=True)), 'question_available': torch.from_numpy(q.text_available.astype('uint8', copy=True)), 'question_metadata': {'base_dim': 768}, 'use_error_type': True, 'use_attempt_count': False, 'use_code_features': True, 'n_code_features': 6, 'use_delta_code_features': False, 'use_code_semantic': True, 'code_semantic_dim': 769, 'use_skill_features': True, 'n_skills': dataset.effective_n_skills, 'use_answer': True, 'use_difficulty': False}

class KOnlyInit(nn.Module):

    def __init__(self, d):
        super().__init__()
        self.d = d
        self.net = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.Tanh())

    def forward(self, x):
        return self.net(x[..., :self.d])

class HeadOnlyQuestionHDS(HybridQuestionMPKTDualState):

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inter_to_intra = KOnlyInit(self.d_h)

def build(dataset, variant, dropout):
    kwargs = build_model_kwargs(dataset, dropout=dropout)
    if variant == 'FULL':
        return HybridQuestionMPKTDualState(**kwargs)
    if variant == 'HEAD_ONLY_Q':
        return HeadOnlyQuestionHDS(**kwargs)
    raise ValueError(variant)

def predict_after_switch(model, inter, next_question, next_skill, memory):
    changed_state = model.inter_to_intra(torch.cat([inter, next_question], dim=-1))
    state = model.h_prime_norm(model.intra_inter_fuse(torch.cat([changed_state, inter], dim=-1)) + changed_state)
    read = model._read_skill_memory(memory, next_skill)
    state = model.h_prime_norm(state + model.skill_state_fuse(torch.cat([state, read], dim=-1)))
    return model.predict_head(torch.cat([state, next_question, model.skill_proj(next_skill), read], dim=-1))

def fit_hds(model, train_loader, validation_loader, prepare_train, prepare_validation, lr, max_epochs=200, patience=20):
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=0.0001)
    best_auc, best_epoch, best_state = (-np.inf, 0, None)
    for epoch in range(1, max_epochs + 1):
        model.train()
        for raw in train_loader:
            batch = prepare_train(raw)
            mask = ~batch['padding_mask']
            mask[:, 0] = False
            logits = model.forward_batch(**batch)
            loss = nn.functional.binary_cross_entropy_with_logits(logits[mask], batch['answers'][mask].float())
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        model.eval()
        labels, probabilities = ([], [])
        with torch.inference_mode():
            for raw in validation_loader:
                batch = prepare_validation(raw)
                mask = ~batch['padding_mask']
                mask[:, 0] = False
                logits = model.forward_batch(**batch)
                labels.extend(batch['answers'][mask].cpu().numpy())
                probabilities.extend(logits[mask].sigmoid().cpu().numpy())
        auc = roc_auc_score(labels, probabilities)
        if auc > best_auc:
            best_auc, best_epoch, best_state = (auc, epoch, copy.deepcopy(model.state_dict()))
        if epoch - best_epoch >= patience:
            break
    model.load_state_dict(best_state)
    model.eval()
    return (model, dict(best_epoch=best_epoch, validation_auc=best_auc))
