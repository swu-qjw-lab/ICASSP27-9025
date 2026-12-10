import copy
from typing import Any
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from dataset_search.full_hds_adapter import HybridQuestionMPKTDualState
from dataset_search.hds_summary_007_variants import Summary007SingleGRU
from dataset_search.hds_structural_ablation_020 import StructuralAblationHDS, A5
SEEDS = (42, 2023, 2024, 2025, 3407)
MEMORY_MODULES = ('skill_mem_init', 'skill_mem_read_norm', 'skill_mem_write', 'skill_mem_gate', 'skill_state_fuse')
CONTRASTS = (('FULL_NO_SKILL_MEMORY', 'SINGLE_NO_SKILL_MEMORY'), ('FULL', 'FULL_NO_SKILL_MEMORY'))

def build_model_kwargs(dataset, *, d_h: int=256, dropout: float=0.3) -> dict[str, Any]:
    q = dataset.question_inputs
    return {'n_questions': dataset.n_problems, 'd_h': d_h, 'dropout': dropout, 'pretrained_question_embeddings': torch.from_numpy(q.pretrained_embeddings.astype('float32', copy=True)), 'question_available': torch.from_numpy(q.text_available.astype('uint8', copy=True)), 'question_metadata': {'base_dim': 768}, 'use_error_type': True, 'use_attempt_count': False, 'use_code_features': True, 'n_code_features': 6, 'use_delta_code_features': False, 'use_code_semantic': True, 'code_semantic_dim': 769, 'use_skill_features': True, 'n_skills': dataset.effective_n_skills, 'use_answer': True, 'use_difficulty': False}

def _no_memory_head(d_h: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_h + d_h + d_h // 4, d_h), nn.LayerNorm(d_h), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_h, d_h // 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_h // 2, 1))

class SingleNoSkillMemoryHDS(Summary007SingleGRU):
    implementation_id = 'hds_abl_001_single_no_skill_memory_v1'

    def __init__(self, *, dropout: float, **kwargs: object) -> None:
        super().__init__(**kwargs)
        for name in MEMORY_MODULES:
            if hasattr(self, name):
                delattr(self, name)
        self.use_skill_memory = False
        self.predict_head = _no_memory_head(self.d_h, dropout)
        if any((hasattr(self, name) for name in MEMORY_MODULES)):
            raise AssertionError('SINGLE_NO_SKILL_MEMORY retained a memory module')
        if self.predict_head[0].in_features != 2 * self.d_h + self.d_h // 4:
            raise AssertionError('SINGLE_NO_SKILL_MEMORY head width mismatch')

    def forward_batch(self, questions, answers, padding_mask, error_types=None, attempt_counts=None, code_features=None, delta_code_features=None, code_semantic=None, skill_features=None, difficulty_ids=None, seq_lens=None, init_k=None, init_s=None, init_skill_memory=None, init_prev_question=None, return_final_state=False, **kwargs):
        del seq_lens, init_k, init_prev_question, init_skill_memory, kwargs
        if self.use_difficulty and difficulty_ids is None:
            raise ValueError('use_difficulty=True but difficulty_ids not provided')
        B, T = questions.shape
        device = questions.device
        q_emb = self._get_question_emb(questions)
        width = self.d_h // 4

        def zeros():
            return torch.zeros(B, T, width, device=device, dtype=q_emb.dtype)
        ans_emb = self.answer_emb(answers.clamp(0, 2)) if self.use_answer else zeros()
        err_emb = self.error_type_emb(error_types.clamp(0, 8)) if self.use_error_type and error_types is not None else zeros()
        att_emb = self.attempt_emb(attempt_counts.clamp(0, 20)) if self.use_attempt_count and attempt_counts is not None else zeros()
        code_emb = self.code_feat_proj(code_features) if self.use_code_features and code_features is not None else zeros()
        delta_emb = self.delta_code_feat_proj(delta_code_features) if self.use_delta_code_features and delta_code_features is not None else zeros()
        sem_emb = self.code_sem_proj(code_semantic) if self.use_code_semantic and code_semantic is not None else zeros()
        skill_emb = self.skill_proj(skill_features) if self.use_skill_features and skill_features is not None else zeros()
        diff_emb = self.difficulty_emb(difficulty_ids.clamp(0, self.n_difficulty_levels)) if self.use_difficulty and difficulty_ids is not None else zeros()
        valid = ~padding_mask
        h = torch.zeros(B, self.d_h, device=device, dtype=q_emb.dtype) if init_s is None else init_s.to(device).view(B, self.d_h).clone()
        initialized = torch.zeros(B, dtype=torch.bool, device=device)
        all_logits = torch.zeros(B, T, device=device, dtype=q_emb.dtype)
        for t in range(T):
            valid_t = valid[:, t]
            init_mask = valid_t & ~initialized
            h0 = self.inter_to_intra(torch.cat([torch.zeros_like(h), q_emb[:, t]], dim=-1))
            h = torch.where(init_mask.unsqueeze(-1), h0, h)
            initialized = initialized | init_mask
            x_parts = [q_emb[:, t]]
            if self.use_answer:
                x_parts.append(ans_emb[:, t])
            if self.use_error_type:
                x_parts.append(err_emb[:, t])
            if self.use_attempt_count:
                x_parts.append(att_emb[:, t])
            if self.use_code_features:
                x_parts.append(code_emb[:, t])
            if self.use_delta_code_features:
                x_parts.append(delta_emb[:, t])
            if self.use_code_semantic:
                x_parts.append(sem_emb[:, t])
            if self.use_skill_features:
                x_parts.append(skill_emb[:, t])
            if self.use_difficulty:
                x_parts.append(diff_emb[:, t])
            x = self.intra_dropout(self.intra_norm(torch.cat(x_parts, dim=-1)))
            h_new = self.intra_gru(x, h)
            h = torch.where(valid_t.unsqueeze(-1), h_new, h)
            if t + 1 < T:
                next_valid = valid[:, t + 1]
                h_prime = self.h_prime_norm(self.intra_inter_fuse(torch.cat([h, h], dim=-1)) + h)
                pred_parts = [h_prime, q_emb[:, t + 1]]
                if self.use_skill_features:
                    pred_parts.append(skill_emb[:, t + 1])
                if self.use_difficulty:
                    pred_parts.append(diff_emb[:, t + 1])
                logits_next = self.predict_head(torch.cat(pred_parts, dim=-1)).squeeze(-1)
                all_logits[:, t + 1] = torch.where(next_valid, logits_next, all_logits[:, t + 1])
        if return_final_state:
            valid_counts = valid.long().sum(dim=1)
            last_idx = (valid_counts - 1).clamp(min=0)
            last_q = questions.gather(1, last_idx.unsqueeze(1)).squeeze(1)
            return (all_logits, {'k': torch.zeros_like(h).detach(), 's': h.detach(), 'prev_question': last_q.detach()})
        return all_logits

class FullNoSkillMemoryHDS(StructuralAblationHDS):

    def __init__(self, **kwargs):
        super().__init__(variant='FULL', **kwargs)
        self.variant_id = A5
        for name in MEMORY_MODULES:
            if hasattr(self, name):
                delattr(self, name)
        self.use_skill_memory = False
        self.predict_head = _no_memory_head(self.d_h, self.intra_dropout.p)

def build(dataset, variant, dropout):
    constructors = {'FULL': HybridQuestionMPKTDualState, 'FULL_NO_SKILL_MEMORY': FullNoSkillMemoryHDS, 'SINGLE_NO_SKILL_MEMORY': SingleNoSkillMemoryHDS}
    return constructors[variant](**build_model_kwargs(dataset, dropout=dropout))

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
