import copy
from typing import Any
import numpy as np
import torch
from torch import nn
from sklearn.metrics import roc_auc_score
from dataset_search.full_hds_adapter import HybridQuestionMPKTDualState
from dataset_search.hds_summary_007_variants import Summary007SingleGRU
SEEDS = (42, 2023, 2024, 2025, 3407)
FIXED_RECIPE = {'Aizu Java': dict(lr=0.001, batch_size=64, dropout=0.3), 'BePKT': dict(lr=0.005, batch_size=32, dropout=0.5), 'CSEDM S19': dict(lr=0.005, batch_size=64, dropout=0.3)}
ENCODERS = ('GraphCodeBERT', 'CodeBERT')
VARIANTS = ('FULL', 'MATCHED_SINGLE')

def build_model_kwargs(dataset, *, d_h: int=256, dropout: float=0.3) -> dict[str, Any]:
    q = dataset.question_inputs
    return {'n_questions': dataset.n_problems, 'd_h': d_h, 'dropout': dropout, 'pretrained_question_embeddings': torch.from_numpy(q.pretrained_embeddings.astype('float32', copy=True)), 'question_available': torch.from_numpy(q.text_available.astype('uint8', copy=True)), 'question_metadata': {'base_dim': 768}, 'use_error_type': True, 'use_attempt_count': False, 'use_code_features': True, 'n_code_features': 6, 'use_delta_code_features': False, 'use_code_semantic': True, 'code_semantic_dim': 769, 'use_skill_features': True, 'n_skills': dataset.effective_n_skills, 'use_answer': True, 'use_difficulty': False}

class WideSingleGRU(Summary007SingleGRU):

    def __init__(self, *, recurrent_width, **kwargs):
        super().__init__(**kwargs)
        self.recurrent_width = recurrent_width
        self.intra_gru = nn.GRUCell(self.intra_gru.input_size, recurrent_width)
        self.inter_to_intra = nn.Sequential(nn.Linear(self.d_h, recurrent_width), nn.LayerNorm(recurrent_width), nn.Tanh())
        self.state_readout = nn.Linear(recurrent_width, self.d_h)

    def forward_batch(self, questions, answers, padding_mask, error_types=None, code_features=None, code_semantic=None, skill_features=None, return_final_state=False, **kwargs):
        if any((k.startswith('init_') and v is not None for k, v in kwargs.items())):
            raise ValueError('This control resets at each chunk; no implicit state carry.')
        b, tlen = questions.shape
        q = self._get_question_emb(questions)
        ans = self.answer_emb(answers.clamp(0, 2))
        err = self.error_type_emb(error_types.clamp(0, 8))
        cf = self.code_feat_proj(code_features)
        sem = self.code_sem_proj(code_semantic)
        sk = self.skill_proj(skill_features)
        x = self.intra_dropout(self.intra_norm(torch.cat([q, ans, err, cf, sem, sk], -1)))
        valid = ~padding_mask
        h = q.new_zeros(b, self.recurrent_width)
        initialized = torch.zeros(b, dtype=torch.bool, device=q.device)
        memory = self.skill_mem_init.unsqueeze(0).expand(b, -1, -1).clone()
        outputs = [q.new_zeros(b)]
        for t in range(tlen):
            first = valid[:, t] & ~initialized
            h = torch.where(first[:, None], self.inter_to_intra(q[:, t]), h)
            initialized |= first
            h = torch.where(valid[:, t, None], self.intra_gru(x[:, t], h), h)
            z = self.state_readout(h)
            memory = self._write_skill_memory(memory, skill_features[:, t], z, z, sk[:, t], valid[:, t, None])
            if t + 1 < tlen:
                state = self.h_prime_norm(self.intra_inter_fuse(torch.cat([z, z], -1)) + z)
                read = self._read_skill_memory(memory, skill_features[:, t + 1])
                state = self.h_prime_norm(state + self.skill_state_fuse(torch.cat([state, read], -1)))
                p = self.predict_head(torch.cat([state, q[:, t + 1], sk[:, t + 1], read], -1)).squeeze(-1)
                outputs.append(torch.where(valid[:, t + 1], p, torch.zeros_like(p)))
        logits = torch.stack(outputs, dim=1)
        if return_final_state:
            return (logits, {'single_state': h.detach(), 'skill_memory': memory.detach()})
        return logits

def count(model):
    return sum((p.numel() for p in model.parameters() if p.requires_grad))

def build(dataset, variant, dropout):
    kwargs = build_model_kwargs(dataset, dropout=dropout)
    if variant == 'FULL':
        return HybridQuestionMPKTDualState(**kwargs)
    if variant != 'MATCHED_SINGLE':
        raise ValueError(variant)
    with torch.random.fork_rng():
        full = HybridQuestionMPKTDualState(**kwargs)
        single = Summary007SingleGRU(**kwargs)
        target = count(full)
        fixed = count(single) - count(single.intra_gru) - count(single.inter_to_intra)
        input_width, d = (single.intra_gru.input_size, single.d_h)

    def total(width):
        return fixed + 3 * width * (input_width + width + 2) + d * width + 3 * width + width * d + d
    width = min(range(d, 2 * d + 1), key=lambda w: abs(total(w) - target))
    model = WideSingleGRU(recurrent_width=width, **kwargs)
    assert width == 404 and count(model) - target == 483
    return model

def frozen_cls(encoder, tokenizer, texts, device, batch_size=32, zero_empty=False):
    encoder.eval().requires_grad_(False)
    output = np.zeros((len(texts), 768), dtype=np.float32)
    positions = [i for i, text in enumerate(texts) if text.strip() or not zero_empty]
    with torch.inference_mode():
        for start in range(0, len(positions), batch_size):
            ix = positions[start:start + batch_size]
            tokens = tokenizer([texts[i] for i in ix], padding=True, truncation=True, max_length=256, return_tensors='pt')
            tokens = {k: v.to(device) for k, v in tokens.items()}
            output[ix] = encoder(**tokens).last_hidden_state[:, 0].float().cpu().numpy()
    return output

def encode_inputs(encoder, tokenizer, code_texts, problem_texts, device):
    codes = frozen_cls(encoder, tokenizer, code_texts, device, zero_empty=True)
    problems = frozen_cls(encoder, tokenizer, problem_texts, device)
    return (codes, problems)

def attach_encoder_cache(dataset, source_ids, code_embeddings, question_embeddings):
    available = dataset.semantic_available.astype(bool)
    old_ids = dataset.semantic_ids
    ids = np.full(old_ids.shape, -1, dtype=np.int64)
    ids[available] = np.searchsorted(source_ids, old_ids[available])
    assert np.array_equal(source_ids[ids[available]], old_ids[available])
    dataset.semantic_ids = ids
    dataset.global_semantic_embeddings = code_embeddings
    dataset.question_pretrained_embeddings = question_embeddings
    return dataset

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
