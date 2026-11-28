"""
CyGNet-style Copy Mechanism for Synth-TKG
==========================================
Replaces the MLP neural ranker with a learned copy-generation model.
Core idea: entities that appeared with (subject, relation) historically
are more likely to appear again -- model this explicitly with a learned
copy probability distribution.

Architecture:
  Copy score:    P_copy(o | s, r, t) = softmax(W_c * h_sr)
  Generate score: P_gen(o | s, r, t)  = softmax(W_g * [e_s || e_r || e_t])
  Final:         P(o) = alpha * P_copy + (1-alpha) * P_gen

Reference: CyGNet (Zhu et al. AAAI 2021)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
import numpy as np


class CopyMechanism(nn.Module):
    def __init__(self, num_entities, num_relations, num_timestamps,
                 embed_dim=200, hidden_dim=400, dropout=0.2):
        super().__init__()
        self.num_entities   = num_entities
        self.num_relations  = num_relations
        self.embed_dim      = embed_dim

        # Embeddings
        self.entity_embed   = nn.Embedding(num_entities   + 1, embed_dim, padding_idx=0)
        self.relation_embed = nn.Embedding(num_relations  + 1, embed_dim, padding_idx=0)
        self.time_embed     = nn.Embedding(num_timestamps + 1, embed_dim, padding_idx=0)

        # Copy network: takes (s, r) history and produces copy distribution
        self.copy_encoder = nn.Sequential(
            nn.Linear(embed_dim * 2, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

        # Generate network: standard MLP scorer
        self.gen_scorer = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )

        # Learned gate: how much to weight copy vs generate
        self.gate = nn.Linear(embed_dim * 2, 1)

        self.time2idx: Dict[int, int] = {}
        self._init_weights()

    def _init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.xavier_uniform_(self.entity_embed.weight)
        nn.init.xavier_uniform_(self.relation_embed.weight)
        nn.init.xavier_uniform_(self.time_embed.weight)

    def set_time_mapping(self, timestamps):
        self.time2idx = {t: i + 1 for i, t in enumerate(sorted(timestamps))}

    def map_time(self, t):
        return self.time2idx.get(t, 0)

    def _safe(self, x, max_val):
        return x.clamp(0, max_val)

    def forward_gen(self, subjects, relations, objects, times):
        """Generate score for (s, r, o, t) tuples."""
        e_s = self.entity_embed(self._safe(subjects, self.num_entities))
        e_r = self.relation_embed(self._safe(relations, self.num_relations))
        e_o = self.entity_embed(self._safe(objects, self.num_entities))
        e_t = self.time_embed(self._safe(times, len(self.time2idx)))
        x   = torch.cat([e_s, e_r, e_o, e_t], dim=-1)
        return self.gen_scorer(x).squeeze(-1)

    def forward_copy_scores(self, subjects, relations, times,
                            copy_vocab: torch.Tensor,
                            device: torch.device):
        """
        Compute copy scores for all entities given (s, r, t).
        copy_vocab: (Q, E) binary mask of historical objects for each query.
        Returns: (Q, E) copy scores.
        """
        e_s = self.entity_embed(self._safe(subjects, self.num_entities).to(device))
        e_r = self.relation_embed(self._safe(relations, self.num_relations).to(device))
        sr  = torch.cat([e_s, e_r], dim=-1)          # (Q, 2d)
        h   = self.copy_encoder(sr)                   # (Q, d)

        # Copy score = h @ entity_embeddings.T
        all_e = self.entity_embed.weight[1:self.num_entities+1]  # (E, d)
        copy_scores = h @ all_e.T                     # (Q, E)

        # Mask non-historical entities to -inf
        mask = (copy_vocab == 0)
        copy_scores = copy_scores.masked_fill(mask, -1e9)
        return copy_scores

    def score_all_batched(self, subjects, relations, times,
                          all_entity_ids, copy_vocab,
                          device, batch_size=64):
        """
        Score all entities for all queries using copy+generate hybrid.
        Returns (Q, E) score matrix on CPU.
        """
        Q  = subjects.size(0)
        E  = all_entity_ids.size(0)
        scores_out = torch.zeros(Q, E)

        self.eval()
        with torch.no_grad():
            # Copy scores (full matrix, efficient)
            cv = copy_vocab.to(device)
            s  = subjects.to(device)
            r  = relations.to(device)
            t  = times.to(device)
            copy_s = self.forward_copy_scores(s, r, t, cv, device)  # (Q, E)

            # Gate: how much copy vs generate
            e_s = self.entity_embed(self._safe(s, self.num_entities))
            e_r = self.relation_embed(self._safe(r, self.num_relations))
            gate = torch.sigmoid(self.gate(torch.cat([e_s, e_r], dim=-1)))  # (Q, 1)

            # Generate scores in batches
            for q_start in range(0, Q, batch_size):
                q_end  = min(q_start + batch_size, Q)
                q_len  = q_end - q_start
                s_q    = s[q_start:q_end]
                r_q    = r[q_start:q_end]
                t_q    = t[q_start:q_end]
                e      = all_entity_ids.to(device)

                s_exp  = s_q.unsqueeze(1).expand(q_len, E).reshape(-1)
                r_exp  = r_q.unsqueeze(1).expand(q_len, E).reshape(-1)
                t_exp  = t_q.unsqueeze(1).expand(q_len, E).reshape(-1)
                e_exp  = e.unsqueeze(0).expand(q_len, E).reshape(-1)

                with torch.amp.autocast("cuda", enabled=(device.type=="cuda")):
                    gen_s = self.forward_gen(s_exp, r_exp, e_exp, t_exp).view(q_len, E)

                # Normalise and combine
                c_chunk = copy_s[q_start:q_end]
                g_chunk = gate[q_start:q_end]

                # Softmax normalise copy scores over vocab
                c_norm = F.softmax(c_chunk, dim=-1)
                # Min-max normalise gen scores
                g_min = gen_s.min(1, keepdim=True).values
                g_max = gen_s.max(1, keepdim=True).values
                g_norm = (gen_s - g_min) / (g_max - g_min + 1e-8)

                combined = g_chunk * c_norm + (1 - g_chunk) * g_norm
                scores_out[q_start:q_end] = combined.cpu()

        return scores_out


class CopyTrainDataset(Dataset):
    def __init__(self, facts, num_entities, time2idx,
                 copy_vocab_sr, neg_ratio=10):
        self.facts        = facts
        self.num_entities = num_entities
        self.time2idx     = time2idx
        self.copy_vocab   = copy_vocab_sr  # dict (s,r) -> set of objects
        self.neg_ratio    = neg_ratio
        self.fact_set     = set((s,r,o,t) for (s,r,o,t) in facts)

    def __len__(self):
        return len(self.facts)

    def __getitem__(self, idx):
        s, r, o, t = self.facts[idx]
        s = min(s, self.num_entities - 1)
        o = min(o, self.num_entities - 1)
        t_idx = self.time2idx.get(t, 0)

        # Build copy vocab vector for this (s,r)
        vocab = self.copy_vocab.get((s, r), set())
        cv = np.zeros(self.num_entities, dtype=np.float32)
        for obj in vocab:
            if obj < self.num_entities:
                cv[obj] = 1.0

        # Negative sampling
        neg_objects = []
        attempts = 0
        while len(neg_objects) < self.neg_ratio and attempts < self.neg_ratio * 10:
            neg_o = np.random.randint(0, self.num_entities)
            attempts += 1
            if (s, r, neg_o, t) not in self.fact_set:
                neg_objects.append(neg_o)
        while len(neg_objects) < self.neg_ratio:
            neg_objects.append(np.random.randint(0, self.num_entities))

        return {
            "s":     torch.tensor(s,           dtype=torch.long),
            "r":     torch.tensor(r,           dtype=torch.long),
            "o":     torch.tensor(o,           dtype=torch.long),
            "t":     torch.tensor(t_idx,       dtype=torch.long),
            "neg_o": torch.tensor(neg_objects, dtype=torch.long),
            "cv":    torch.tensor(cv,          dtype=torch.float32),
        }


def build_copy_vocab(facts):
    """Build historical object vocabulary per (subject, relation) pair."""
    vocab = defaultdict(set)
    for (s, r, o, t) in facts:
        vocab[(s, r)].add(o)
    return dict(vocab)


def train_copy_mechanism(dataset, gpu_id=0, embed_dim=200, hidden_dim=400,
                         batch_size=1024, epochs=20, lr=1e-3,
                         neg_ratio=10, save_path=None):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(gpu_id)
        print(f"  GPU: {props.name} ({props.total_memory//1024**3}GB)")

    timestamps = sorted(set(t for (_, _, _, t) in dataset.train))
    time2idx   = {t: i + 1 for i, t in enumerate(timestamps)}

    print(f"  Building copy vocabulary...")
    copy_vocab = build_copy_vocab(dataset.train)
    print(f"  Vocab size: {len(copy_vocab)} (s,r) pairs")

    model = CopyMechanism(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        num_timestamps=len(timestamps),
        embed_dim=embed_dim, hidden_dim=hidden_dim,
    )
    model.set_time_mapping(timestamps)
    model = model.to(device)

    train_ds = CopyTrainDataset(
        dataset.train, dataset.num_entities, time2idx, copy_vocab, neg_ratio
    )
    pin = torch.cuda.is_available()
    loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                        num_workers=4, pin_memory=pin)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler    = torch.amp.GradScaler("cuda") if torch.cuda.is_available() else None

    best_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        n_batches  = 0

        for batch in loader:
            s     = batch["s"].to(device)
            r     = batch["r"].to(device)
            o     = batch["o"].to(device)
            t     = batch["t"].to(device)
            neg_o = batch["neg_o"].to(device)
            B, K  = s.size(0), neg_o.size(1)

            with torch.amp.autocast("cuda", enabled=(scaler is not None)):
                pos_scores = model.forward_gen(s, r, o, t)
                s_exp = s.unsqueeze(1).expand(B, K).reshape(B*K)
                r_exp = r.unsqueeze(1).expand(B, K).reshape(B*K)
                t_exp = t.unsqueeze(1).expand(B, K).reshape(B*K)
                neg_scores = model.forward_gen(
                    s_exp, r_exp, neg_o.reshape(B*K), t_exp).view(B, K)
                loss = F.relu(1.0 - pos_scores.unsqueeze(1) + neg_scores).mean()

            optimizer.zero_grad()
            if scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item()
            n_batches  += 1

        scheduler.step()
        avg_loss = total_loss / max(1, n_batches)
        if epoch % 5 == 0 or epoch == 1:
            print(f"  Epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  "
                  f"lr={scheduler.get_last_lr()[0]:.2e}")

        if avg_loss < best_loss:
            best_loss = avg_loss
            if save_path:
                torch.save(model.state_dict(), save_path)

    model = model.cpu()
    model.eval()
    print(f"  Training done. Best loss: {best_loss:.4f}")
    return model, copy_vocab


def evaluate_copy_mechanism(model, copy_vocab, dataset, device,
                             split='test', batch_size=64,
                             max_queries=None, alpha=0.1):
    """
    Evaluate copy mechanism with hybrid frequency scoring.
    alpha: weight for frequency baseline (0=pure copy, 1=pure frequency)
    """
    from synth_tkg.eval.metrics import mrr_from_ranks, hits_at_k, compute_rank
    from collections import defaultdict

    queries = getattr(dataset, split)
    if max_queries:
        queries = queries[:max_queries]
    Q = len(queries)

    timestamps    = sorted(set(t for (_, _, _, t) in dataset.train))
    time2idx      = {t: i + 1 for i, t in enumerate(timestamps)}
    entity_list   = list(dataset.entities.values())
    E             = len(entity_list)
    entity_to_col = {eid: i for i, eid in enumerate(entity_list)}
    max_t         = max(timestamps) if timestamps else 1

    print(f"  Building copy vocab matrix ({Q} queries x {E} entities)...")
    # Build copy vocabulary matrix for all queries
    copy_vocab_matrix = torch.zeros(Q, E, dtype=torch.float32)
    for i, (s, r, o_gt, t) in enumerate(queries):
        sr_vocab = copy_vocab.get((s, r), set())
        for obj in sr_vocab:
            col = entity_to_col.get(obj, -1)
            if col >= 0:
                copy_vocab_matrix[i, col] = 1.0

    # Build query tensors
    subjects  = torch.tensor(
        [min(s, dataset.num_entities) for (s,r,o,t) in queries], dtype=torch.long)
    relations = torch.tensor(
        [r for (s,r,o,t) in queries], dtype=torch.long)
    times     = torch.tensor(
        [time2idx.get(t, 0) for (s,r,o,t) in queries], dtype=torch.long)
    all_eids  = torch.tensor(entity_list, dtype=torch.long)

    model = model.to(device)
    print(f"  Scoring {Q} x {E} on {device}...")
    score_matrix = model.score_all_batched(
        subjects=subjects, relations=relations, times=times,
        all_entity_ids=all_eids, copy_vocab=copy_vocab_matrix,
        device=device, batch_size=batch_size,
    )  # (Q, E) on CPU

    # Add frequency signal
    print(f"  Adding frequency signal (alpha={alpha})...")
    freq_index = defaultdict(lambda: defaultdict(float))
    for (s, r, o, t) in dataset.train:
        freq_index[(s,r)][entity_to_col.get(o,-1)] += 1.0 + 0.5*(t/max_t)

    freq_matrix = torch.zeros(Q, E, dtype=torch.float32)
    for i, (s, r, o_gt, t) in enumerate(queries):
        for col, val in freq_index.get((s,r), {}).items():
            if col >= 0:
                freq_matrix[i, col] = val

    # Normalise frequency
    f_min = freq_matrix.min(1, keepdim=True).values
    f_max = freq_matrix.max(1, keepdim=True).values
    freq_norm = (freq_matrix - f_min) / (f_max - f_min + 1e-8)

    # Normalise copy+gen scores
    s_min = score_matrix.min(1, keepdim=True).values
    s_max = score_matrix.max(1, keepdim=True).values
    score_norm = (score_matrix - s_min) / (s_max - s_min + 1e-8)

    # Hybrid
    hybrid = (1-alpha) * score_norm + alpha * freq_norm

    # Rank on GPU in chunks
    print(f"  Ranking...")
    device_h = torch.device(f"cuda:0" if torch.cuda.is_available() else "cpu")
    chunk = 512
    ranks = []
    for q_start in range(0, Q, chunk):
        q_end = min(q_start + chunk, Q)
        h     = hybrid[q_start:q_end].to(device_h)
        sorted_cols = torch.argsort(h, dim=1, descending=True)
        for j, (s,r,o_gt,t) in enumerate(queries[q_start:q_end]):
            gt_col = entity_to_col.get(o_gt, -1)
            if gt_col < 0:
                ranks.append(E + 1)
                continue
            pos = (sorted_cols[j] == gt_col).nonzero(as_tuple=True)
            ranks.append(pos[0][0].item() + 1 if len(pos[0]) > 0 else E + 1)

    return {
        "ranks":  ranks,
        "mrr":    mrr_from_ranks(ranks),
        "hits1":  hits_at_k(ranks, 1),
        "hits3":  hits_at_k(ranks, 3),
        "hits10": hits_at_k(ranks, 10),
        "n":      Q,
    }
