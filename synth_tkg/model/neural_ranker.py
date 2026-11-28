"""
Neural Re-Ranker for Synth-TKG — fully GPU batched training + evaluation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Dict, List, Optional, Tuple
import numpy as np


class TKGNeuralRanker(nn.Module):
    def __init__(self, num_entities, num_relations, num_timestamps,
                 embed_dim=200, hidden_dim=400, dropout=0.2):
        super().__init__()
        self.embed_dim      = embed_dim
        self.num_entities   = num_entities
        self.num_relations  = num_relations
        self.num_timestamps = num_timestamps

        self.entity_embed   = nn.Embedding(num_entities   + 1, embed_dim, padding_idx=0)
        self.relation_embed = nn.Embedding(num_relations  + 1, embed_dim, padding_idx=0)
        self.time_embed     = nn.Embedding(num_timestamps + 1, embed_dim, padding_idx=0)

        self.scorer = nn.Sequential(
            nn.Linear(embed_dim * 4, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.time2idx: Dict[int, int] = {}
        self._init_weights()

    def _init_weights(self):
        nn.init.xavier_uniform_(self.entity_embed.weight)
        nn.init.xavier_uniform_(self.relation_embed.weight)
        nn.init.xavier_uniform_(self.time_embed.weight)
        for layer in self.scorer:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def set_time_mapping(self, timestamps):
        self.time2idx = {t: i + 1 for i, t in enumerate(sorted(timestamps))}

    def map_time(self, t):
        return self.time2idx.get(t, 0)

    def _safe_entity(self, x):
        return x.clamp(0, self.num_entities)

    def _safe_relation(self, x):
        return x.clamp(0, self.num_relations)

    def _safe_time(self, x):
        return x.clamp(0, self.num_timestamps)

    def forward(self, subjects, relations, objects, times):
        e_s = self.entity_embed(self._safe_entity(subjects))
        e_r = self.relation_embed(self._safe_relation(relations))
        e_o = self.entity_embed(self._safe_entity(objects))
        e_t = self.time_embed(self._safe_time(times))
        x   = torch.cat([e_s, e_r, e_o, e_t], dim=-1)
        return self.scorer(x).squeeze(-1)

    def score_all_entities_batched(
        self,
        subjects:   torch.Tensor,   # (Q,)  query subjects
        relations:  torch.Tensor,   # (Q,)  query relations
        times:      torch.Tensor,   # (Q,)  query timestamps (already mapped)
        all_entity_ids: torch.Tensor,  # (E,)  all entity ids
        device:     torch.device,
        batch_size: int = 512,       # queries per GPU batch
    ) -> torch.Tensor:               # (Q, E) scores
        """
        Score ALL entities for ALL queries in batches on GPU.
        Returns a (num_queries, num_entities) score matrix.
        """
        Q = subjects.size(0)
        E = all_entity_ids.size(0)
        scores_out = torch.zeros(Q, E, device="cpu")

        self.eval()
        with torch.no_grad():
            for q_start in range(0, Q, batch_size):
                q_end = min(q_start + batch_size, Q)
                q_len = q_end - q_start

                # (q_len,) -> (q_len, E)
                s_q = subjects[q_start:q_end].to(device)    # (q_len,)
                r_q = relations[q_start:q_end].to(device)   # (q_len,)
                t_q = times[q_start:q_end].to(device)       # (q_len,)
                e   = all_entity_ids.to(device)             # (E,)

                # Expand to (q_len, E)
                s_exp = s_q.unsqueeze(1).expand(q_len, E)
                r_exp = r_q.unsqueeze(1).expand(q_len, E)
                t_exp = t_q.unsqueeze(1).expand(q_len, E)
                e_exp = e.unsqueeze(0).expand(q_len, E)

                # Flatten to (q_len*E,), score, reshape
                with torch.amp.autocast("cuda", enabled=(device.type == "cuda")):
                    batch_scores = self.forward(
                        s_exp.reshape(-1), r_exp.reshape(-1),
                        e_exp.reshape(-1), t_exp.reshape(-1),
                    ).view(q_len, E)

                scores_out[q_start:q_end] = batch_scores.cpu()

        return scores_out  # (Q, E)


class TKGEvalDataset(Dataset):
    """Dataset of test queries for GPU-batched evaluation."""
    def __init__(self, queries, time2idx, num_entities, num_relations):
        self.queries      = queries
        self.time2idx     = time2idx
        self.num_entities = num_entities

    def __len__(self):
        return len(self.queries)

    def __getitem__(self, idx):
        s, r, o, t = self.queries[idx]
        t_idx = self.time2idx.get(t, 0)
        return {
            "s":    torch.tensor(min(s, self.num_entities),     dtype=torch.long),
            "r":    torch.tensor(r,                              dtype=torch.long),
            "o_gt": torch.tensor(min(o, self.num_entities),     dtype=torch.long),
            "t":    torch.tensor(t_idx,                         dtype=torch.long),
            "idx":  torch.tensor(idx,                           dtype=torch.long),
        }


class TKGTrainDataset(Dataset):
    def __init__(self, facts, num_entities, time2idx, neg_ratio=10):
        self.facts        = facts
        self.num_entities = num_entities
        self.time2idx     = time2idx
        self.neg_ratio    = neg_ratio
        self.fact_set     = set((s, r, o, t) for (s, r, o, t) in facts)

    def __len__(self):
        return len(self.facts)

    def __getitem__(self, idx):
        s, r, o, t = self.facts[idx]
        s = min(s, self.num_entities - 1)
        o = min(o, self.num_entities - 1)
        t_idx = self.time2idx.get(t, 0)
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
        }


def train_neural_ranker(dataset, gpu_id=0, embed_dim=200, hidden_dim=400,
                        batch_size=1024, epochs=20, lr=1e-3,
                        neg_ratio=10, save_path=None):
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    print(f"  Device: {device}")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(gpu_id)
        print(f"  GPU: {props.name}  ({props.total_memory // 1024**3} GB)")

    timestamps = sorted(set(t for (_, _, _, t) in dataset.train))
    time2idx   = {t: i + 1 for i, t in enumerate(timestamps)}

    model = TKGNeuralRanker(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        num_timestamps=len(timestamps),
        embed_dim=embed_dim, hidden_dim=hidden_dim,
    )
    model.set_time_mapping(timestamps)
    model = model.to(device)

    pin = torch.cuda.is_available()
    num_workers = 4 if torch.cuda.is_available() else 0

    train_ds = TKGTrainDataset(dataset.train, dataset.num_entities, time2idx, neg_ratio)
    loader   = DataLoader(train_ds, batch_size=batch_size, shuffle=True,
                          num_workers=num_workers, pin_memory=pin)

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
                pos_scores = model(s, r, o, t)
                s_exp = s.unsqueeze(1).expand(B, K).reshape(B * K)
                r_exp = r.unsqueeze(1).expand(B, K).reshape(B * K)
                t_exp = t.unsqueeze(1).expand(B, K).reshape(B * K)
                neg_scores = model(s_exp, r_exp,
                                   neg_o.reshape(B * K), t_exp).view(B, K)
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
    return model


def gpu_evaluate(
    model:       TKGNeuralRanker,
    dataset,
    device:      torch.device,
    split:       str   = "test",
    batch_size:  int   = 256,
    max_queries: Optional[int] = None,
) -> Dict:
    """
    Fully GPU-batched evaluation.
    Scores all entities for all queries in large batches on GPU.
    Returns dict with ranks for MRR/Hits computation.
    """
    from synth_tkg.eval.metrics import mrr_from_ranks, hits_at_k, compute_rank

    queries = getattr(dataset, split)
    if max_queries:
        queries = queries[:max_queries]

    timestamps = sorted(set(t for (_, _, _, t) in dataset.train))
    time2idx   = {t: i + 1 for i, t in enumerate(timestamps)}

    # All entity ids as a tensor
    all_entity_ids = torch.tensor(
        list(dataset.entities.values()), dtype=torch.long
    )
    E = all_entity_ids.size(0)

    # Build query tensors
    subjects  = torch.tensor([min(s, dataset.num_entities) for (s,r,o,t) in queries], dtype=torch.long)
    relations = torch.tensor([r for (s,r,o,t) in queries], dtype=torch.long)
    times     = torch.tensor([time2idx.get(t, 0) for (s,r,o,t) in queries], dtype=torch.long)
    gt_objects = [o for (s,r,o,t) in queries]

    print(f"  GPU evaluation: {len(queries)} queries x {E} entities")
    print(f"  Batch size: {batch_size} queries per GPU batch")

    # Score everything on GPU in batches
    model = model.to(device)
    score_matrix = model.score_all_entities_batched(
        subjects=subjects,
        relations=relations,
        times=times,
        all_entity_ids=all_entity_ids,
        device=device,
        batch_size=batch_size,
    )  # (Q, E)

    print(f"  Scoring done. Computing ranks...")

    # Convert to entity-id-indexed ranking
    entity_list = list(dataset.entities.values())
    entity_to_col = {eid: i for i, eid in enumerate(entity_list)}

    ranks = []
    for i, o_gt in enumerate(gt_objects):
        row      = score_matrix[i]                    # (E,)
        sorted_cols = torch.argsort(row, descending=True).tolist()
        sorted_entities = [entity_list[c] for c in sorted_cols]
        rank = compute_rank(sorted_entities, o_gt)
        ranks.append(rank)

    return {
        "ranks":    ranks,
        "mrr":      mrr_from_ranks(ranks),
        "hits1":    hits_at_k(ranks, 1),
        "hits3":    hits_at_k(ranks, 3),
        "hits10":   hits_at_k(ranks, 10),
        "n":        len(ranks),
    }


def load_neural_ranker(path, dataset, gpu_id=0, embed_dim=200, hidden_dim=400):
    timestamps = sorted(set(t for (_, _, _, t) in dataset.train))
    model = TKGNeuralRanker(
        num_entities=dataset.num_entities,
        num_relations=dataset.num_relations,
        num_timestamps=len(timestamps),
        embed_dim=embed_dim, hidden_dim=hidden_dim,
    )
    model.set_time_mapping(timestamps)
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    device = torch.device(f"cuda:{gpu_id}" if torch.cuda.is_available() else "cpu")
    model  = model.to(device)
    model.eval()
    print(f"  Loaded {path} -> {device}")
    return model, device


def gpu_evaluate_hybrid(
    model,
    dataset,
    device,
    split:       str   = "test",
    batch_size:  int   = 256,
    max_queries: int   = None,
    alpha:       float = 0.1,
):
    """
    Hybrid evaluation:
      - Neural scoring: fully on GPU (batched)
      - Frequency scoring: CPU sparse lookup (tiny memory)
      - Normalisation + ranking: GPU
    """
    from synth_tkg.eval.metrics import mrr_from_ranks, hits_at_k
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
    num_e         = dataset.num_entities
    max_t         = max((t for (_, _, _, t) in dataset.train), default=1)

    # ── Step 1: CPU sparse frequency index (O(train_facts) memory) ───────
    print(f"  Building sparse frequency index (CPU)...")
    freq_idx    = defaultdict(lambda: defaultdict(float))
    for (s, r, o, t) in dataset.train:
        col = entity_to_col.get(o, -1)
        if col >= 0:
            freq_idx[(s, r)][col] += 1.0 + 0.5 * (t / max_t)

    # ── Step 2: Neural scoring on GPU ─────────────────────────────────────
    subjects  = torch.tensor(
        [min(s, num_e) for (s,r,o,t) in queries], dtype=torch.long)
    relations = torch.tensor(
        [r for (s,r,o,t) in queries], dtype=torch.long)
    times     = torch.tensor(
        [time2idx.get(t, 0) for (s,r,o,t) in queries], dtype=torch.long)
    all_eids  = torch.tensor(entity_list, dtype=torch.long)

    print(f"  Neural scoring: {Q} x {E} on GPU ({device})")
    model = model.to(device)
    # Returns (Q, E) on CPU
    neural_cpu = model.score_all_entities_batched(
        subjects=subjects, relations=relations, times=times,
        all_entity_ids=all_eids, device=device, batch_size=batch_size,
    )  # (Q, E) CPU float32

    # ── Step 3: Build freq matrix on CPU (sparse, fast) ───────────────────
    print(f"  Building frequency matrix (CPU sparse -> dense)...")
    freq_cpu = torch.zeros(Q, E, dtype=torch.float32)
    for i, (s, r, o_gt, t) in enumerate(queries):
        sr_freq = freq_idx.get((s, r), {})
        for col, val in sr_freq.items():
            freq_cpu[i, col] = val

    # ── Step 4: Normalise + hybrid + rank on GPU in chunks ────────────────
    print(f"  Hybrid ranking on GPU...")
    chunk   = min(batch_size * 4, 2048)   # queries per GPU chunk
    ranks   = []

    for q_start in range(0, Q, chunk):
        q_end = min(q_start + chunk, Q)

        n_chunk = neural_cpu[q_start:q_end].to(device)
        f_chunk = freq_cpu[q_start:q_end].to(device)

        # Normalise
        n_min = n_chunk.min(1, keepdim=True).values
        n_max = n_chunk.max(1, keepdim=True).values
        f_min = f_chunk.min(1, keepdim=True).values
        f_max = f_chunk.max(1, keepdim=True).values
        n_norm = (n_chunk - n_min) / (n_max - n_min + 1e-8)
        f_norm = (f_chunk - f_min) / (f_max - f_min + 1e-8)

        hybrid = alpha * n_norm + (1 - alpha) * f_norm   # (chunk, E)

        # Rank on GPU
        sorted_cols = torch.argsort(hybrid, dim=1, descending=True)  # (chunk, E)

        chunk_len = q_end - q_start
        gt_cols   = torch.tensor(
            [entity_to_col.get(queries[q_start+j][2], -1)
             for j in range(chunk_len)],
            dtype=torch.long, device=device)

        for j in range(chunk_len):
            gt = gt_cols[j].item()
            if gt < 0:
                ranks.append(E + 1)
                continue
            pos = (sorted_cols[j] == gt).nonzero(as_tuple=True)
            ranks.append(pos[0][0].item() + 1 if len(pos[0]) > 0 else E + 1)

    return {
        "ranks":  ranks,
        "mrr":    mrr_from_ranks(ranks),
        "hits1":  hits_at_k(ranks, 1),
        "hits3":  hits_at_k(ranks, 3),
        "hits10": hits_at_k(ranks, 10),
        "n":      Q,
        "alpha":  alpha,
    }

