"""Recompute CP with VALID candidate-wise Mondrian sets. Same models, seed-42 split, buckets as
conformal_copy_scores.py (ICEWS18, GDELT) and conformal_experiment/mondrian.py (WIKI)."""
import os, sys, os, json, math
from collections import Counter
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from synth_tkg.data.loader import load_from_files

device = torch.device('cuda:0')
ALPHA = 0.10
GROUPS = ['zero_shot', 'few_shot', 'warm']
OUT = "results/cp_valid_sets_dump.json"
BINS = [0, 1, 2, 5, 10, 25, 50, 200, 1000, 10**12]


def bidx(c):
    c = np.asarray(c)
    return np.where(c < 10, 0, np.where(c < 50, 1, 2))


def qlevel(n):
    return min(np.ceil((n + 1) * (1 - ALPHA)) / n, 1.0)


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def probs_copy(name, path, ckpt):
    from synth_tkg.model.copy_ranker import CopyMechanism, build_copy_vocab
    ds = load_from_files(path, name)
    ts = sorted(set(t for (_, _, _, t) in ds.train))
    model = CopyMechanism(ds.num_entities, ds.num_relations, len(ts))
    model.set_time_mapping(ts)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model = model.to(device)
    copy_vocab = build_copy_vocab(ds.train)
    obj_count = Counter(o for (_, _, o, _) in ds.train)
    q = ds.test; Q = len(q); E = ds.num_entities
    subj = torch.tensor([s for (s, _, _, _) in q], dtype=torch.long)
    rel = torch.tensor([r for (_, r, _, _) in q], dtype=torch.long)
    tim = torch.tensor([model.map_time(t) for (_, _, _, t) in q], dtype=torch.long)
    y = [o for (_, _, o, _) in q]
    cv = torch.zeros(Q, E)
    for i, (s, r, o, t) in enumerate(q):
        for obj in copy_vocab.get((s, r), set()):
            if 0 <= obj < E:
                cv[i, obj] = 1.0
    print(f"Scoring {Q} x {E} ...", flush=True)
    scores = model.score_all_batched(subj, rel, tim, torch.arange(E, dtype=torch.long),
                                     cv, device, batch_size=64)
    del cv
    return F.softmax(scores, dim=1), y, obj_count


def probs_wiki(name, path, ckpt):
    from synth_tkg.model.neural_ranker import TKGNeuralRanker
    ds = load_from_files(path, name)
    ts = sorted(set(t for (_, _, _, t) in ds.train))
    model = TKGNeuralRanker(ds.num_entities, ds.num_relations, len(ts))
    model.set_time_mapping(ts)
    model.load_state_dict(torch.load(ckpt, map_location='cpu', weights_only=True))
    model.to(device)
    obj_count = Counter(o for (_, _, o, _) in ds.train)
    subj = torch.tensor([s for (s, _, _, _) in ds.test], dtype=torch.long)
    rel = torch.tensor([r for (_, r, _, _) in ds.test], dtype=torch.long)
    tim = torch.tensor([model.map_time(t) for (_, _, _, t) in ds.test], dtype=torch.long)
    y = [o for (_, _, o, _) in ds.test]
    ids = torch.arange(ds.num_entities + 1, dtype=torch.long)
    print(f"Scoring {len(y)} x {len(ids)} ...", flush=True)
    scores = model.score_all_entities_batched(subj, rel, tim, ids, device, batch_size=256)
    return torch.softmax(scores, dim=1), y, obj_count


DATASETS = {
    'ICEWS18': (probs_copy, 'data/ICEWS18', 'checkpoints/copy_icews18.pt'),
    'GDELT':   (probs_copy, 'data/GDELT',   'checkpoints/copy_gdelt.pt'),
    'WIKI':    (probs_wiki, 'data/WIKI',    'checkpoints/wiki_gpu0.pt'),
}


def run(name, probs, y, obj_count, chunk=512):

    # --- added: save scores for cp_harness ---
    from cp_dump import save_scores as _ss
    _get = obj_count.get if hasattr(obj_count, "get") else (lambda e, d=0: int(obj_count[e]))
    _ss(f"scores/copy_{str(name).lower()}", probs, y, ent_freq=[_get(e, 0) for e in range(probs.shape[1])])
    probs = probs.cpu()
    Q, C = probs.shape
    y_t = torch.as_tensor(y, dtype=torch.long)
    freq_y = np.array([obj_count.get(o, 0) for o in y])
    g_y = bidx(freq_y)
    ent_freq = np.array([obj_count.get(e, 0) for e in range(C)])
    g_ent = bidx(ent_freq)

    idx = np.arange(Q)
    np.random.seed(42)
    np.random.shuffle(idx)
    split = Q // 2
    cal, ev = idx[:split], idx[split:]

    nc_true = (1.0 - probs[torch.arange(Q), y_t]).numpy()
    q_std = float(np.quantile(nc_true[cal], qlevel(len(cal))))
    q_g = []
    for g in range(3):
        cs = nc_true[cal][g_y[cal] == g]
        q_g.append(float(np.quantile(cs, qlevel(len(cs)))) if len(cs) >= 10 else float('inf'))

    q_g_t = torch.tensor(q_g, dtype=probs.dtype, device=device)
    thr_cand = q_g_t[torch.as_tensor(g_ent, device=device)]
    q_std_t = torch.tensor(q_std, dtype=probs.dtype, device=device)

    ev_nc, ev_g = nc_true[ev], g_y[ev]
    hit_std = ev_nc <= q_std
    hit_mon = ev_nc <= np.array(q_g)[ev_g]

    s_std, s_val, s_old = [], [], []
    for i in range(0, len(ev), chunk):
        b = torch.as_tensor(ev[i:i + chunk])
        nc = 1.0 - probs[b].to(device)
        s_std.append((nc <= q_std_t).sum(1).cpu())
        s_val.append((nc <= thr_cand[None, :]).sum(1).cpu())
        qa = q_g_t[torch.as_tensor(ev_g[i:i + chunk], device=device)][:, None]
        s_old.append((nc <= qa).sum(1).cpu())
    s_std = torch.cat(s_std).numpy(); s_val = torch.cat(s_val).numpy(); s_old = torch.cat(s_old).numpy()

    def row(m):
        n = int(m.sum())
        mean = lambda a: round(float(a[m].mean()), 1) if n else None
        return {"n": n,
                "std_cov": round(float(hit_std[m].mean()), 4) if n else None,
                "std_ci": wilson(int(hit_std[m].sum()), n),
                "mon_cov": round(float(hit_mon[m].mean()), 4) if n else None,
                "mon_ci": wilson(int(hit_mon[m].sum()), n),
                "std_set": mean(s_std), "mon_set_VALID": mean(s_val), "mon_set_OLD": mean(s_old)}

    res = {"n_entities": int(C), "alpha": ALPHA,
           "calibration": "random 50/50 split of test queries (seed 42)",
           "entities_per_group": {GROUPS[g]: int((g_ent == g).sum()) for g in range(3)},
           "q_std": q_std, "q_group": dict(zip(GROUPS, q_g)),
           "marginal": row(np.ones(len(ev), bool))}
    for g in range(3):
        res[GROUPS[g]] = row(ev_g == g)
    fy = freq_y[ev]
    res["fine_bins"] = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        m = (fy >= a) & (fy < b)
        if m.any():
            res["fine_bins"].append({"bin": f"[{a},{'inf' if b >= 10**12 else b})", "n": int(m.sum()),
                                     "std_cov": round(float(hit_std[m].mean()), 4),
                                     "mon_cov": round(float(hit_mon[m].mean()), 4),
                                     "mon_set_VALID": round(float(s_val[m].mean()), 1)})

    print(f"\n=== {name}  (|E| cols = {C}; entities per group {res['entities_per_group']}) ===")
    print(f"{'group':10s} {'n':>7s} {'std_cov':>8s} {'mon_cov':>8s} {'std_set':>9s} {'mon_VALID':>10s} {'mon_OLD':>9s}")
    for k in ['marginal'] + GROUPS:
        r = res[k]
        print(f"{k:10s} {r['n']:>7d} {str(r['std_cov']):>8s} {str(r['mon_cov']):>8s} "
              f"{str(r['std_set']):>9s} {str(r['mon_set_VALID']):>10s} {str(r['mon_set_OLD']):>9s}")
    for fb in res["fine_bins"]:
        print(f"   freq {fb['bin']:>12s} n={fb['n']:>7d} std={fb['std_cov']:.3f} mon={fb['mon_cov']:.3f} "
              f"mon_set_VALID={fb['mon_set_VALID']}")
    sys.stdout.flush()
    return res


if __name__ == '__main__':
    names = sys.argv[1:] or list(DATASETS)
    os.makedirs('final_results', exist_ok=True)
    allres = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for name in names:
        fn, path, ckpt = DATASETS[name]
        if not os.path.exists(ckpt):
            print(f"missing checkpoint {ckpt}, skipping {name}"); continue
        print(f"\n{'=' * 60}\nLoading {name} ...", flush=True)
        probs, y, obj_count = fn(name, path, ckpt)
        allres[name] = run(name, probs, y, obj_count)
        json.dump(allres, open(OUT, 'w'), indent=2)
        del probs; torch.cuda.empty_cache()
    print(f"\nSaved: {OUT}")
