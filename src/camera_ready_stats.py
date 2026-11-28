"""Camera-ready numbers for AAAI-27 SA #153 from saved scores (no retraining).
Per group (rare <10, few [10,50), warm >=50): eval n, coverage (std / Mondrian),
95% Wilson half-width, mean+-sd over 10 random 50/50 splits, CANDIDATE-WISE set
sizes averaged by answer group, % unseen, chronological-split coverage."""
import sys, json, math, time
import numpy as np
import os
A = float(os.environ.get('ALPHA', '0.1'))
NAMES = ["rare", "few", "warm"]
SEEDS = [42] + list(range(1, 10))
CH = 1024

def grp(f): return np.where(f < 10, 0, np.where(f < 50, 1, 2))
def qk(s):
    n = len(s); k = int(np.ceil((n + 1) * (1 - A)))
    return np.inf if k > n else float(np.partition(s, k - 1)[k - 1])
def wilson_hw(p, n, z=1.96):
    d = 1 + z*z/n
    return z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/d
def legacy_split(N, seed):
    np.random.seed(seed); idx = np.arange(N); np.random.shuffle(idx)
    return idx[:N//2], idx[N//2:]
def thr(s, g, cal):
    sc, gc = s[cal], g[cal]
    return qk(sc), np.array([qk(sc[gc == j]) for j in range(3)])
def cov_by_group(s, g, ev, qs, qg):
    se, ge = s[ev], g[ev]
    hs, hm = se <= qs, se <= qg[ge]
    out = {}
    for j, nm in enumerate(NAMES + ["all"]):
        m = (ge == j) if j < 3 else np.ones_like(ge, bool)
        out[nm] = dict(n=int(m.sum()), std=float(hs[m].mean()), mon=float(hm[m].mean()))
    return out

def run(prefix):
    t0 = time.time(); name = prefix.split("/")[-1]
    P = np.load(prefix + "_probs.npy", mmap_mode="r")
    m = np.load(prefix + "_meta.npz")
    y, ef = m["y"].astype(np.int64), m["ent_freq"].astype(np.int64)
    N, E = P.shape
    s = np.empty(N)
    for i in range(0, N, CH):
        r = np.asarray(P[i:i+CH], dtype=np.float64)
        s[i:i+CH] = 1.0 - r[np.arange(len(r)), y[i:i+CH]]
    g = grp(ef[y]); eg = grp(ef)
    print(f"\n######## {name} (alpha={A}): N={N} E={E}  (scores loaded {time.time()-t0:.0f}s)")

    # 10 random splits
    per = [cov_by_group(s, g, ev, *thr(s, g, cal)) for cal, ev in (legacy_split(N, sd) for sd in SEEDS)]
    res = {"name": name, "N": N, "E": E, "seed42": per[0], "multi": {}}
    print(f"{'group':6s} {'n_eval':>7s} | {'std s42':>7s} {'hw':>6s} {'mean±sd(10)':>14s} | {'mon s42':>7s} {'hw':>6s} {'mean±sd(10)':>14s}")
    for nm in NAMES + ["all"]:
        a = per[0][nm]; S = np.array([p[nm]["std"] for p in per]); M = np.array([p[nm]["mon"] for p in per])
        hs, hm = wilson_hw(a["std"], a["n"]), wilson_hw(a["mon"], a["n"])
        res["multi"][nm] = dict(std_mean=S.mean(), std_sd=S.std(ddof=1), mon_mean=M.mean(), mon_sd=M.std(ddof=1),
                                std_wilson_hw=hs, mon_wilson_hw=hm)
        print(f"{nm:6s} {a['n']:7d} | {a['std']:7.3f} {hs:6.3f} {S.mean():7.3f}±{S.std(ddof=1):.3f} | "
              f"{a['mon']:7.3f} {hm:6.3f} {M.mean():7.3f}±{M.std(ddof=1):.3f}")

    # candidate-wise set sizes, seed 42
    cal, ev = legacy_split(N, 42); qs, qg = thr(s, g, cal)
    qent = qg[eg]
    sz_s = np.empty(N, np.int64); sz_m = np.empty(N, np.int64)
    for i in range(0, N, CH):
        S_ = 1.0 - np.asarray(P[i:i+CH], dtype=np.float64)
        sz_s[i:i+CH] = (S_ <= qs).sum(1); sz_m[i:i+CH] = (S_ <= qent[None, :]).sum(1)
    ge = g[ev]; res["sizes"] = {}
    print(f"\nCandidate-wise set size (seed 42), by ANSWER group:   std        mondrian   (% of |E|)")
    for j, nm in enumerate(NAMES + ["all"]):
        mk = (ge == j) if j < 3 else np.ones_like(ge, bool)
        a, b = sz_s[ev][mk].mean(), sz_m[ev][mk].mean()
        res["sizes"][nm] = dict(std=a, mon=b)
        print(f"  {nm:6s} {a:10.0f} {b:10.0f}   ({100*b/E:.1f}%)")

    # unseen
    rare_ent = ef < 10; rare_q = g == 0
    res["unseen"] = dict(rare_share_of_vocab=float(rare_ent.mean()),
                         unseen_share_of_rare_entities=float((ef[rare_ent] == 0).mean()),
                         unseen_share_of_rare_answers=float((ef[y][rare_q] == 0).mean()) if rare_q.any() else None)
    print(f"\nRare entities = {100*rare_ent.mean():.1f}% of vocab; unseen = {100*res['unseen']['unseen_share_of_rare_entities']:.1f}% "
          f"of rare entities and {100*(res['unseen']['unseen_share_of_rare_answers'] or 0):.1f}% of rare-answer queries")

    # chronological split: calibrate on earlier half of test timestamps
    if "ts" in m.files:
        ts = m["ts"]; ti = np.unique(ts); cut = ti[len(ti)//2]
        cal, ev = np.where(ts < cut)[0], np.where(ts >= cut)[0]
        ch = cov_by_group(s, g, ev, *thr(s, g, cal)); res["chrono"] = ch
        print("\nChronological (cal = first half of timestamps):  group  n   std   mondrian")
        for nm in NAMES + ["all"]:
            print(f"  {nm:6s} {ch[nm]['n']:7d} {ch[nm]['std']:6.3f} {ch[nm]['mon']:6.3f}")
    else:
        print("\n(no ts in meta: chronological split skipped)")
    json.dump(res, open(f"final_results/camera_ready_{name}" + ("" if A == 0.1 else f"_a{A}") + ".json", "w"), indent=1, default=float)
    print(f"[saved final_results/camera_ready_{name}.json, {time.time()-t0:.0f}s]")

for p in sys.argv[1:]: run(p)
