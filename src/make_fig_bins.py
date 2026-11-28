"""Fig. 1 for AAAI-27 SA #153: coverage by fine answer-frequency bin, standard vs frequency-Mondrian CP."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
A, CH = 0.1, 1024
EDGES = [0, 1, 5, 10, 25, 50, 200, 1000, np.inf]          # group boundaries at 10 and 50
LABELS = ["0", "1-4", "5-9", "10-24", "25-49", "50-199", "200-999", "1k+"]
TICKS = {0: "0", 2.5: "10", 4.5: "50", 7: "1k+"}               # bins starting at 0 / 10 / 50 / 1000
DS = [("GDELT", "scores/copy_gdelt"), ("ICEWS18", "scores/copy_icews18"), ("WIKI", "scores/copy_wiki")]
MIN_N = 30

def grp(f): return np.where(f < 10, 0, np.where(f < 50, 1, 2))
def qk(s):
    n = len(s); k = int(np.ceil((n + 1) * (1 - A)))
    return np.inf if k > n else float(np.partition(s, k - 1)[k - 1])

def load(prefix):
    P = np.load(prefix + "_probs.npy", mmap_mode="r"); m = np.load(prefix + "_meta.npz")
    y, ef = m["y"].astype(np.int64), m["ent_freq"].astype(np.int64)
    s = np.empty(len(y))
    for i in range(0, len(y), CH):
        r = np.asarray(P[i:i+CH], dtype=np.float64); s[i:i+CH] = 1 - r[np.arange(len(r)), y[i:i+CH]]
    return s, ef[y]

plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "Nimbus Roman", "DejaVu Serif"],
                     "font.size": 9, "axes.titlesize": 9, "axes.labelsize": 9, "xtick.labelsize": 8,
                     "ytick.labelsize": 8, "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42})
fig, axes = plt.subplots(1, 3, figsize=(3.33, 1.75), sharey=True)
x = np.arange(len(LABELS))
for ax, (name, prefix) in zip(axes, DS):
    s, f = load(prefix); g = grp(f); N = len(s)
    np.random.seed(42); idx = np.arange(N); np.random.shuffle(idx); cal, ev = idx[:N//2], idx[N//2:]
    qs = qk(s[cal]); qg = np.array([qk(s[cal][g[cal] == j]) for j in range(3)])
    se, fe, ge = s[ev], f[ev], g[ev]
    hs, hm = se <= qs, se <= qg[ge]
    b = np.digitize(fe, EDGES[1:-1])
    cs, cm = np.full(len(x), np.nan), np.full(len(x), np.nan)
    print(f"\n{name}: bin  n  std  mondrian")
    for k in x:
        mk = b == k; n = int(mk.sum())
        if n >= MIN_N: cs[k], cm[k] = hs[mk].mean(), hm[mk].mean()
        print(f"  {LABELS[k]:8s} {n:7d} {hs[mk].mean() if n else float('nan'):.3f} {hm[mk].mean() if n else float('nan'):.3f}")
    for k in (3, 5): ax.axvline(k - 0.5, color="0.6", lw=0.6, zorder=0)
    ax.axhline(0.9, color="0.3", lw=0.6, ls=":", zorder=0)
    ax.plot(x, cs, "--s", color="#d95f02", ms=2.5, lw=1.0, label="Standard split CP")
    ax.plot(x, cm, "-o", color="#1f5fa8", ms=2.5, lw=1.0, label="Frequency-Mondrian CP")
    if name == "GDELT" and not np.isnan(cm[5]):
        ax.annotate(f"{cm[5]:.2f}", (5, cm[5]), xytext=(5.4, cm[5] - 0.17), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color="0.3"))
    ax.set_title(name, pad=2); ax.set_xticks(list(TICKS)); ax.set_xticklabels(list(TICKS.values()))
    ax.set_xlim(-0.5, len(x) - 0.5); ax.set_ylim(0, 1.04); ax.set_yticks([0, 0.5, 0.9])
    ax.tick_params(length=2, pad=1.5)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
axes[0].set_ylabel("Coverage")
fig.supxlabel("Answer's training frequency", fontsize=9, y=0.165)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 0.0), handlelength=2.2, columnspacing=1.2)
fig.subplots_adjust(left=0.12, right=0.99, top=0.88, bottom=0.36, wspace=0.12)
fig.savefig("figures/fig_bins.pdf"); fig.savefig("figures/fig_bins.png", dpi=300)
print("\nsaved figures/fig_bins.pdf and figures/fig_bins.png")
