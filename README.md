# Marginal Coverage Hides Cold Entities

Code for **"Marginal Coverage Hides Cold Entities: Frequency-Conditional Conformal Prediction for Temporal Knowledge Graph Forecasting"**, Amangel Bhullar and Ziad Kobti, AAAI-27 Student Abstract and Poster Program.

Split conformal prediction (CP) gives TKG forecasters a *marginal* 90% coverage guarantee. Stratifying by how often the answer entity appeared in training shows that this average hides severe under-coverage of rarely seen entities. Frequency-Mondrian CP (one threshold per frequency group) restores group coverage, at a large cost in set size.

## Main results (alpha = 0.1, seed-42 calibration/evaluation split)

| Data | CP | Rare (<10) | Few [10,50) | Warm (>=50) | All | Avg. set (% of entities) |
|---|---|---|---|---|---|---|
| GDELT | Standard | 0.061 | 0.236 | 0.921 | 0.901 | 470 (6.1) |
| GDELT | Mondrian | 0.911 | 0.902 | 0.901 | 0.901 | 4,755 (61.8) |
| ICEWS18 | Standard | 0.404 | 0.865 | 0.989 | 0.902 | 1,227 (5.3) |
| ICEWS18 | Mondrian | 0.909 | 0.899 | 0.903 | 0.903 | 12,380 (53.7) |
| WIKI | Standard | 0.713 | 0.983 | 0.998 | 0.906 | 6,005 (47.8) |
| WIKI | Mondrian | 0.901 | 0.912 | 0.900 | 0.902 | 6,954 (55.4) |

Per-group counts, 95% Wilson intervals, 10-split mean ± s.d., per-answer-group set sizes and a chronological (calibrate-on-past) split are in `results/`. Per-bin counts for Figure 1 are in `results/fig1_bins.txt`.

## Scorers

- **ICEWS18, GDELT:** copy-generation scorer (`synth_tkg/model/copy_ranker.py`), a learned mixture of a copy distribution over objects seen with (s, r) in history and a generation distribution over all entities.
- **WIKI:** embedding-based neural ranker (`synth_tkg/model/neural_ranker.py`): 200-d entity/relation/time embeddings, MLP 800→400→200→1, trained with 10 sampled negatives per fact.

Trained checkpoints are in `checkpoints/`.

## Reproduce

```bash
pip install -r requirements.txt
# 1. Put the RE-Net extrapolation splits in data/ICEWS18, data/GDELT, data/WIKI
#    (https://github.com/INK-USC/RE-Net/tree/master/data)
# 2. Score every test query against every entity once (GPU; writes scores/copy_<dataset>_{probs.npy,meta.npz})
python src/cp_valid_sets_dump.py
# 3. All camera-ready numbers (CPU, a few minutes) and Figure 1
python src/camera_ready_stats.py scores/copy_gdelt scores/copy_icews18 scores/copy_wiki
python src/make_fig_bins.py
```

The `copy_` prefix in the score file names is historical; the WIKI dump comes from the neural ranker.

## Citation

```bibtex
@inproceedings{bhullar2027marginal,
  title     = {Marginal Coverage Hides Cold Entities: Frequency-Conditional Conformal Prediction for Temporal Knowledge Graph Forecasting},
  author    = {Bhullar, Amangel and Kobti, Ziad},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence (Student Abstract and Poster Program)},
  year      = {2027}
}
```

## License

MIT
