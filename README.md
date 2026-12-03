# Adaptive LoRA Merging for Efficient Domain Incremental Learning

**Eric Nuertey Coleman**\*, Luigi Quarantiello\*, Julio Hurtado, Vincenzo Lomonaco
University of Pisa · University of Warwick · \*equal contribution

NeurIPS 2024 Workshop on Adaptive Foundation Models ·
[Paper](https://openreview.net/forum?id=tlB5eonGEk) ·
[Workshop page](https://neurips.cc/virtual/2024/104897) ·
[Poster](paper/ALM_NeurIPS2024_AFM_poster.png)

## Summary

Merging LoRA adapters is a cheap way to combine what a model learned on different domains, but
merging methods (task arithmetic, TIES, DARE-TIES) weight the adapters with fixed coefficients
chosen by hand. In domain-incremental learning, where the same classes arrive in new domains over
time, a wrong choice of weights costs a lot of accuracy. Adaptive LoRA Merging learns the merging
coefficients instead: it trains one LoRA adapter per domain and, after each domain, learns how much
each adapter should count from a memory buffer with as little as one sample per class. On PACS and
OfficeHome it matches or beats fixed-weight merging without manual weight selection.

## Method

![Method](figures/alm_method.png)

For each domain D_k in the sequence (Algorithm 1 of the paper):

1. Train a LoRA adapter A_k (W = W0 + BA) on D_k.
2. Add a coefficient for A_k. Each adapter's coefficient is
   α_i = σ(c_i) · b, with a shared scale b = 1 + (b_max − 1) · σ(b_raw),
   so 0 < α_i < b_max. b_max is the only new hyperparameter.
3. Build a balanced buffer from D_1 … D_k (a few samples per class from each domain) and learn
   c and b_raw by minimising the cross-entropy of the model with the merged adapters,
   M(x; Σ_i α_i A_i).
4. Merge the adapters with the learned α (task arithmetic, TIES or DARE-TIES) and test on every
   domain seen so far.

## Results

Average accuracy (%) after the last domain, ViT-B/16, 3 runs, with one sample per class in the
buffer (Table 1 of the paper): this reimplementation, with the paper's numbers in brackets.

| | Merge | W = 1 | W = 3 | W = 5 | b_max = 1 | b_max = 3 | b_max = 5 |
|---|---|---|---|---|---|---|---|
| PACS | Task Arithmetic | 37.6 (29.2) | 14.4 (11.4) | 13.6 (13.3) | 81.0 (76.5) | 39.4 (29.7) | 21.6 (17.8) |
| | TIES | 79.7 (82.4) | 42.1 (25.2) | 18.4 (16.1) | 57.7 (62.6) | 79.4 (**82.6**) | 82.3 (80.4) |
| | DARE TIES | 20.3 (20.4) | 38.5 (42.6) | 55.9 (63.3) | 16.6 (16.4) | 20.2 (20.4) | 24.6 (25.0) |
| OfficeHome | Task Arithmetic | 1.8 (1.8) | 1.5 (1.5) | 1.6 (1.8) | 17.1 (42.1) | 2.1 (2.2) | 1.2 (1.6) |
| | TIES | 62.7 (**66.8**) | 2.5 (2.2) | 1.5 (2.2) | 26.7 (24.9) | 61.0 (63.0) | 50.9 (62.7) |
| | DARE TIES | 2.5 (2.7) | 11.5 (13.5) | 28.2 (34.1) | 1.6 (1.7) | 2.3 (2.7) | 3.5 (3.2) |

A wrong fixed weight costs a lot of accuracy, while TIES with adaptive coefficients stays near the
best fixed weight for b_max ≥ 3 without choosing one. With five samples per class the picture is
the same (Table 2). The learned weights follow how hard each domain is (paper, Table 3: PACS,
TIES, five samples per class, b_max = 3):

| Domains learned | α Photo | α Cartoon | α Sketch | α Art | Acc. Photo | Acc. Cartoon | Acc. Sketch | Acc. Art |
|---|---|---|---|---|---|---|---|---|
| 1 | 1.09 | | | | 100.00 | | | |
| 2 | 0.94 | 1.08 | | | 98.98 | 90.36 | | |
| 3 | 0.88 | 1.05 | 1.01 | | 96.05 | 86.60 | 85.19 | |
| 4 | 0.85 | 1.07 | 1.02 | 0.86 | 97.72 | 80.72 | 76.23 | 87.40 |

In the reimplementation the learned weights stay closer together (0.93-0.95 after four domains)
and Cartoon and Sketch end lower (69.6 and 63.3). `python scripts/summarize.py --paper` prints all
three tables; [RECOVERY.md](RECOVERY.md) describes how the details the paper leaves open were settled.

## Code

The code in `src/alm` reimplements the method from the paper (see
[RECOVERY.md](RECOVERY.md) for the details the paper does not state and where they come from).

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
ln -s /path/to/datasets data       # data/PACS/<domain>/<class>/*.jpg, data/office_home/...
python main.py --config configs/pacs.yaml --seed 1 --out results/main/pacs/seed1
scripts/run_all.sh                 # PACS and OfficeHome, seeds 1, 10, 42, in results/main
python scripts/summarize.py        # accuracy on every domain after each new one (--paper: Tables 1-3)
python -m pytest tests
```

One run trains the four adapters of a dataset once and evaluates every setting of Tables 1-3 on
them: fixed W ∈ {1, 3, 5}, and b_max ∈ {1, 3, 5} with 1 and 5 samples per class, each merged with
task arithmetic, TIES and DARE-TIES.

| Path | Contents |
|---|---|
| `src/alm/data.py` | PACS and OfficeHome, the 80/20 split of each class, the balanced buffer |
| `src/alm/model.py` | LoRA adapters, the coefficient learner, the weighted forward used to learn it, the merges |
| `src/alm/train.py` | the domain-incremental loop (Algorithm 1) |
| `configs/` | PACS, OfficeHome, and a quick CPU check (`smoke.yaml`) |
| `scripts/` | `run_all.sh` (all runs of one setup), `summarize.py` (accuracy grids; the paper's tables with `--paper`) |
