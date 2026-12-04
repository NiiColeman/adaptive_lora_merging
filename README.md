# Adaptive LoRA Merging for Efficient Domain Incremental Learning

**Eric Nuertey Coleman**\*, Luigi Quarantiello\*, Julio Hurtado, Vincenzo Lomonaco
University of Pisa · University of Warwick · \*equal contribution

NeurIPS 2024 Workshop on Adaptive Foundation Models ·
[Paper](https://openreview.net/forum?id=tlB5eonGEk) ([PDF](paper/ALM_NeurIPS2024_AFM.pdf)) ·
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

This implementation trains one classifier shared by all domains, as in L2P: it is trained with
each new adapter (the logits of classes absent from the current domain are masked out during
training, not at test time) and it is not merged. LoRA (rank 8) is on the attention and MLP layers.
With the classifier inside each adapter, which is how the paper's numbers were obtained, every
merge also merges the classifiers; that setting is reproduced [below](#paper-reproduction).

## Results

ViT-B/16 pretrained on ImageNet, mean of 3 runs (seeds 1, 10, 42), accuracy in %.

### PACS and OfficeHome

**Accuracy on every domain as new domains arrive.** TIES with learned coefficients (one sample per
class, b_max = 3); row k is the merged model after learning domain k.

| PACS, after learning | Photo | Cartoon | Sketch | Art | Avg |
|---|---|---|---|---|---|
| Photo | 99.3 | | | | 99.3 |
| Cartoon | 98.9 | 89.0 | | | 93.9 |
| Sketch | 98.7 | 87.1 | 83.5 | | 89.8 |
| Art | 99.4 | 86.6 | 82.9 | 94.5 | **90.8** |

| OfficeHome, after learning | Art | Clipart | Product | Real World | Avg |
|---|---|---|---|---|---|
| Art | 80.1 | | | | 80.1 |
| Clipart | 79.9 | 74.8 | | | 77.4 |
| Product | 80.2 | 72.1 | 90.5 | | 80.9 |
| Real World | 80.9 | 70.1 | 90.4 | 90.7 | **83.0** |

Old domains barely drop when new ones are learned: the average forgetting is 1.0 points on PACS and
1.4 on OfficeHome.

**Every setting.** Final average accuracy, with the average forgetting in brackets.

| Setting | PACS Task Arithmetic | PACS TIES | PACS DARE-TIES | OfficeHome Task Arithmetic | OfficeHome TIES | OfficeHome DARE-TIES |
|---|---|---|---|---|---|---|
| fixed W = 1 | 53.4 (25.9) | 91.3 (0.6) | 72.1 (-0.9) | 15.0 (48.0) | 83.7 (0.8) | 76.8 (0.9) |
| fixed W = 3 | 14.6 (15.0) | 58.7 (11.9) | 78.2 (-1.8) | 1.5 (0.9) | 22.2 (11.3) | 79.7 (-0.9) |
| fixed W = 5 | 14.5 (-0.4) | 18.2 (12.5) | 83.2 (-0.8) | 1.5 (0.3) | 2.9 (0.3) | 80.8 (-0.1) |
| learned, 1 sample per class, b_max = 1 | 87.5 (4.8) | 84.6 (0.6) | 70.2 (-0.8) | 80.8 (4.0) | 81.5 (0.3) | 75.6 (-0.4) |
| learned, 1 sample per class, b_max = 3 | 56.3 (23.8) | 90.8 (1.0) | 71.9 (-0.8) | 55.6 (20.5) | 83.0 (1.4) | 76.2 (1.2) |
| learned, 1 sample per class, b_max = 5 | 29.3 (39.3) | 91.7 (1.4) | 73.4 (-0.6) | 27.0 (22.4) | 83.4 (1.6) | 76.5 (-0.1) |
| learned, 5 samples per class, b_max = 1 | 88.4 (4.1) | 84.6 (0.7) | 70.1 (-0.6) | 83.6 (0.9) | 81.0 (0.8) | 75.3 (0.1) |
| learned, 5 samples per class, b_max = 3 | 66.5 (16.2) | 89.6 (2.1) | 71.5 (-0.6) | 83.1 (0.9) | 80.9 (2.9) | 75.4 (1.7) |
| learned, 5 samples per class, b_max = 5 | 44.2 (25.9) | 91.9 (1.7) | 72.7 (-0.6) | 82.1 (-0.5) | 80.9 (3.8) | 75.4 (1.4) |

A fixed weight above 1 breaks Task Arithmetic and TIES. With learned coefficients and b_max ≥ 3,
TIES stays within three points of its best fixed weight (PACS 89.6-91.9 against 91.3, OfficeHome
80.9-83.4 against 83.7), so no weight has to be chosen by hand.
Task Arithmetic works only when the learned weights stay small (b_max = 1, or five samples per class
on OfficeHome). DARE-TIES forgets nothing but learns each new domain poorly, because PEFT's DARE
drops 80% of each update without rescaling the rest.

**Learned coefficients.** α of each domain's adapter after the last domain (five samples per class,
b_max = 3), next to the accuracy of that domain's adapter alone:

| PACS | Photo | Cartoon | Sketch | Art |
|---|---|---|---|---|
| α | 0.81 | 0.80 | 0.84 | 0.87 |
| adapter alone | 99.3 | 95.8 | 93.2 | 97.9 |

| OfficeHome | Art | Clipart | Product | Real World |
|---|---|---|---|---|
| α | 0.31 | 0.46 | 0.34 | 0.48 |
| adapter alone | 80.1 | 83.3 | 94.0 | 90.6 |

All weights shrink as adapters are added, and the newest domain keeps the highest. Among the earlier
domains, the one least like the others keeps more weight: Sketch on PACS and, clearly, Clipart on
OfficeHome. `python scripts/summarize.py --setting SPC=5,b_max=3.0` prints the weights after every
domain.

### DomainNet

Six domains (clipart, infograph, painting, quickdraw, real, sketch), 345 classes, the official
train/test lists. To keep the runs short, only fixed W = 1 and b_max ∈ {1, 3} were evaluated.

| Setting | Task Arithmetic | TIES | DARE-TIES |
|---|---|---|---|
| fixed W = 1 | 0.3 (19.5) | 30.1 (22.6) | 40.4 (7.7) |
| learned, 1 sample per class, b_max = 1 | 51.7 (8.7) | 44.0 (8.9) | 38.0 (8.0) |
| learned, 1 sample per class, b_max = 3 | 51.8 (8.9) | 44.0 (10.1) | 37.9 (8.5) |
| learned, 5 samples per class, b_max = 1 | **55.2** (6.7) | 41.7 (10.5) | 37.5 (8.5) |
| learned, 5 samples per class, b_max = 3 | **55.2** (6.9) | 41.6 (10.7) | 37.5 (8.6) |

Final average accuracy, with the average forgetting in brackets. Each domain's adapter alone, on its
own domain, averages 70.4. Here the learned coefficients matter most: with W = 1 Task Arithmetic
collapses, while with learned coefficients it is the best merge. TIES and DARE-TIES fail on
quickdraw (8.9 and 1.7 right after learning it, with one sample per class and b_max = 3).

| Task Arithmetic, 5 samples per class, b_max = 3, after learning | Clipart | Infograph | Painting | Quickdraw | Real | Sketch | Avg |
|---|---|---|---|---|---|---|---|
| Clipart | 79.6 | | | | | | 79.6 |
| Infograph | 65.5 | 40.1 | | | | | 52.8 |
| Painting | 62.2 | 37.8 | 66.7 | | | | 55.6 |
| Quickdraw | 62.4 | 28.2 | 57.4 | 38.3 | | | 46.6 |
| Real | 63.2 | 28.2 | 58.2 | 35.2 | 80.2 | | 53.0 |
| Sketch | 66.8 | 28.4 | 60.5 | 35.2 | 79.5 | 60.8 | 55.2 |

| α after the last domain | Clipart | Infograph | Painting | Quickdraw | Real | Sketch |
|---|---|---|---|---|---|---|
| α | 0.01 | 0.23 | 0.06 | **0.34** | 0.01 | 0.17 |
| adapter alone | 79.6 | 43.1 | 74.8 | 68.2 | 85.9 | 70.7 |

The weights follow how hard each domain is for the pretrained model: quickdraw and infograph, the two
hardest, keep the largest weights, while real and clipart fall to about 0.01. Real keeps its accuracy
(79.5 of 80.2) without its adapter; clipart drops from 79.6 to 66.8.

### Paper reproduction

With the classifier as a LoRA target inside each adapter and coefficient learning rate 1e-3, the
reimplementation reproduces Table 1 of the paper (one sample per class; the paper's numbers in
brackets):

| | Merge | W = 1 | W = 3 | W = 5 | b_max = 1 | b_max = 3 | b_max = 5 |
|---|---|---|---|---|---|---|---|
| PACS | Task Arithmetic | 37.6 (29.2) | 14.4 (11.4) | 13.6 (13.3) | 81.0 (76.5) | 39.4 (29.7) | 21.6 (17.8) |
| | TIES | 79.7 (82.4) | 42.1 (25.2) | 18.4 (16.1) | 57.7 (62.6) | 79.4 (**82.6**) | 82.3 (80.4) |
| | DARE TIES | 20.3 (20.4) | 38.5 (42.6) | 55.9 (63.3) | 16.6 (16.4) | 20.2 (20.4) | 24.6 (25.0) |
| OfficeHome | Task Arithmetic | 1.8 (1.8) | 1.5 (1.5) | 1.6 (1.8) | 17.1 (42.1) | 2.1 (2.2) | 1.2 (1.6) |
| | TIES | 62.7 (**66.8**) | 2.5 (2.2) | 1.5 (2.2) | 26.7 (24.9) | 61.0 (63.0) | 50.9 (62.7) |
| | DARE TIES | 2.5 (2.7) | 11.5 (13.5) | 28.2 (34.1) | 1.6 (1.7) | 2.3 (2.7) | 3.5 (3.2) |

41 of the 54 cells of Tables 1 and 2 are within 5 points of the paper, and the best setting of each
row agrees in 16 of 18 rows. Two things do not reproduce: adaptive Task Arithmetic on OfficeHome
(17.1 against 42.1 above), and the paper's Table 3 finding that Cartoon and Sketch get higher
weights (here all four end at 0.93-0.95). With one sample per class, the shared classifier raises
the best result from 82.6 to 91.7 on PACS and from 66.8 to 83.7 on OfficeHome.

## Code

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r requirements.txt
ln -s /path/to/datasets data       # data/PACS/<domain>/<class>/*.jpg, data/office_home/..., data/domainnet/...
python main.py --config configs/pacs.yaml --seed 1 --out results/main/pacs/seed1
scripts/run_all.sh                 # PACS and OfficeHome, seeds 1, 10, 42, in results/main
DATASETS="domainnet cifar100_cil imagenet_r_cil" scripts/run_all.sh
python scripts/summarize.py        # the tables above (--paper: the paper's Tables 1-3)
python scripts/paper_tables.py     # the same results typeset like the paper's tables (results/main/tables/)
scripts/run_all.sh paper-reproduction "lora.target_modules=[qkv,fc1,fc2,head]" coefficients.lr=0.001
python -m pytest tests
```

One run trains the adapters of a benchmark once and evaluates every setting on them: fixed
W ∈ {1, 3, 5}, and b_max ∈ {1, 3, 5} with 1 and 5 samples per class, each merged with task
arithmetic, TIES and DARE-TIES.

| Path | Contents |
|---|---|
| `src/alm/data.py` | the benchmarks (domain- and class-incremental), their splits, the balanced buffer |
| `src/alm/model.py` | LoRA adapters, the coefficient learner, the weighted forward used to learn it, the merges |
| `src/alm/train.py` | the continual-learning loop (Algorithm 1), with the shared classifier's training mask |
| `configs/` | PACS, OfficeHome, DomainNet; CIFAR-100 and ImageNet-R split into 10 class-incremental tasks (`*_cil`); a quick CPU check (`smoke.yaml`) |
| `scripts/` | `run_all.sh` (all runs of one setup), `summarize.py` (accuracy grids, learned coefficients; the paper's tables with `--paper`), `paper_tables.py` (tables typeset like the paper's, PDF and PNG) |

## Citation

```bibtex
@inproceedings{coleman2024adaptive,
  title     = {Adaptive {LoRA} Merging for Efficient Domain Incremental Learning},
  author    = {Coleman, Eric Nuertey and Quarantiello, Luigi and Hurtado, Julio and Lomonaco, Vincenzo},
  booktitle = {NeurIPS 2024 Workshop on Adaptive Foundation Models},
  year      = {2024},
  url       = {https://openreview.net/forum?id=tlB5eonGEk}
}
```
