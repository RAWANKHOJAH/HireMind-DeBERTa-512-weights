# HireMind: DeBERTa-v3-small 512-token weights (all 22 runs)

Best-epoch weights of every DeBERTa-v3-small run at 512 tokens, from the experiments in [HireMind-DeBERTa-512](https://github.com/RAWANKHOJAH/HireMind-DeBERTa-512) (report, results, code).

GitHub does not accept files over 100 MB, so each weights file (about 568 MB) is stored in its run folder as 7 parts. Rejoin and check them with:

```
python join_weights.py              # all runs
python join_weights.py kev_D1_s44   # one run
```
(or `cat <run>/<run>_best.pt.part* > <run>/<run>_best.pt`). SHA-256 of every rejoined file: `deberta_512_weights_manifest.json`.

**Format.** PyTorch `state_dict` for `DebertaV2ForSequenceClassification` from `microsoft/deberta-v3-small`, 3 labels (0 No Fit, 1 Potential Fit, 2 Good Fit), max length 512:

```python
import torch
from transformers import AutoModelForSequenceClassification
model = AutoModelForSequenceClassification.from_pretrained("microsoft/deberta-v3-small", num_labels=3)
model.load_state_dict(torch.load("M7_deberta_kev_D1_s44/M7_deberta_kev_D1_s44_best.pt", map_location="cpu"))
model.eval()
```
Inputs must be built as in training (Knowledge v1 line; for E2 also B4 evidence selection), see `code/c_stage2_deberta_gpu.py` in the main repository.

**Names.** `M7_deberta_<k|kev>_<D0|D1>_s<seed>`: `k` = Knowledge v1 only, `kev` = Knowledge v1 + B4 evidence selection; D0 = original labels, D1 = reviewed labels (TRAIN only); seed 42–49.

## Validation results of every run
Validation split only (1,162 pairs); the test set was never used. Selection rule: beat the BERT-Tiny + Knowledge baseline mean (accuracy 56.79, Good Fit recall 36.72) with Good Fit precision ≥ 41.68, macro-F1 ≥ 46.61 and Potential recall ≥ 27.68.

| Folder | Configuration | Seed | Accuracy | Good Fit recall | Good Fit precision | Macro-F1 | Potential recall |
|---|---|---|---|---|---|---|---|
| `M7_deberta_kev_D1_s42/` | Knowledge + evidence (E2), D1 | 42 | 55.08 | 29.07 | 38.53 | 47.05 | 33.67 |
| `M7_deberta_kev_D1_s43/` | Knowledge + evidence (E2), D1 | 43 | 59.55 | 39.45 | 56.16 | 54.56 | 47.96 |
| `M7_deberta_kev_D1_s44/` | Knowledge + evidence (E2), D1 | 44 | 57.66 | 49.48 | 50.53 | 52.64 | 34.69 |
| `M7_deberta_kev_D1_s45/` | Knowledge + evidence (E2), D1 | 45 | 56.28 | 21.45 | 48.06 | 48.41 | 49.32 |
| `M7_deberta_kev_D1_s46/` | Knowledge + evidence (E2), D1 | 46 | 59.12 | 59.52 | 48.31 | 53.23 | 27.89 |
| `M7_deberta_kev_D1_s47/` | Knowledge + evidence (E2), D1 | 47 | 59.72 | 56.75 | 50.46 | 52.76 | 24.83 |
| `M7_deberta_kev_D1_s48/` | Knowledge + evidence (E2), D1 | 48 | 55.68 | 36.68 | 46.70 | 47.51 | 25.85 |
| `M7_deberta_kev_D1_s49/` | Knowledge + evidence (E2), D1 | 49 | 54.73 | 23.18 | 49.63 | 41.70 | 16.67 |
| `M7_deberta_kev_D0_s42/` | Knowledge + evidence (E2), D0 | 42 | 52.41 | 29.07 | 37.17 | 44.21 | 26.87 |
| `M7_deberta_kev_D0_s43/` | Knowledge + evidence (E2), D0 | 43 | 54.99 | 36.68 | 38.97 | 47.37 | 28.23 |
| `M7_deberta_kev_D0_s44/` | Knowledge + evidence (E2), D0 | 44 | 58.43 | 50.52 | 40.56 | 53.65 | 38.78 |
| `M7_deberta_kev_D0_s45/` | Knowledge + evidence (E2), D0 | 45 | 55.34 | 26.64 | 38.12 | 49.75 | 56.12 |
| `M7_deberta_kev_D0_s46/` | Knowledge + evidence (E2), D0 | 46 | 58.86 | 58.48 | 49.42 | 51.27 | 20.75 |
| `M7_deberta_kev_D0_s47/` | Knowledge + evidence (E2), D0 | 47 | 57.57 | 49.83 | 46.45 | 51.08 | 27.89 |
| `M7_deberta_kev_D0_s48/` | Knowledge + evidence (E2), D0 | 48 | 57.66 | 34.95 | 56.42 | 53.30 | 54.42 |
| `M7_deberta_kev_D0_s49/` | Knowledge + evidence (E2), D0 | 49 | 47.76 | 38.75 | 31.20 | 42.33 | 24.83 |
| `M7_deberta_k_D1_s42/` | Knowledge only (E1), D1 | 42 | 53.87 | 44.64 | 41.08 | 46.44 | 21.09 |
| `M7_deberta_k_D1_s43/` | Knowledge only (E1), D1 | 43 | 58.69 | 38.75 | 49.12 | 51.68 | 35.03 |
| `M7_deberta_k_D1_s44/` | Knowledge only (E1), D1 | 44 | 54.82 | 34.26 | 38.08 | 47.29 | 30.27 |
| `M7_deberta_k_D0_s42/` | Knowledge only (E0), D0 | 42 | 51.98 | 43.94 | 34.79 | 44.90 | 21.43 |
| `M7_deberta_k_D0_s43/` | Knowledge only (E0), D0 | 43 | 53.87 | 17.30 | 43.86 | 41.95 | 26.53 |
| `M7_deberta_k_D0_s44/` | Knowledge only (E0), D0 | 44 | 54.82 | 26.99 | 33.48 | 45.49 | 28.91 |

Seed closest to the 8-seed mean of the best configuration (Knowledge + evidence, D1): seed 44. Highest single runs: seed 47 (accuracy 59.72, fails the Potential recall guard), seed 43 (59.55, passes), seed 46 (59.12, highest Good Fit recall 59.52, passes).
