# Week 7 — Empirical Results (See written report)

Selected: **HGB_C**, hyperparameters: {'learning_rate': 0.05, 'max_iter': 250, 'max_leaf_nodes': 31}
Validation MAE: **1,161.07** passengers. The held-out test set was NOT evaluated.

| Model | Learning rate | Iterations | Leaf nodes | Train MAE | Val MAE | Train RMSE | Val RMSE | Train R² | Val R² |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| HGB_A | 0.05 | 100 | 15 | 1,180.22 | 1,179.31 | 2,263.18 | 2,060.22 | 0.9149 | 0.9355 |
| HGB_B | 0.05 | 250 | 15 | 1,164.08 | 1,163.47 | 2,254.86 | 2,050.41 | 0.9155 | 0.9361 |
| HGB_C | 0.05 | 250 | 31 | 1,159.02 | 1,161.07 | 2,247.90 | 2,051.79 | 0.9160 | 0.9360 |

See `week7_figures/` for generated figures.
