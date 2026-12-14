# Results

All numbers are on held-out TEST products, compared to the simulator's true elasticity.

## MAE vs true elasticity (rows = model, columns = traffic level)

| model          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:---------------|-------:|------:|-------:|------:|------:|
| category_mean  |  0.52  | 0.55  |  0.458 | 0.44  | 0.416 |
| gru            |  0.478 | 0.463 |  0.404 | 0.38  | 0.372 |
| lstm           |  0.479 | 0.456 |  0.394 | 0.375 | 0.385 |
| ols_sales      |  1.116 | 1.084 |  0.96  | 0.877 | 0.747 |
| transformer    |  0.472 | 0.449 |  0.391 | 0.383 | 0.366 |
| transformer_pt |  0.486 | 0.465 |  0.405 | 0.398 | 0.377 |
| xgboost        |  0.499 | 0.523 |  0.416 | 0.394 | 0.367 |


## Macro-F1 (3 classes)

| model          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:---------------|-------:|------:|-------:|------:|------:|
| category_mean  |  0.224 | 0.224 |  0.313 | 0.313 | 0.313 |
| gru            |  0.315 | 0.34  |  0.445 | 0.427 | 0.489 |
| lstm           |  0.323 | 0.365 |  0.449 | 0.467 | 0.458 |
| ols_sales      |  0.207 | 0.218 |  0.295 | 0.358 | 0.403 |
| transformer    |  0.321 | 0.367 |  0.453 | 0.457 | 0.49  |
| transformer_pt |  0.296 | 0.321 |  0.432 | 0.435 | 0.482 |
| xgboost        |  0.287 | 0.266 |  0.464 | 0.46  | 0.517 |


## Cold products (<5 past sales): MAE

| model          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:---------------|-------:|------:|-------:|------:|------:|
| category_mean  |  0.529 | 0.57  |  0.486 | 0.465 | 0.448 |
| gru            |  0.509 | 0.526 |  0.476 | 0.412 | 0.416 |
| lstm           |  0.505 | 0.521 |  0.466 | 0.425 | 0.421 |
| ols_sales      |  1.113 | 1.072 |  1.012 | 0.96  | 0.905 |
| transformer    |  0.498 | 0.515 |  0.454 | 0.439 | 0.408 |
| transformer_pt |  0.511 | 0.53  |  0.455 | 0.446 | 0.438 |
| xgboost        |  0.525 | 0.575 |  0.507 | 0.506 | 0.454 |


## Revenue backtest: % of oracle uplift captured

| model          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:---------------|-------:|------:|-------:|------:|------:|
| category_mean  |   54.4 |  54.4 |   68.7 |  68.7 |  68.7 |
| gru            |   46.7 |  57.6 |   83.4 |  82.7 |  76.3 |
| lstm           |   48.5 |  61.3 |   82.3 |  83.3 |  82.9 |
| ols_sales      |    5.9 |  17.8 |   46.3 |  73.2 |  79.5 |
| transformer    |   40.5 |  63   |   83.1 |  80.7 |  74.6 |
| transformer_pt |   31.7 |  67   |   66.6 |  74.7 |  72.1 |
| xgboost        |   55.1 |  59.9 |   83.6 |  87.5 |  84.2 |


## Revenue backtest: % of price moves that lost revenue

| model          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:---------------|-------:|------:|-------:|------:|------:|
| category_mean  |   33.7 |  33.7 |   25.6 |  25.6 |  25.6 |
| gru            |   29.7 |  29.2 |   15.9 |  15.2 |  11   |
| lstm           |   28.7 |  27.5 |   17.6 |  13.5 |  14.8 |
| ols_sales      |   64.3 |  63   |   56.7 |  47.3 |  39.5 |
| transformer    |   29.6 |  26.3 |   11.7 |  10.9 |  13.3 |
| transformer_pt |   28.9 |  25.2 |   10.7 |  10.2 |   9.2 |
| xgboost        |   32.1 |  32.4 |   17.3 |  18   |   9.5 |


## Target definitions: MAE vs truth

| target          |   0.05 |   0.1 |   0.25 |   0.5 |   1.0 |
|:----------------|-------:|------:|-------:|------:|------:|
| target          |  0.731 | 0.872 |  0.971 | 1.044 | 1.07  |
| target_blend    |  1.673 | 1.649 |  1.512 | 1.409 | 1.294 |
| target_funnel   |  1.663 | 1.639 |  1.486 | 1.369 | 1.254 |
| target_naive    |  1.628 | 1.654 |  1.63  | 1.588 | 1.488 |
| target_purchase |  1.582 | 1.601 |  1.563 | 1.497 | 1.374 |


## Uncertainty calibration (share of truths inside the 90% interval)

| model          |   sparsity |   coverage90 |
|:---------------|-----------:|-------------:|
| transformer    |       1    |        0.181 |
| transformer_pt |       1    |        0.209 |
| transformer    |       0.5  |        0.176 |
| transformer_pt |       0.5  |        0.182 |
| transformer    |       0.25 |        0.198 |
| transformer_pt |       0.25 |        0.197 |
| transformer    |       0.1  |        0.236 |
| transformer_pt |       0.1  |        0.233 |
| transformer    |       0.05 |        0.159 |
| transformer_pt |       0.05 |        0.173 |

