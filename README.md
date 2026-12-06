# Statistical Learning with JAX — ISLR

ISLR, implemented instead of imported. JAX + Optax, raw SGD included.

> "Remember that all models are wrong; the practical question is how wrong do they have to be to not be useful." — George E. P. Box

## Notebooks

| ISLR Section | Notebook | Concepts |
|---|---|---|
| 2.1 | `2_1_Introduction_to_Regression_Models(Jax).ipynb` | Parametric regression, SGD, loss curves |
| 3.1 | `OLS_simple_linear_regression_and_t_stat_calculation_in_JAX.ipynb` | Ordinary least squares, slope estimation, t-statistic |
| 3.2 | `Statistical_Learning_3_2_Hypothesis_Testing_and_Confidence_Intervals_(Jax)_.ipynb` | RSS, standard errors, p-values, confidence intervals |
| 3.3 | `Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb` | Multiple regression, real-world dataset |
| 3.6 | `ols_polynomial_regression_jax.ipynb` | Polynomial regression, normal equations, F-statistic |

## What's inside

**Introduction to regression models** — a parametric linear regression model trained with Optax SGD, loss curves plotted so the optimization is visible, not assumed.

**Simple linear regression and OLS** — OLS slope derived from centered sums, t-statistics for the coefficients, and what noise does to all of it.

**Hypothesis testing and confidence intervals** — training against MSE, recovering RSS ($RSS = n \cdot MSE$), testing $H_0: \beta_1 = 0$, then standard errors, p-values and intervals.

**Multiple linear regression** — Kaggle's Student Performance dataset via `mlcroissant`, missing observations handled, categorical predictors encoded.

**Polynomial regression** — design matrix $\Phi = [1, x, x^2]$, normal equations via `jnp.linalg.solve`, residual standard error, and an F-test on the quadratic term ($H_0: \beta_2 = 0$).

## Stack

Python, JAX, Optax, NumPy, Matplotlib, mlcroissant.

## Status

Work in progress. ISLR chapters fall as they fall.
