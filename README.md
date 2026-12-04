# Statistical-Learning
My statistical learning stuff....

  ## Notebooks

      -| ISLR | Notebook | What's inside |
      -|---|---|---|
      -| 2.1 | [`2_1_Introduction_to_Regression_Models(Jax).ipynb`](2_1_Introduction_to_Regression_Models(Jax).ipynb) | First 
      parametric model: fit `w, b` on a tiny dataset with Optax SGD, plot the loss curve. |
      -| 3.1 | [`OLS_simple_linear_regression_and_t_stat_calculation_in_JAX.ipynb`](OLS_simple_linear_regression_and_t_stat_ca
      lculation_in_JAX.ipynb) | OLS slope from centered sums, the t-statistic for the slope, then refit on noisy data to watch
       the estimate move. |
      -| 3.2 | [`Statistical_Learning_3_2_Hypothesis_Testing_and_Confidence_Intervals_(Jax)_.ipynb`](Statistical_Learning_3_2_
      Hypothesis_Testing_and_Confidence_Intervals_(Jax)_.ipynb) | Train on MSE (jit-compiled updates), recover RSS (MSE·n), 
      then the full hypothesis test of H₀: β₁ = 0 — standard errors, p-values, confidence intervals. |
      -| 3.3 | 
      [`Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb`](Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb)
       | Multiple regression on Kaggle's Student Performance dataset (loaded via Croissant): 10,000 rows × 5 predictors, 
      binary `Extracurricular Activities` column encoded to int, dropna, loss history. |
      -| 3.6 | [`ols_polynomial_regression_jax.ipynb`](ols_polynomial_regression_jax.ipynb) | Polynomial regression done 
      honestly: design matrix Φ = [1, x, x²], normal equations via `jnp.linalg.solve`, residual standard error, and the 
      F-statistic for testing H₀: β₂ = 0. |
      +| Notebook | What's inside |
      +|---|---|
      +| [`2_1_Introduction_to_Regression_Models(Jax).ipynb`](2_1_Introduction_to_Regression_Models(Jax).ipynb) | First 
      parametric model: fit `w, b` on a tiny dataset with Optax SGD, plot the loss curve. |
      +| [`OLS_simple_linear_regression_and_t_stat_calculation_in_JAX.ipynb`](OLS_simple_linear_regression_and_t_stat_calculat
      ion_in_JAX.ipynb) | OLS slope from centered sums, the t-statistic for the slope, then refit on noisy data to watch the 
      estimate move. |
      +| [`Statistical_Learning_3_2_Hypothesis_Testing_and_Confidence_Intervals_(Jax)_.ipynb`](Statistical_Learning_3_2_Hypoth
      esis_Testing_and_Confidence_Intervals_(Jax)_.ipynb) | Train on MSE (jit-compiled updates), recover RSS (MSE·n), then the
       full hypothesis test of H₀: β₁ = 0 — standard errors, p-values, confidence intervals. |
      +| 
      [`Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb`](Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb)
       | Multiple regression on Kaggle's Student Performance dataset (loaded via `mlcroissant`): 10,000 rows × 5 predictors, 
      boolean `Extracurricular Activities` column cast to int, dropna, loss history. |
      +| [`ols_polynomial_regression_jax.ipynb`](ols_polynomial_regression_jax.ipynb) | Polynomial regression done honestly: 
      design matrix Φ = [1, x, x²], normal equations via `jnp.linalg.solve`, residual standard error, and the F-statistic for 
      testing H₀: β₂ = 0. |
