# Statistical Learning with JAX — ISLR

A hands-on implementation of concepts from **An Introduction to Statistical Learning (ISLR)** using JAX and Optax (raw SGD included).

> "Remember that all models are wrong; the practical question is how wrong do they have to be to not be useful." — George E. P. Box

The goal of this project is to understand statistical learning from the mathematical foundations up — implementing models, optimization procedures, and statistical inference rather than treating machine learning as a black box.

## 📚 Notebooks

| ISLR Section | Notebook | Concepts |
|---|---|---|
| 2.1 | `2_1_Introduction_to_Regression_Models(Jax).ipynb` | Parametric regression, SGD, loss curves |
| 3.1 | `OLS_simple_linear_regression_and_t_stat_calculation_in_JAX.ipynb` | Ordinary least squares, slope estimation, t-statistic |
| 3.2 | `Statistical_Learning_3_2_Hypothesis_Testing_and_Confidence_Intervals_(Jax)_.ipynb` | RSS, standard errors, p-values, confidence intervals |
| 3.3 | `Statistical_Learning_3_3_Multiple_Linear_Regression.ipynb` | Multiple regression, real-world dataset |
| 3.6 | `ols_polynomial_regression_jax.ipynb` | Polynomial regression, normal equations, F-statistic |

## 🔬 What's Inside?

### 1. Introduction to Regression Models
- Implementing a parametric linear regression model.
- Learning weights and bias using Optax SGD.
- Visualizing the optimization process through loss curves.

### 2. Simple Linear Regression and OLS
- Deriving the OLS slope using centered sums.
- Calculating the t-statistic for regression coefficients.
- Investigating the effect of noise on parameter estimates.

### 3. Hypothesis Testing and Confidence Intervals
- Training regression models using MSE.
- Recovering the Residual Sum of Squares:

$$RSS = n \cdot MSE$$

- Testing the null hypothesis:

$$H_0: \beta_1 = 0$$

- Calculating standard errors, p-values, and confidence intervals.

### 4. Multiple Linear Regression
- Working with Kaggle's Student Performance dataset.
- Loading data using `mlcroissant`.
- Handling missing observations and encoding categorical predictors.
- Training and tracking model performance.

### 5. Polynomial Regression
- Constructing a polynomial design matrix:

$$\Phi = [1, x, x^2]$$

- Solving normal equations using `jnp.linalg.solve`.
- Calculating residual standard error.
- Using an F-test to evaluate the quadratic term:

$$H_0: \beta_2 = 0$$

## 🛠️ Tech Stack

- **Python**
- **JAX** — numerical computing and automatic differentiation.
- **Optax** — gradient-based optimization.
- **NumPy / JAX NumPy** — numerical operations.
- **Matplotlib** — visualization.
- **mlcroissant** — dataset loading.

## 🎯 Motivation

Statistical learning is more than fitting a model and minimizing a loss function.

This project explores the relationship between optimization, statistical estimation, and inference — not only how models learn, but what their parameters represent, how uncertain their estimates are, and how statistical tests help evaluate them.

The implementations follow the topics covered in *An Introduction to Statistical Learning (ISLR)*.

**Status:** work in progress 🚧
