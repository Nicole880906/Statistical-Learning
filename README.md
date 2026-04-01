# Cheetah Image Segmentation

This repository contains a series of MATLAB implementations for a binary classification task: segmenting a cheetah from its grass background. This project explores the evolution of statistical classifiers, moving from basic Bayesian decision theory to advanced Gaussian Mixture Models.

## File Descriptions

| File | Feature Space | Method |
| :--- | :--- | :--- |
| **`Bayesian_1D.m`** | 1D Scalar | Uses the index of the second-largest DCT coefficient with a non-parametric histogram approach. |
| **`MLE_64D.m`** | 64D Vector | Uses Maximum Likelihood Estimation to fit a single Multivariate Gaussian distribution to each class. |
| **`Bayesian_64D_InfoPrior.m`** | 64D Vector | Strategy 1: Uses class-specific informative priors for Bayesian parameter estimation (ML vs. MAP vs. Predictive). |
| **`Bayesian_64D_WeekPrior.m`** | 64D Vector | Strategy 2: Uses a weak common prior to test the model's reliance on training data vs. prior belief. |
| **`EM_64D.m`** | 64D Vector | Implements the Expectation-Maximization (EM) algorithm to train a Gaussian Mixture Model. |

## Statistical Models
* **Maximum Likelihood (MLE)**: Estimates parameters ($\mu, \Sigma$) that maximize the likelihood of the observed training data.
* **Bayesian Estimation**: Treats parameters as random variables. Compares the **MAP** estimate (most likely parameter) against the **Predictive Distribution** (integrating over all possible parameters).
* **EM Algorithm**: Iteratively solves the E-step (calculating responsibilities) and M-step (updating mixture weights, means, and variances) to model complex, multi-modal distributions.

## Usage
1. Clone the repository and ensure the `/data` folder containing the `.mat` files is present.
2. Open MATLAB and add the project folder to your path.
3. Run any of the `.m` scripts to generate predicted masks and calculate error rates.

## Results
* **1D Bayesian**: Provides a baseline but suffers from high error due to data loss.
* **64D MLE**: Significantly improves segmentation by capturing frequency correlations.
* **Bayesian (Informative Prior)**: Shows superior performance when training data is scarce (Subsets D1-D2).
* **GMM (EM)**: Offers the highest flexibility for modeling the complex textures of grass and cheetah fur.

---
*Developed as part of ECE 271A: Statistical Learning at UC San Diego.*
