# Multi-Model Ensemble for Noisy Data Classification

**Bank Marketing Subscription Prediction with AdaBoost**

- **Student:** Maryam Sohail Ahmed
- **Roll No:** 24F-AI-132
- **Course:** Machine Learning, Complex Computing Problem (5 Marks)

## What this project does

A bank phones clients to sell term deposits, but only about 11% subscribe. The UCI Bank
Marketing data is noisy in instructive ways: missing values hide behind the label
`unknown`, `pdays = 999` is a sentinel meaning "never contacted before", and the
`duration` column leaks the answer because call length is only known after the call.
This project builds a leakage-free pipeline and asks whether boosting helps:

1. **Preprocessing:** drop leaky `duration` and near-constant `default`, convert
   `unknown` to missing and impute inside the pipeline, replace the `pdays` sentinel
   with a `previously_contacted` flag, log1p smoothing of `campaign`, robust scaling,
   one-hot encoding, and SelectKBest feature selection (55 encoded features down to 35).
2. **Models:** Decision Tree (pruned, class-weighted), Gaussian Naive Bayes,
   SVM (RBF kernel, class-weighted).
3. **Ensemble:** AdaBoost with 300 shallow depth-2 trees and learning rate 0.1.
4. **Evaluation:** stratified 5-fold cross-validation plus a held-out 20% test set.
   Accuracy is misleading under this class imbalance, so F1-score, precision and
   recall decide the comparison, with confusion matrices for every model.

## Results

| Model | CV F1 | Test Accuracy | Precision | Recall | Test F1 |
|---|---|---|---|---|---|
| Decision Tree | 0.405 | 0.790 | 0.278 | 0.578 | 0.376 |
| Naive Bayes | 0.409 | 0.858 | 0.381 | 0.478 | 0.424 |
| SVM (RBF) | 0.456 | 0.843 | 0.353 | 0.522 | 0.422 |
| **AdaBoost (ensemble)** | **0.467** | **0.868** | **0.408** | 0.467 | **0.435** |

AdaBoost was best in both cross-validation and on the test set, but only modestly:
boosting focuses on hard cases, and on noisy data many hard cases are noise (unknown
values, imputed entries, shifting economic conditions) rather than signal. The notebook
also shows overfitting directly: an unrestricted tree reached 99.8% training accuracy
with the worst test F1, while pruning raised test F1 from 0.289 to 0.376.

## Files

- `ML_CCP_Bank_Marketing_Ensemble_Maryam.ipynb` - full notebook with code,
  visualizations and explanations, already executed with outputs
- `ML_CCP_Report_Maryam_Sohail_Ahmed.pdf` - 2-page report
- `ML_CCP_Bank_Marketing_Enhanced_Maryam.pdf` - enhanced project document (7 pages)
- `bank-additional.csv` - UCI Bank Marketing dataset, official 10% sample (4,119 rows)
- `metrics.csv` - cross-validation and test metrics for every model
- `model_comparison.png`, `confusion_matrices.png` - figures
- `requirements.txt` - Python dependencies

## How to run

```bash
pip install -r requirements.txt
jupyter notebook ML_CCP_Bank_Marketing_Ensemble_Maryam.ipynb
```

Run all cells top to bottom. The dataset is included in this repository, so no download
is needed. Results are regenerated into a `results/` folder.

## Reference

Moro, Cortez and Rita (2014), UCI Machine Learning Repository, Bank Marketing dataset.
