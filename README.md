# Streaming Subscriber Retention Analysis

Subscription retention is one of the most critical business problems for streaming platforms. This project models subscriber churn using behavioral and contract features, comparing logistic regression and random forest classifiers evaluated with ROC-AUC — the industry-standard metric for imbalanced retention problems.

---

## Overview

Using a telecom subscription dataset as a proxy for streaming subscriber behavior, this project explores what drives users to cancel their subscriptions and builds predictive models to identify at-risk subscribers before they churn.

The analysis is structured to mirror the kind of retention work done at streaming companies like Netflix, Spotify, and Apple TV+ — where understanding *why* users leave is as important as predicting *who* will leave.

---

## Key Questions

- Which subscriber behaviors and contract features are most associated with churn?
- Can we accurately predict which subscribers are at risk of canceling?
- Which model performs better for this problem — logistic regression or random forest?
- What actionable insights can we extract from feature importance?

---

## Analysis Highlights

- Churn rate breakdown by contract type, tenure, and monthly charges
- Correlation heatmap of behavioral and billing features
- Model comparison: Logistic Regression vs. Random Forest
- ROC-AUC evaluation (industry standard for imbalanced classification)
- Feature importance analysis — what actually drives churn

---

## Machine Learning Models

| Detail | Logistic Regression | Random Forest |
|---|---|---|
| Type | Linear, interpretable | Non-linear, ensemble |
| Strength | Explainability | Predictive power |
| Evaluation | ROC-AUC, confusion matrix | ROC-AUC, confusion matrix |
| Use case | Understanding drivers | Maximizing prediction accuracy |

---

## Dataset

**IBM Telco Customer Churn** — available on [Kaggle](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

Download `WA_Fn-UseC_-Telco-Customer-Churn.csv` and place it in the `/data` folder.

---

## Setup

```bash
git clone https://github.com/jjamiemitchell/streaming-subscriber-retention.git
cd streaming-subscriber-retention
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

Then open `notebooks/churn_analysis.ipynb` in VS Code.

---

## Tech Stack

Python · pandas · NumPy · matplotlib · seaborn · scikit-learn · Jupyter

---

## Future Improvements

- Apply SMOTE oversampling to address class imbalance more aggressively
- Add XGBoost as a third model for comparison
- Simulate A/B test scenarios to model the impact of retention interventions
- Build a risk-scoring function that outputs churn probability per subscriber

---

## Author

**Jamie Mitchell**
Data Science @ University of San Francisco | Film & Television Study Abroad @ Boston University London
GitHub: [jjamiemitchell](https://github.com/jjamiemitchell)
