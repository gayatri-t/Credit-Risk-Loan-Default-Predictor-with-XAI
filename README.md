# Credit Risk Loan Default Predictor with XAI

A credit risk scoring project built using Lending Club loan data.
The goal is to predict loan default risk, simulate underwriting decisions, and provide model explainability using SHAP.

---

## 1. Project Overview

This project builds a loan default prediction system using historical Lending Club data.

The workflow includes:

* Data cleaning and preparation
* Removing post-loan leakage variables
* Time-based train/validation/test split
* Training an XGBoost model
* Creating underwriting decision buckets
* Building a Streamlit dashboard
* Adding SHAP explainability

---

## 2. Dataset

The dataset contains Lending Club loans issued between 2007 and 2018.

We convert loan status into a binary target:

* `0` → Fully Paid
* `1` → Charged Off / Default

Only origination-time features are used for training.
All post-loan payment, recovery, hardship, and settlement fields are removed to prevent data leakage.

---

## 3. Data Preparation

### 3.1 Target Creation

* Filter relevant loan statuses
* Create binary `target`
* Drop `loan_status` immediately

### 3.2 Leakage Removal

Removed features related to:

* Payments
* Recoveries
* Collections
* Settlement
* Hardship
* Post-issue credit pulls

### 3.3 Time-Based Split

To simulate real-world deployment:

* **Train:** 2007–2015
* **Validation:** 2016
* **Test:** 2017–2018

This avoids look-ahead bias and captures time drift.

---

## 4. Model Training

Two models were evaluated.

### 4.1 Logistic Regression (Baseline)

Used as a benchmark with one-hot encoding and scaling.

### 4.2 XGBoost (Final Model)

Chosen due to better performance on tabular credit data.

**Validation Results**

* ROC-AUC ≈ 0.72
* PR-AUC ≈ 0.45

**Test Results**

* ROC-AUC ≈ 0.71
* PR-AUC ≈ 0.39

PR-AUC is emphasized due to class imbalance.

---

## 5. Underwriting Decision Policy

Predicted probabilities are converted into operational buckets:

* **APPROVE** → `p_default < 0.15`
* **REVIEW** → `0.15 ≤ p_default < 0.30`
* **REJECT** → `p_default ≥ 0.30`

This simulates a production underwriting rule.

The approved bucket shows a significantly lower default rate compared to the overall baseline.

---

## 6. Explainability (SHAP)

SHAP values are computed to:

* Identify global drivers of default risk
* Explain individual applicant predictions

Top drivers include:

* Interest rate
* Loan term
* Debt-to-income ratio
* Credit utilization
* Credit grade

This enables transparent and interpretable model decisions.

---

## 7. Streamlit Dashboard

A Streamlit app was built to simulate a credit risk system.

### 7.1 Portfolio View

* Risk distribution histogram
* Decision bucket counts

![Portfolio View](assets/C1.png)

---

### 7.2 Applicant Scoring

* Select a sample applicant
* Edit key financial fields
* View predicted probability and decision

![Applicant Scoring](assets/C2.png)

---

### 7.3 Explainability

* Global SHAP feature importance chart

![SHAP Explanation](assets/C3.png)

---

## 8. How to Run Locally

### Step 1: Clone Repository

```bash
git clone https://github.com/yourusername/Credit-Risk-Loan-Default-Predictor-with-XAI.git
cd Credit-Risk-Loan-Default-Predictor-with-XAI/credit-risk-app
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 3: Run Streamlit

```bash
streamlit run app.py
```

---

## 9. Repository Structure

```
Project/
│
├── LoanCredit.ipynb
├── credit-risk-app/
│   ├── app.py
│   ├── requirements.txt
│   ├── val_sample.csv
│   └── xgb_underwriting_pipeline.joblib
├── assets/
│   ├── C1.png
│   ├── C2.png
│   ├── C3.png
│   └── C4.png
└── README.md
```

---

## 10. Future Directions

* Add FastAPI backend for scoring API
* Deploy dashboard to Streamlit Cloud
* Add model monitoring and drift detection
* Improve manual input form with full schema validation
* Explore fairness and bias analysis

