# E-commerce Customer Churn Prediction & Retention Recommendations

A machine-learning decision-support project that predicts the probability of customer churn on an e-commerce platform, explains the factors behind each prediction, and translates those insights into personalized retention recommendations.

The solution combines exploratory data analysis, data preprocessing, model comparison, **XGBoost**, **SHAP explainability**, and an interactive **Streamlit** application designed for marketing, CRM, and customer-service teams.

> **Purpose:** Help businesses identify customers who may be at risk of leaving, understand the factors associated with that risk, and prioritize targeted retention actions. Model predictions are decision-support signals, not guarantees of future customer behavior.

## Table of Contents

- [Project Overview](#project-overview)
- [Objectives](#objectives)
- [Dataset](#dataset)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Data Preprocessing](#data-preprocessing)
- [Modeling Approach](#modeling-approach)
- [Model Evaluation](#model-evaluation)
- [Model Explainability with SHAP](#model-explainability-with-shap)
- [Streamlit Application](#streamlit-application)
- [Technology Stack](#technology-stack)
- [Repository Structure](#repository-structure)
- [Installation](#installation)
- [Running the Streamlit Application](#running-the-streamlit-application)
- [Limitations and Future Improvements](#limitations-and-future-improvements)
- [Detailed Report](#detailed-report)
- [Project Information](#project-information)

## Project Overview

Customer retention is a major challenge in e-commerce. Customers can stop purchasing or disengage from a platform for different reasons, including poor satisfaction, inactivity, changes in purchasing behavior, or an unsatisfactory customer experience.

This project develops a predictive solution to estimate customer churn using demographic, behavioral, and transactional information. Rather than producing a prediction alone, the solution also uses SHAP to explain the factors influencing each customer's risk and generates recommendations that can help business teams plan retention actions.

The final solution includes:

1. A data-analysis and preprocessing workflow.
2. A comparison of several classification algorithms.
3. An XGBoost model selected as the final predictive model.
4. Global and local model explanations using SHAP.
5. A Streamlit application for individual customer assessment and personalized retention recommendations.

## Objectives

- Explore customer data and understand patterns associated with churn.
- Identify data-quality issues and handle missing values appropriately.
- Analyze the relationship between customer characteristics and churn.
- Train and compare classification models.
- Select a model that performs well on the imbalanced churn classification task.
- Explain churn predictions at both global and individual levels.
- Segment customers into low-, medium-, and high-risk groups.
- Translate model explanations into practical retention recommendations through an interactive application.

## Dataset

The project uses an e-commerce customer churn dataset containing **5,630 customer records and 20 variables**, including the customer identifier, the binary churn target, and 18 customer attributes.

The target variable is:

- `Churn = 1`: the customer churned.
- `Churn = 0`: the customer did not churn.

The dataset contains three broad categories of explanatory variables:

| Category | Example variables |
|---|---|
| Demographic / customer profile | `Tenure`, `CityTier`, `Gender`, `MaritalStatus`, `NumberOfAddress` |
| Behavioral | `PreferredLoginDevice`, `HourSpendOnApp`, `NumberOfDeviceRegistered`, `PreferredOrderCat`, `SatisfactionScore`, `Complain` |
| Transactional | `WarehouseToHome`, `PreferredPaymentMode`, `OrderAmountHikeFromLastYear`, `CouponUsed`, `OrderCount`, `DaySinceLastOrder`, `CashbackAmount` |

### Churn distribution

The target variable is imbalanced:

- Approximately **83.16%** of customers are non-churners.
- Approximately **16.84%** of customers are churners.

This class imbalance was taken into account when selecting evaluation metrics and validation strategies. In particular, F1-score was considered alongside other classification metrics rather than relying on accuracy alone.

## Exploratory Data Analysis

The exploratory analysis covered:

- Dataset structure, data types, and descriptive statistics.
- Missing-value counts and missingness patterns.
- Numerical and categorical variable distributions.
- Churn versus non-churn distribution.
- Correlations between numerical variables.
- Outlier identification and analysis.
- Relationships between customer behavior, transactions, satisfaction, and churn.

The analysis highlighted several variables worth investigating further, including customer tenure, complaints, satisfaction, order recency, order activity, cashback, and customer engagement.

## Data Preprocessing

The original dataset contained **1,856 missing values**, corresponding to approximately **32.97% of all cells**. These missing values were distributed across 1,856 distinct rows, with the affected numerical variables generally having fewer than 6% missing values individually.

Removing all affected rows would have caused a substantial loss of observations. The project therefore used an imputation strategy rather than deleting those records.

The preprocessing workflow included:

1. Separating the target variable (`Churn`) from the input features.
2. Splitting the data into training and test sets using a stratified strategy to preserve the target-class distribution.
3. Imputing missing numerical values with **Iterative Imputer**.
4. Scaling numerical features using **StandardScaler**.
5. Encoding categorical features using **One-Hot Encoding**.
6. Combining preprocessing steps into a pipeline to ensure consistent transformations during training and prediction.

The preprocessing pipeline is used together with the trained model so that new customer records receive the same transformations as the training data.

## Modeling Approach

Four classification algorithms were evaluated:

- Logistic Regression — baseline model.
- Random Forest Classifier.
- XGBoost Classifier.
- LightGBM Classifier.

The models were compared using training, test, and cross-validation performance. A stratified cross-validation strategy was used to preserve the churn/non-churn distribution across folds.

### Final model: XGBoost

**XGBoost** was selected as the final model because it achieved the strongest overall results in the reported experiments, including the best average cross-validation F1-score and strong test-set performance.

Its tree-boosting approach is well suited to tabular data and can capture non-linear relationships between customer characteristics and churn behavior. It also integrates with SHAP for model interpretation.

## Model Evaluation

Because the dataset is imbalanced, the project considered F1-score and confusion matrices in addition to accuracy.

The report's cross-validation comparison showed:

| Model | Average cross-validation F1-score (approximately) |
|---|---:|
| Logistic Regression | 0.63 |
| Random Forest | 0.81 |
| XGBoost | **0.87** |
| LightGBM | Slightly below XGBoost |

XGBoost was retained as the final model based on its overall cross-validation and test-set performance, particularly its ability to identify churned customers while maintaining a good balance between precision and recall.

> The values above are the approximate cross-validation F1-scores reported in the project report. They should not be confused with training or test-set scores.

## Model Explainability with SHAP

SHAP (SHapley Additive exPlanations) was integrated to make the XGBoost model more interpretable. The analysis covers both global feature importance and individual customer predictions.

### Global explanations

The global SHAP analysis identifies the variables that have the greatest overall influence on churn predictions.

The report highlights:

- **Tenure** — customer relationship duration is a major factor; newer customers generally show higher churn risk.
- **Complain** — customer complaints are strongly associated with increased churn risk.
- **NumberOfAddress**
- **CashbackAmount**
- **DaySinceLastOrder**
- **WarehouseToHome**
- **SatisfactionScore**
- Other demographic and behavioral variables.

These results suggest that churn is influenced by a combination of relationship, behavioral, transactional, and service-experience factors.

### Local explanations

For an individual customer, SHAP identifies the variables that increase or decrease the predicted churn risk.

The application presents the main contributing factors and a SHAP waterfall visualization, helping users understand how the model arrived at a particular prediction.

**Important:** SHAP explains how the model uses the available features. It does not establish causality or prove why a customer will leave.

## Streamlit Application

The Streamlit application turns the trained model into an interactive decision-support tool for marketing, CRM, and customer-service teams.

### Main features

- **Manual customer input:** Enter a customer's demographic, behavioral, and transactional information.
- **Churn probability:** Estimate the individual probability of churn.
- **Risk segmentation:** Classify customers into Low, Medium, or High risk groups.
- **Prediction interpretation:** Display the main factors influencing an individual prediction.
- **SHAP visualizations:** Explore feature contributions through local explanations and waterfall plots.
- **Personalized recommendations:** Suggest retention actions based on the customer's main churn drivers.
- **Existing customer lookup:** Search for a customer using `CustomerID` and retrieve the customer's available information for prediction and analysis.

### Recommendation examples

Depending on the factors influencing a customer's prediction, the application can suggest actions such as:

- Targeted re-engagement campaigns.
- Personalized coupons or promotional offers.
- More attractive cashback incentives.
- Proactive customer-support interventions.
- Loyalty or VIP programs that recognize customer tenure.
- Personalized messages and engagement initiatives.

The recommendations are intended to help teams prioritize and tailor retention actions. They should be reviewed in light of business context before implementation.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data manipulation | Pandas, NumPy |
| Exploratory data analysis | Matplotlib, Seaborn |
| Machine learning | Scikit-learn |
| Gradient boosting | XGBoost, LightGBM |
| Missing-value imputation | Iterative Imputer |
| Feature preprocessing | StandardScaler, One-Hot Encoder |
| Model explainability | SHAP |
| Interactive application | Streamlit |
| Model persistence | Joblib |

## Repository Structure

The structure below is a suggested overview. Adjust folder names to match the files in the repository.

```text
ecommerce-churn-prediction/
│
├── app.py
├── requirements.txt
│
├── churn_model.pkl
├── feature_info.pkl
│
├── notebooks/
│   └── churn_prediction.ipynb
│
├── data/
│   └── ...
│
├── docs/
│   └── Rapport_churn.pdf
│
└── README.md
```

- `app.py`: Streamlit application.
- `churn_model.pkl`: Saved trained XGBoost model and preprocessing pipeline.
- `feature_info.pkl`: Feature metadata used by the application.
- `notebooks/`: Exploratory analysis, preprocessing, model training, evaluation, and SHAP analysis.
- `data/`: Dataset files, if included.
- `docs/`: Detailed project report.

## Installation

### Prerequisites

- Python 3.10 or a compatible version for the project's dependencies.
- Git.
- The project repository cloned to your local machine.

### 1. Clone the repository

```bash
git clone https://github.com/USERNAME/REPOSITORY-NAME.git
cd REPOSITORY-NAME
```

Replace the URL with the actual URL of your GitHub repository.

### 2. Create and activate a virtual environment

```bash
python -m venv .venv
```

On Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Streamlit Application

Follow these steps to run the application locally.

### Step 1 — Install dependencies

Make sure your virtual environment is activated, then run:

```bash
pip install -r requirements.txt
```

### Step 2 — Save the trained model from the notebook

After training `model_xgb` in your notebook, run the following code in a new cell:

```python
import joblib

# Save the trained model with protocol 4
joblib.dump(model_xgb, "churn_model.pkl", protocol=4)
print("Model saved as 'churn_model.pkl'")

# Save feature information
feature_info = {
    "cat_cols": cat_cols,
    "num_cols": num_cols,
    "all_features": list(X.columns)
}

joblib.dump(feature_info, "feature_info.pkl")
print("Feature information saved as 'feature_info.pkl'")
```

This creates two files:

- `churn_model.pkl` — the trained XGBoost model with its preprocessing pipeline.
- `feature_info.pkl` — feature metadata used by the application.

Make sure the files are saved in the location expected by `app.py` (typically the project root), or update the paths in the application accordingly.

### Step 3 — Run the Streamlit application

From the project root, execute:

```bash
streamlit run app.py
```

Streamlit will start the local web server and provide a URL in the terminal, usually:

```text
http://localhost:8501
```

Open that address in your browser.

## Usage

### Predict churn for a new customer

1. Open the Streamlit application.
2. Enter the customer's information in the sidebar form.
3. Click **Predict Churn**.
4. Review the predicted churn probability and risk segment.
5. Examine the main SHAP drivers and the waterfall visualization.
6. Review the personalized retention recommendations.

### Analyze an existing customer

1. Navigate to the existing-customer lookup section.
2. Enter the customer's `CustomerID`.
3. Review the retrieved customer information.
4. Inspect the churn probability, risk level, SHAP explanations, and recommended actions.

## Limitations and Future Improvements

The project identifies several opportunities for further development:

- Evaluate additional class-imbalance strategies, such as SMOTE or cost-sensitive learning.
- Integrate the application with existing CRM systems to support operational workflows.
- Develop a portfolio-level dashboard to monitor churn indicators across customer segments.
- Monitor model performance over time and retrain when customer behavior changes.
- Extend the approach to related e-commerce use cases, such as Customer Lifetime Value prediction, product recommendation, and fraud detection.

## Detailed Report

The full project report contains the detailed business context, dataset description, exploratory analysis, missing-value treatment, model comparison, validation strategy, SHAP interpretation, and Streamlit application walkthrough.

**[Read the complete project report (PDF)](docs/Rapport_churn.pdf)**

Update the link if the report is stored under a different folder or filename in your repository.

## Project Information

- **Project:** Customer Churn Prediction and Retention Action Recommendations in E-commerce
- **Academic year:** 2025–2026
- **Institution:** École Marocaine des Sciences de l’Ingénieur (EMSI)
- **Authors:** Abdelkader Arras and Yassine El Maghraoui
- **Academic supervisor:** M. Kamal Najem

---

*This project was developed for academic purposes to demonstrate how machine learning and explainable AI can support customer-retention decision-making in e-commerce.*
