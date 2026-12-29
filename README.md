# Machine Learning & Data Science Projects

A collection of four practical machine learning and data science projects completed as part of the Datheon Machine Learning & Data Science Internship. Each project is organized in its own folder and includes a Jupyter Notebook and its dataset.

## Project Overview

| # | Project | Main Techniques | Best / Selected Result |
|---|---|---|---|
| 1 | [Iris Flower Classification](Task_01_Iris_Classification/) | Exploratory data analysis, train-test split, StandardScaler, Logistic Regression, Decision Tree | Both classifiers achieved **100% accuracy** on the 30-record test set. |
| 2 | [California Housing Price Prediction](Task_02_Housing_Price_Prediction/) | Data cleaning, feature engineering, preprocessing pipelines, OLS, Ridge, Lasso, GridSearchCV | OLS achieved test **RMSE 68,993.79** and **R² 0.6367**. |
| 3 | [Customer Churn Prediction](Task_03_Customer_Churn_Prediction/) | Data preprocessing, SMOTENC, Random Forest, XGBoost, cross-validation, ROC-AUC, feature importance | XGBoost achieved test **ROC-AUC 0.8372**. |
| 4 | [Customer Review Sentiment Analysis](Task_04_Sentiment_Analysis/) | Text cleaning, NLTK, lemmatization, TF-IDF, Multinomial Naive Bayes, Logistic Regression | Logistic Regression achieved **89.40% accuracy** and **0.9319 F1-score**. |

## Project Details

### 1. Iris Flower Classification

Classifies Iris flowers into their species using the flower measurements.

- Explored the dataset and visualized feature relationships.
- Split the data into training and testing sets (80/20).
- Applied `StandardScaler` to the feature data.
- Trained and evaluated Logistic Regression and Decision Tree classifiers.
- Reviewed classification reports, confusion matrices, and decision boundaries.

**Test results:** Both models achieved 100% accuracy (30 correct predictions out of 30 test samples).

Notebook: `Task_01_Iris_Classification/notebooks/iris_classification.ipynb`

### 2. California Housing Price Prediction

Builds regression models to estimate California housing prices from numerical and categorical property-related features.

- Performed exploratory data analysis and missing-value inspection.
- Created additional features and examined feature relationships.
- Built preprocessing pipelines using imputation, scaling, and one-hot encoding.
- Trained OLS, Ridge, and Lasso regression models.
- Used cross-validation and `GridSearchCV` for regularization parameter selection.
- Evaluated predictions using RMSE, MAE, and R², with predicted-versus-actual and residual visualizations.

**Test results:**

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| OLS Regression | 68,993.79 | 49,764.11 | 0.6367 |
| Ridge Regression | 69,005.25 | 49,772.30 | 0.6366 |
| Lasso Regression | 68,995.86 | 49,765.29 | 0.6367 |

OLS had the lowest test RMSE among the three models; the results were close.

Notebook: `Task_02_Housing_Price_Prediction/notebooks/housing_price_prediction.ipynb`

### 3. Customer Churn Prediction

Predicts whether a telecom customer is likely to leave the service.

- Cleaned the data, converted `TotalCharges` to numeric, and handled missing values.
- Used a stratified train-test split.
- Applied SMOTENC within the modeling pipelines to address class imbalance while accounting for categorical features.
- Tuned Random Forest and XGBoost models using five-fold cross-validation and ROC-AUC scoring.
- Compared classification metrics, ROC curves, confusion matrices, and feature importances.

**Test results:**

| Metric | Random Forest | XGBoost |
|---|---:|---:|
| Accuracy | 0.7722 | 0.7679 |
| Precision | 0.5651 | 0.5512 |
| Recall | 0.6150 | 0.6765 |
| F1-score | 0.5890 | 0.6074 |
| ROC-AUC | 0.8280 | 0.8372 |

XGBoost achieved the higher test ROC-AUC, Recall, and F1-score. Random Forest had slightly higher Accuracy and Precision.

Notebook: `Task_03_Customer_Churn_Prediction/notebooks/customer_churn_prediction.ipynb`

### 4. Customer Review Sentiment Analysis

Classifies Yelp customer reviews as positive or negative using traditional NLP and machine learning techniques.

- Inspected 10,000 reviews and their star ratings.
- Derived sentiment labels from ratings: 1–2 stars as negative, 4–5 stars as positive, and excluded 3-star reviews.
- Cleaned review text using HTML removal, lowercasing, punctuation removal, tokenization, stopword removal, and lemmatization.
- Converted reviews into 5,000 TF-IDF features.
- Trained and evaluated Multinomial Naive Bayes and class-weighted Logistic Regression.
- Implemented `predict_sentiment()` to test custom review text.

**Test results:** Precision, Recall, and F1-score below refer to the positive class.

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Multinomial Naive Bayes | 0.8308 | 0.8281 | 0.9964 | 0.9045 |
| Logistic Regression | 0.8940 | 0.9642 | 0.9017 | 0.9319 |

Logistic Regression achieved the stronger overall balance of Accuracy, Precision, and F1-score on the held-out test set.

Notebook: `Task_04_Sentiment_Analysis/notebooks/sentiment_analysis.ipynb`

## Repository Structure

```text
.
├── README.md
├── requirements.txt
│
├── Task_01_Iris_Classification/
│   ├── dataset/
│   │   └── iris.csv
│   └── notebooks/
│       └── iris_classification.ipynb
│
├── Task_02_Housing_Price_Prediction/
│   ├── dataset/
│   │   └── housing.csv
│   └── notebooks/
│       └── housing_price_prediction.ipynb
│
├── Task_03_Customer_Churn_Prediction/
│   ├── dataset/
│   │   └── Telco-Customer-Churn.csv
│   └── notebooks/
│       └── customer_churn_prediction.ipynb
│
└── Task_04_Sentiment_Analysis/
    ├── dataset/
    │   └── yelp.csv
    └── notebooks/
        └── sentiment_analysis.ipynb