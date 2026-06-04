# Codsoft_Projects

A collection of machine learning projects focused on predictive modeling and classification tasks. This repository contains three distinct projects showcasing different machine learning techniques and applications.

---

## 📋 Projects Overview

### **Task 1: IMDb Movie Rating Prediction**

**Objective:** Build a machine learning model that predicts IMDb movie ratings for Indian cinema using historical data.

**Dataset:** IMDb Movies India Dataset

**Approach:**
- Compared two powerful algorithms: **Random Forest** and **XGBoost**
- Performed data cleaning and preprocessing on Year, Duration, and Genre columns
- Applied **Target Encoding** for high cardinality categorical features (Director, Actors)
- Standardized features for optimal model performance

**Key Results:**
- **Random Forest:**
  - R-squared Score: **0.78** (captures 78% of rating variance)
  - Mean Squared Error (MSE): 0.41
  - Mean Absolute Error (MAE): 0.43

- **XGBoost:**
  - R-squared Score: **0.77**
  - Mean Squared Error (MSE): 0.42
  - Mean Absolute Error (MAE): 0.44

**Key Insights:**
- The **Director** and **Lead Actors** are the primary drivers of a movie's rating
- The year of release has minimal impact on ratings
- Random Forest slightly outperformed XGBoost for this dataset
- Both models show strong predictive power with 85%+ accuracy on binned rating categories

**Visualizations:**
- Confusion matrix for categorical rating predictions
- Actual vs. Predicted scatter plots for both models
- Feature importance comparison between Random Forest and XGBoost

---

### **Task 2: Advertising Sales Prediction**

**Objective:** Analyze advertising spending patterns and predict sales based on different advertising mediums.

**Dataset:** Advertising Dataset (200 samples)

**Features:**
- TV advertising spend
- Radio advertising spend
- Newspaper advertising spend
- Sales (target variable)

**Approach:**
- Exploratory Data Analysis (EDA) to understand correlations
- Split data into 80% training and 20% testing
- Trained both **Random Forest** and **XGBoost** regressors
- Compared feature importance across models

**Key Results:**
- **Random Forest:**
  - R-squared: **0.9535**
  - MSE: 1.4374
  - MAE: 0.9180

- **XGBoost:**
  - R-squared: **0.9574** (Best performer)
  - MSE: 1.3163
  - MAE: 0.8751

**Key Insights:**
- XGBoost slightly outperformed Random Forest
- TV advertising has the strongest impact on sales
- High correlation between advertising spend and sales
- Both models demonstrate excellent predictive accuracy (>95%)

**Visualizations:**
- Correlation heatmap showing relationships between features
- Feature importance plots for both models
- Model performance comparison tables

---

### **Task 3: Credit Card Fraud Detection**

**Objective:** Build a classification model to identify fraudulent credit card transactions from legitimate ones.

**Dataset:** Credit Card Dataset (284,807 transactions)
- **Class Distribution:** 284,315 genuine transactions, 492 fraudulent transactions
- **Highly imbalanced dataset** requiring specialized handling

**Features:**
- 28 PCA-transformed features (V1-V28)
- Time (transaction time)
- Amount (transaction amount)
- Class (0=Genuine, 1=Fraud)

**Approach:**
- Standardized 'Time' and 'Amount' features (other features already PCA-transformed)
- Used stratified train-test split to maintain class distribution
- Applied **Random Forest Classifier** with `class_weight='balanced'` to handle imbalance
- Evaluated using Precision, Recall, and F1-score metrics

**Key Results:**
- **Confusion Matrix:**
  - True Negatives: 56,861
  - True Positives: 74
  - False Negatives: 24
  - False Positives: 3

- **Classification Metrics:**
  - **Precision (Fraud):** 0.96 (96% of flagged transactions are actually fraudulent)
  - **Recall (Fraud):** 0.76 (76% of actual fraudulent transactions detected)
  - **F1-Score (Fraud):** 0.85
  - **Overall Accuracy:** 100%

**Key Insights:**
- The model achieves excellent overall accuracy despite severe class imbalance
- Successfully identifies most fraudulent transactions (76% recall)
- Very few false positives (only 3 genuine transactions flagged as fraud)
- The balanced class weights help mitigate the extreme imbalance (0.17% fraud rate)

**Visualizations:**
- Class distribution histogram showing severe imbalance
- Confusion matrix heatmap for fraud vs. genuine classification
- Classification report with detailed metrics

---

## 📊 Technical Stack

- **Language:** Python
- **Libraries:**
  - `pandas` - Data manipulation and analysis
  - `numpy` - Numerical computing
  - `scikit-learn` - Machine learning models and metrics
  - `xgboost` - XGBoost regression and classification
  - `matplotlib` - Visualization
  - `seaborn` - Statistical data visualization

- **Notebooks:** Jupyter Notebooks (`.ipynb`)
- **Environment:** Google Colab

---

## 🎯 Model Comparison Summary

| Task | Best Model | R² / Accuracy | Key Metric |
|------|-----------|--------------|-----------|
| **Task 1: Movie Ratings** | Random Forest | 0.78 R² | Strong feature importance ranking |
| **Task 2: Sales Prediction** | XGBoost | 0.9574 R² | TV advertising has highest impact |
| **Task 3: Fraud Detection** | Random Forest (Balanced) | 100% Accuracy | 76% fraud recall, 0.96 precision |

---

## 📁 Repository Structure

```
Codsoft_Projects/
├── README.md                 # This file
├── Task_1.ipynb             # IMDb Movie Rating Prediction
├── Task_2.ipynb             # Advertising Sales Prediction
└── Task_3.ipynb             # Credit Card Fraud Detection
```

---

## 🚀 Usage

1. **Open any Jupyter notebook** in Google Colab or your local Jupyter environment
2. **Run cells sequentially** to execute the complete analysis pipeline
3. **View visualizations** inline to understand patterns and model performance
4. **Modify parameters** as needed for experimentation

---

## 📈 Key Takeaways

- **Ensemble Methods Excel:** Both Random Forest and XGBoost perform exceptionally well across all tasks
- **Data Preprocessing is Critical:** Proper scaling, encoding, and handling of imbalance significantly improve model performance
- **Feature Engineering Matters:** Target encoding and PCA transformations enhance model accuracy
- **Business Insights:** Different features drive predictions in different domains (Directors in movies, TV spend in advertising, transaction patterns in fraud)

---

## 👤 Author

**ViswakowsikK2101**

---

## 📝 License

This project is part of the Codsoft internship program.

---

*Last Updated: 2024*
