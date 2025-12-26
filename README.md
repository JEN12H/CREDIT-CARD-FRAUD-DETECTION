# Credit Card Fraud Detection

This repository contains a comprehensive machine learning project focused on detecting credit card fraud using advanced techniques to handle highly imbalanced datasets. The project implements a complete ML pipeline from data loading to model evaluation and explainability.

## Table of Contents

- [Description](#description)
- [Business Problem](#business-problem)
- [Features](#features)
- [Dataset](#dataset)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Models Implemented](#models-implemented)
- [Evaluation Metrics](#evaluation-metrics)
- [Exploratory Data Analysis](#exploratory-data-analysis)
- [Results](#results)
- [License](#license)
- [Contributing](#contributing)

## Description

The project demonstrates how to handle extreme class imbalance (only 0.172% positive class) in machine learning for fraud detection. It features the use of various algorithms including Isolation Forest and explainability techniques like SHAP values to understand feature importance.

## Business Problem

**Decision the Business Needs to Make**: Which transactions should be flagged for review or automatically declined to prevent fraud?

**How ML Helps**: Machine learning can detect complex patterns in transaction data that indicate fraudulent behavior, far exceeding rule-based systems in accuracy and adaptability.

**ML Task Definition**: Binary classification problem with extreme class imbalance.

**Target Variable**: Class (0 = legitimate, 1 = fraud)

**Features**: V1-V28 (PCA components), Time, Amount

**Challenge**: Only 0.172% positive class (492 frauds / 284,807 transactions)

## Features

- **Data Handling**: Loading and preprocessing of credit card transaction data
- **Imbalanced Dataset Management**: Techniques like SMOTE (Synthetic Minority Over-sampling Technique) for handling class imbalance
- **Multiple ML Models**: Implementation of various classification algorithms
- **Model Evaluation**: Comprehensive evaluation using multiple metrics suitable for imbalanced datasets
- **Explainability**: Use of SHAP (SHapley Additive exPlanations) for feature importance analysis
- **Data Visualization**: Plots for class distribution, transaction amounts, time distributions
- **Exploratory Data Analysis (EDA)**: In-depth analysis of the dataset characteristics

## Dataset

The dataset used is the Credit Card Fraud Detection dataset from Kaggle, containing transactions made by credit cards in September 2013 by European cardholders.

**Download Link**: [https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

**Key Characteristics**:
- 284,807 transactions
- 492 fraudulent transactions (0.172%)
- 31 features: V1-V28 (PCA-transformed features), Time, Amount, Class
- No missing values
- Features V1-V28 are anonymized using PCA for privacy

**Note**: Due to confidentiality issues, the original features and more background information about the data are not provided.

## Requirements

- Python 3.7+
- Libraries:
  - pandas
  - numpy
  - matplotlib
  - seaborn
  - scikit-learn
  - imbalanced-learn
  - xgboost
  - lightgbm
  - shap

## Installation

1. Clone this repository:
```bash
git clone https://github.com/your-username/credit-card-fraud-detection.git
cd credit-card-fraud-detection
```

2. Install the required packages using pip:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap
```

Or using conda:
```bash
conda install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn xgboost lightgbm shap
```

## Usage

1. Download the dataset from Kaggle and place the `creditcard.csv` file in the project directory.

2. Run the Python script:
```bash
python CREDIT_CARD_FRAUD_DETECTION.py
```

The script will execute the following steps:
- Load and explore the dataset
- Perform exploratory data analysis (EDA)
- Visualize class distributions and feature relationships
- Handle class imbalance using SMOTE
- Train multiple machine learning models
- Evaluate model performance using various metrics
- Generate SHAP explanations for feature importance

## Models Implemented

The project implements and compares the following machine learning models:

1. **Logistic Regression** - Baseline linear model
2. **Random Forest** - Ensemble method using decision trees
3. **Isolation Forest** - Unsupervised anomaly detection algorithm
4. **Naive Bayes** - Probabilistic classifier
5. **XGBoost** - Gradient boosting framework
6. **LightGBM** - Fast, distributed gradient boosting framework

## Evaluation Metrics

Given the imbalanced nature of the dataset, the project uses multiple evaluation metrics:

- **Precision**: True Positives / (True Positives + False Positives)
- **Recall**: True Positives / (True Positives + False Negatives)
- **F1-Score**: Harmonic mean of precision and recall
- **ROC-AUC**: Area under the Receiver Operating Characteristic curve
- **Average Precision**: Area under the precision-recall curve
- **Confusion Matrix**: Detailed breakdown of predictions

## Exploratory Data Analysis

Key findings from the EDA:

1. **Class Imbalance**: Extreme imbalance with only 0.172% fraudulent transactions
2. **Transaction Amounts**: Most fraudulent transactions have lower amounts compared to legitimate ones
3. **Time Distribution**: Analysis of transaction timing patterns
4. **Feature Importance**: V1-V28 are PCA components, making direct interpretation complex but crucial for detection

## Results

The project compares model performance and provides insights into:

- Model accuracy on imbalanced data
- Trade-offs between precision and recall
- Feature importance using SHAP values
- Visualizations of model predictions and explanations

*Note: Specific performance metrics will vary based on the exact implementation and data splits.*

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](LICENSE) file for details.

## Contributing

Feel free to fork this repository and submit pull requests. For major changes, please open an issue first to discuss what you would like to change.

**Suggestions for contributions**:
- Additional model implementations
- Hyperparameter tuning
- Advanced feature engineering
- Deployment to production environments
- Web interface for model predictions
