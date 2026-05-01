# Titanic Survival Prediction

A machine learning project built for the [Kaggle Titanic competition](https://www.kaggle.com/competitions/titanic). The goal is to predict which passengers survived the sinking of the Titanic using passenger data such as age, sex, ticket class, and cabin information.

---

## Project Overview

This notebook covers the full machine learning workflow: data exploration, feature engineering, preprocessing, model training with hyperparameter tuning via cross-validation, and generating predictions on the test set. Six classification algorithms are trained and compared to identify the best-performing model.

---

## Dataset

The dataset is sourced from Kaggle and consists of two files:

- `train.csv` — 891 passengers with known survival outcomes
- `test.csv` — 418 passengers for which survival must be predicted

**Features in the raw dataset:**

| Feature     | Description                                                          |
| ----------- | -------------------------------------------------------------------- |
| PassengerId | Unique passenger identifier                                          |
| Survived    | Target variable (0 = No, 1 = Yes)                                    |
| Pclass      | Ticket class (1 = First, 2 = Second, 3 = Third)                      |
| Name        | Full name                                                            |
| Sex         | Gender                                                               |
| Age         | Age in years (177 missing values in train)                           |
| SibSp       | Number of siblings/spouses aboard                                    |
| Parch       | Number of parents/children aboard                                    |
| Ticket      | Ticket number                                                        |
| Fare        | Passenger fare                                                       |
| Cabin       | Cabin number (heavily missing)                                       |
| Embarked    | Port of embarkation (C = Cherbourg, Q = Queenstown, S = Southampton) |

---

## Feature Engineering

Several new features were derived from the raw data to improve predictive signal:

- **Family_Size** — Sum of `SibSp` and `Parch` plus one (the passenger themselves)
- **Family_Size_Grouped** — Family size bucketed into categories: Alone, Small, Medium, Large
- **Cabin_Assigned** — Binary flag indicating whether a cabin was recorded (1) or missing (0)
- **Ticket_Number_Counts** — Frequency count of each ticket number, used as a proxy for group travel
- **Name_Size** — Character length of the passenger's full name, used as a proxy for social status

---

## Preprocessing Pipeline

A `ColumnTransformer` is used to apply different transformations to each feature type, then wrapped in a `Pipeline` alongside the classifier. This ensures the same transformations are consistently applied to both training and test data with no data leakage.

**Transformer branches:**

| Branch         | Columns                                                            | Steps                         |
| -------------- | ------------------------------------------------------------------ | ----------------------------- |
| `impute`       | Age                                                                | SimpleImputer (most frequent) |
| `ord_pipeline` | Family_Size_Grouped                                                | SimpleImputer, OrdinalEncoder |
| `ohe_pipeline` | Sex, Embarked                                                      | SimpleImputer, OneHotEncoder  |
| `passthrough`  | Pclass, Ticket_Number_Counts, Cabin_Assigned, Name_Size, Age, Fare | No transformation             |

---

## Models and Hyperparameter Tuning

Each model is tuned using `GridSearchCV` with `StratifiedKFold` (5 folds) to preserve class balance across splits. The CV score reported is the mean accuracy across all folds on the training set.

| Model                | Best Parameters                                                                             | CV Accuracy |
| -------------------- | ------------------------------------------------------------------------------------------- | ----------- |
| Random Forest        | criterion=entropy, max_depth=10, min_samples_leaf=1, min_samples_split=10, n_estimators=100 | 0.8300      |
| Decision Tree        | criterion=gini, max_depth=10, min_samples_leaf=4, min_samples_split=15                      | 0.8160      |
| K-Nearest Neighbors  | algorithm=brute, n_neighbors=7, p=1, weights=uniform                                        | 0.8077      |
| Logistic Regression  | C=0.1                                                                                       | 0.8048      |
| SVC                  | C=10, kernel=rbf                                                                            | 0.7991      |
| Gaussian Naive Bayes | var_smoothing=1e-09                                                                         | 0.7795      |

The **Random Forest Classifier** achieved the highest cross-validation accuracy at **83.00%** and was selected as the primary model for generating test predictions.

---

## Repository Structure

```
.
├── titanic.ipynb       # Main notebook: EDA, feature engineering, modeling
├── train.csv           # Training data
├── test.csv            # Test data
├── submission          # Submissions folder
└── README.md
```

---

## Dependencies

- Python 3.12
- pandas
- numpy
- scikit-learn
- seaborn
- matplotlib

Install all dependencies with:

```bash
pip install pandas numpy scikit-learn seaborn matplotlib
```

---

## How to Run

1. Clone this repository
2. Download `train.csv` and `test.csv` from the [Kaggle competition page](https://www.kaggle.com/competitions/titanic/data) and place them in the project root
3. Open and run `titanic.ipynb` from top to bottom

---

## Results Summary

Cross-validation results across all six models show that tree-based ensembles outperform simpler classifiers on this dataset. Random Forest benefits from averaging over many decision trees, reducing variance while maintaining high bias control through depth limiting. The gap between the best (0.8300) and worst (0.7795) model is about 5 percentage points, suggesting the choice of algorithm meaningfully affects performance here.
