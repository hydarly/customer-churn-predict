# Customer Churn Prediction

A simple machine learning project for predicting customer churn in a telecommunications company using Python and Logistic Regression.

## Project Overview

The project uses customer information to predict whether a customer is likely to leave the company.

It follows a basic machine learning workflow:

1. Load the dataset.
2. Explore and inspect the data.
3. Clean missing and invalid values.
4. Prepare the features and target variable.
5. Split the dataset into training and testing sets.
6. Train a Logistic Regression model.
7. Evaluate the model.
8. Predict churn for new customer records.

## Dataset

**Dataset:** Telco Customer Churn

**Source:** [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)

The dataset contains customer information such as:

- Customer tenure
- Contract type
- Monthly charges
- Total charges
- Internet and phone services
- Churn status

The target column is `Churn`:

- `Yes` = 1
- `No` = 0

## Technologies

- Python
- Pandas
- Scikit-learn

## Project Structure

```text
customer-churn-mini/
│
├── main.py
├── README.md
├── requirements.txt
└── .gitignore
```

## Installation

Clone the repository:

```bash
git clone https://github.com/hydarly/customer-churn-predict.git
cd customer-churn-predict
```

Create and activate a virtual environment:

```bash
python -m venv .venv
```

Windows PowerShell:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset Setup

Download the dataset from Kaggle and place the CSV file in the project root directory.

Expected filename:

```text
WA_Fn-UseC_-Telco-Customer-Churn.csv
```

## Run

Execute the following command:

```bash
python main.py
```

## Model

The project uses Logistic Regression for binary classification.

The model predicts whether a customer is likely to leave the company based on the available customer attributes.

## Evaluation

Model performance is evaluated using classification metrics, including:

- Accuracy
- Precision
- Recall
- F1-score

Actual evaluation results are generated when the model is executed.

## Notes

- The dataset is not included in this repository.
- The virtual environment is excluded from version control.
- This project is a basic implementation of a customer churn prediction workflow.