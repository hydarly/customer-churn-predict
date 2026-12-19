"""
Mini Customer Churn Prediction
A small beginner-friendly classification project.
"""

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


DATA_FILE = "Telco_DataSet.csv"


def main():
    # 1. Load the dataset
    data = pd.read_csv(DATA_FILE)

    # 2. Basic cleaning
    data["TotalCharges"] = pd.to_numeric(
        data["TotalCharges"], errors="coerce"
    )
    data = data.dropna(subset=["Churn"]).copy()

    # 3. Separate input features (X) and target (y)
    X = data.drop(columns=["customerID", "Churn"])
    y = data["Churn"].map({"No": 0, "Yes": 1})

    # 4. Identify numeric and categorical columns
    numeric_columns = X.select_dtypes(include="number").columns
    categorical_columns = X.select_dtypes(exclude="number").columns

    # 5. Prepare data: fill missing values, scale numbers, encode categories
    numeric_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    categorical_steps = Pipeline([
        ("fill_missing", SimpleImputer(strategy="most_frequent")),
        ("encode", OneHotEncoder(handle_unknown="ignore")),
    ])

    preparation = ColumnTransformer([
        ("numbers", numeric_steps, numeric_columns),
        ("categories", categorical_steps, categorical_columns),
    ])

    # 6. Build and train one simple classification model
    model = Pipeline([
        ("preparation", preparation),
        ("classifier", LogisticRegression(max_iter=1000)),
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model.fit(X_train, y_train)

    # 7. Evaluate the model
    predictions = model.predict(X_test)

    print("\nAccuracy:", round(accuracy_score(y_test, predictions), 3))
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Customer stays", "Customer leaves"],
            zero_division=0,
        )
    )

    # 8. Demonstrate a prediction for one customer from the test set
    customer = X_test.iloc[[0]]
    probability = model.predict_proba(customer)[0][1]
    prediction = model.predict(customer)[0]

    print("\nExample prediction:")
    print("Predicted result:", "Leaves" if prediction == 1 else "Stays")
    print("Churn probability:", f"{probability:.1%}")


if __name__ == "__main__":
    main()
