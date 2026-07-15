import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import accuracy_score


DATA_PATH = "loan.csv"
OUT_DIR = "models"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def build_preprocessor(df):
    # identify feature types
    target = "Loan Approved"
    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    # treat 'Age' and incomes and amounts as numeric
    # remaining are categorical
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor


def train_and_save(df, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    target = "Loan Approved"
    X = df.drop(columns=[target])
    y = df[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = build_preprocessor(df)

    models = {
        "LogisticRegression": LogisticRegression(max_iter=1000),
        "RandomForest": RandomForestClassifier(n_estimators=100, random_state=42),
        "GradientBoosting": GradientBoostingClassifier(random_state=42),
    }

    scores = {}

    for name, clf in models.items():
        pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("clf", clf)])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        acc = float(accuracy_score(y_test, preds))
        scores[name] = acc
        # save pipeline (preprocessor + model)
        joblib.dump(pipeline, os.path.join(out_dir, f"{name}.joblib"))

    # save scores
    with open(os.path.join(out_dir, "scores.json"), "w") as f:
        json.dump(scores, f, indent=2)

    print("Training complete. Models and scores saved to:", out_dir)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    df = load_data(DATA_PATH)
    train_and_save(df)
