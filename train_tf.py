import os
import json
import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import tensorflow as tf


DATA_PATH = "loan.csv"
OUT_DIR = "models"


def load_data(path=DATA_PATH):
    df = pd.read_csv(path)
    return df


def build_preprocessor(df):
    target = "Loan Approved"
    X = df.drop(columns=[target])
    numeric_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]

    numeric_transformer = tf.keras.Sequential([
        # placeholder to keep API similar; we'll use sklearn pipeline instead
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), categorical_cols),
        ]
    )
    return preprocessor


def build_model(input_dim):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(input_dim,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def train_and_save(df, out_dir=OUT_DIR):
    os.makedirs(out_dir, exist_ok=True)
    target = "Loan Approved"
    X = df.drop(columns=[target])
    y = df[target].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    preprocessor = build_preprocessor(df)
    # fit and transform
    X_train_t = preprocessor.fit_transform(X_train)
    X_test_t = preprocessor.transform(X_test)

    # input dim
    input_dim = X_train_t.shape[1]
    model = build_model(input_dim)

    early = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)

    history = model.fit(
        X_train_t, y_train,
        validation_split=0.1,
        epochs=200,
        batch_size=32,
        callbacks=[early],
        verbose=2
    )

    loss, acc = model.evaluate(X_test_t, y_test, verbose=0)

    # save model and preprocessor
    model_path = os.path.join(out_dir, "TensorFlow")
    model.save(model_path, include_optimizer=False)
    joblib.dump(preprocessor, os.path.join(out_dir, "preprocessor_tf.joblib"))

    # save scores
    scores_path = os.path.join(out_dir, "scores.json")
    scores = {}
    if os.path.exists(scores_path):
        try:
            with open(scores_path) as f:
                scores = json.load(f)
        except Exception:
            scores = {}

    scores["TensorFlow"] = float(acc)
    with open(scores_path, "w") as f:
        json.dump(scores, f, indent=2)

    print(f"TensorFlow model trained. Test accuracy: {acc:.4f}")


if __name__ == "__main__":
    df = load_data(DATA_PATH)
    train_and_save(df)
