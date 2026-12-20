"""Обучение модели предсказания цены (Inside Airbnb, Лондон).

Читает CSV из S3, обучает sklearn Pipeline, считает метрики на test
и сохраняет model.pkl в MODEL_DIR. Параметры S3 берутся из переменных окружения.
"""
import json
import logging
import os
import pickle
import sys
from pathlib import Path

import boto3
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import (mean_absolute_error, mean_squared_error,
                             median_absolute_error, r2_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")

RANDOM_STATE = 42
TARGET = "price"
DROP_COLUMNS = ["listing_id", "snapshot_date"]


def get_required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Не задана переменная окружения {name}")
    return value


def read_s3_csv(bucket: str, key: str) -> pd.DataFrame:
    """Читает CSV из S3 (get_object) и возвращает DataFrame."""
    s3 = boto3.client(
        "s3",
        endpoint_url=os.environ.get("S3_ENDPOINT_URL") or None,
        aws_access_key_id=get_required_env("AWS_ACCESS_KEY_ID"),
        aws_secret_access_key=get_required_env("AWS_SECRET_ACCESS_KEY"),
        region_name=os.environ.get("AWS_DEFAULT_REGION") or None,
    )
    response = s3.get_object(Bucket=bucket, Key=key)
    return pd.read_csv(response["Body"])


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET] + DROP_COLUMNS)
    y = df[TARGET]
    return train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)


def build_pipeline(X: pd.DataFrame, n_estimators: int = 200,
                   min_samples_leaf: int = 2, max_depth=None) -> Pipeline:
    categorical = X.select_dtypes(include="object").columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]

    preprocessor = ColumnTransformer([
        ("numbers", Pipeline([
            ("fill", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), numeric),
        ("category", Pipeline([
            ("fill", SimpleImputer(strategy="constant", fill_value="missing")),
            ("encode", OneHotEncoder(handle_unknown="infrequent_if_exist",
                                     min_frequency=20, sparse_output=False)),
        ]), categorical),
    ], remainder="drop")

    return Pipeline([
        ("prepare", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=RandomForestRegressor(n_estimators=n_estimators,
                                            min_samples_leaf=min_samples_leaf,
                                            max_depth=max_depth,
                                            n_jobs=-1, random_state=RANDOM_STATE),
            func=np.log1p, inverse_func=np.expm1)),
    ])


def regression_metrics(y_true, pred) -> dict:
    return {
        "MAE": float(mean_absolute_error(y_true, pred)),
        "MedianAE": float(median_absolute_error(y_true, pred)),
        "RMSE": float(mean_squared_error(y_true, pred) ** 0.5),
        "R2": float(r2_score(y_true, pred)),
    }


def main() -> None:
    bucket = get_required_env("S3_BUCKET")
    key = get_required_env("S3_KEY")
    model_dir = Path(os.environ.get("MODEL_DIR", "/models"))
    model_dir.mkdir(parents=True, exist_ok=True)

    log.info("Чтение s3://%s/%s", bucket, key)
    df = read_s3_csv(bucket, key)
    log.info("Размер данных: %s", df.shape)

    X_train, X_test, y_train, y_test = split_data(df)
    log.info("train: %s | test: %s", X_train.shape, X_test.shape)

    pipeline = build_pipeline(X_train)
    pipeline.fit(X_train, y_train)

    metrics = regression_metrics(y_test, pipeline.predict(X_test))
    log.info("Метрики на test: %s", {k: round(v, 3) for k, v in metrics.items()})

    model_path = model_dir / "model.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(pipeline, f)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    log.info("Модель сохранена: %s", model_path)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        log.exception("Обучение завершилось с ошибкой")
        sys.exit(1)
