import argparse
import os
from typing import Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

# XGBoost is used as in the notebook
from xgboost import XGBRegressor


TARGET_COLUMN = "Exam_Score"


def load_dataset(csv_path: str) -> pd.DataFrame:
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"CSV not found at {csv_path}")
    df = pd.read_csv(csv_path)
    return df


def split_features_target(df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.Series]:
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in CSV")
    X = df.drop(TARGET_COLUMN, axis=1)
    y = df[TARGET_COLUMN]
    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    numeric_features = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()

    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="mean")),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ]
    )

    model = XGBRegressor(
        n_estimators=200,
        learning_rate=0.1,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective="reg:squarederror",
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", model),
        ]
    )
    return pipeline


def evaluate(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    r2 = r2_score(y_true, y_pred)
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    return {"r2": r2, "mae": mae, "rmse": rmse}


def main():
    parser = argparse.ArgumentParser(description="Train student exam score model")
    parser.add_argument(
        "--data",
        default="StudentPerformanceFactors.csv",
        help="Path to CSV dataset",
    )
    parser.add_argument(
        "--output",
        default="model.joblib",
        help="Path to save trained pipeline",
    )
    parser.add_argument(
        "--streamlined",
        action="store_true",
        help="Use only top features for streamlined model",
    )
    args = parser.parse_args()

    df = load_dataset(args.data)
    
    # Add age column (simulated based on grade level)
    df['Age'] = df['Previous_Scores'].apply(lambda x: 15 + (x // 20))  # Rough age estimation
    
    if args.streamlined:
        # Select only the most important features based on analysis
        top_features = [
            'Hours_Studied', 'Previous_Scores', 'Attendance', 'Sleep_Hours', 'Age'
        ]
        df = df[top_features + ['Exam_Score']]
        print(f"Using streamlined model with {len(top_features)} features")
    
    X, y = split_features_target(df)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    pipeline = build_pipeline(X)
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)
    metrics = evaluate(y_test, y_pred)
    print(
        f"R2: {metrics['r2']*100:.2f}%  MAE: {metrics['mae']:.3f}  RMSE: {metrics['rmse']:.3f}"
    )

    # Display feature importance
    model = pipeline.named_steps['model']
    feature_names = list(X_train.columns)
    
    # XGBoost feature importance (gain)
    importance = model.feature_importances_
    feature_importance = list(zip(feature_names, importance))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    print("\nFeature Importance (Higher = More Important):")
    for feature, imp in feature_importance:
        print(f"  {feature}: {imp:.4f} ({imp/sum(importance)*100:.1f}%)")

    joblib.dump(pipeline, args.output)
    print(f"\nSaved trained pipeline to {args.output}")


if __name__ == "__main__":
    main()


