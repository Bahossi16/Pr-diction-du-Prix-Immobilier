import os
import pickle

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATA_PATH = os.path.join(os.path.dirname(__file__), "boston.csv")


def load_boston_data():
    """Load Boston housing dataset from local CSV or OpenML."""
    if os.path.exists(DATA_PATH):
        df = pd.read_csv(DATA_PATH)
    else:
        dataset = fetch_openml(name="boston", version=1, as_frame=True, parser="liac-arff")
        df = dataset.frame.astype(float)
        df.to_csv(DATA_PATH, index=False)
    X = df.drop(columns=["MEDV"]).to_numpy(dtype=float)
    y = df["MEDV"].to_numpy(dtype=float)
    return X, y


def main():
    X, y = load_boston_data()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    models = {
        "LinearRegression": LinearRegression(),
        "Ridge": Ridge(alpha=1.0),
        "RandomForestRegressor": RandomForestRegressor(n_estimators=200, random_state=42),
    }

    best_name = None
    best_model = None
    best_r2 = float("-inf")

    for name, model in models.items():
        model.fit(X_train_scaled, y_train)
        preds = model.predict(X_test_scaled)
        mae = mean_absolute_error(y_test, preds)
        rmse = float(np.sqrt(mean_squared_error(y_test, preds)))
        r2 = r2_score(y_test, preds)
        print(f"{name}: MAE={mae:.3f} | RMSE={rmse:.3f} | R2={r2:.3f}")
        if r2 > best_r2:
            best_r2 = r2
            best_name = name
            best_model = model

    with open("scaling.pkl", "wb") as f:
        pickle.dump(scaler, f)
    with open("regmodel.pkl", "wb") as f:
        pickle.dump(best_model, f)

    print(f"Saved scaling.pkl and regmodel.pkl ({best_name}, R2={best_r2:.3f})")


if __name__ == "__main__":
    main()
