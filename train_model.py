from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "food_delivery_data.csv"
MODEL_PATH = BASE_DIR / "best_model.pkl"


def main():
    data = pd.read_csv(DATA_PATH)
    print("Dataset shape:", data.shape)
    print(data.head())

    numeric_features = [
        "distance_km",
        "preparation_time_min",
        "order_hour",
        "courier_experience_years",
    ]
    categorical_features = [
        "traffic_level",
        "weather",
    ]
    features = numeric_features + categorical_features
    target = "delivery_time_min"

    x = data[features]
    y = data[target]

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        random_state=42,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ]
    )

    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree Regressor": DecisionTreeRegressor(random_state=42),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=100,
            max_depth=12,
            random_state=42,
        ),
    }

    results = []

    for model_name, model in models.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", model),
            ]
        )
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)

        mae = mean_absolute_error(y_test, predictions)
        rmse = np.sqrt(mean_squared_error(y_test, predictions))
        r2 = r2_score(y_test, predictions)

        results.append(
            {
                "Model": model_name,
                "MAE": mae,
                "RMSE": rmse,
                "R2 Score": r2,
                "Pipeline": pipeline,
            }
        )

    print("\nModel Comparison:")
    for result in results:
        print(
            result["Model"],
            "| MAE:",
            round(result["MAE"], 2),
            "| RMSE:",
            round(result["RMSE"], 2),
            "| R2 Score:",
            round(result["R2 Score"], 4),
        )

    best_result = max(results, key=lambda result: result["R2 Score"])
    joblib.dump(best_result["Pipeline"], MODEL_PATH)

    print("\nBest Model:", best_result["Model"])
    print("Best R2 Score:", round(best_result["R2 Score"], 4))
    print("Saved Model:", MODEL_PATH)


if __name__ == "__main__":
    main()
