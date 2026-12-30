from pathlib import Path

import numpy as np
import pandas as pd


BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "food_delivery_data.csv"


def main():
    rng = np.random.default_rng(42)
    rows = 1000

    distance_km = rng.uniform(0.5, 15.0, rows).round(2)
    traffic_level = rng.choice(
        ["Low", "Medium", "High"],
        rows,
        p=[0.35, 0.40, 0.25],
    )
    weather = rng.choice(
        ["Clear", "Rainy", "Foggy", "Windy"],
        rows,
        p=[0.55, 0.20, 0.10, 0.15],
    )
    preparation_time_min = rng.integers(5, 31, rows)
    order_hour = rng.integers(8, 24, rows)
    courier_experience_years = rng.integers(0, 11, rows)

    traffic_delay = pd.Series(traffic_level).map(
        {"Low": 0.0, "Medium": 0.8, "High": 1.8}
    ).to_numpy()
    weather_delay = pd.Series(weather).map(
        {"Clear": 0.0, "Rainy": 1.2, "Foggy": 0.9, "Windy": 0.5}
    ).to_numpy()
    peak_hour_delay = np.where(
        np.isin(order_hour, [12, 13, 19, 20, 21]),
        5.0,
        0.0,
    )
    experience_benefit = courier_experience_years * 0.35
    noise = rng.normal(0, 3.0, rows)

    delivery_time_min = (
        preparation_time_min
        + distance_km * (2.2 + traffic_delay + weather_delay)
        + peak_hour_delay
        - experience_benefit
        + noise
    )
    delivery_time_min = np.maximum(delivery_time_min, 10).round(2)

    data = pd.DataFrame(
        {
            "distance_km": distance_km,
            "traffic_level": traffic_level,
            "weather": weather,
            "preparation_time_min": preparation_time_min,
            "order_hour": order_hour,
            "courier_experience_years": courier_experience_years,
            "delivery_time_min": delivery_time_min,
        }
    )
    data.to_csv(DATA_PATH, index=False)
    print("Synthetic dataset saved:", DATA_PATH)
    print("Dataset shape:", data.shape)


if __name__ == "__main__":
    main()
