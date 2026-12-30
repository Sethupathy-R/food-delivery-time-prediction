# Food Delivery Time Prediction

A Machine Learning regression project that predicts food delivery time in minutes based on distance, traffic level, weather, food preparation time, order hour, and courier experience.

## Dataset

This project uses a **synthetic sample dataset** created for learning and project practice. It is not real company data. The dataset contains 1000 rows and 7 columns and can be regenerated with `generate_dataset.py`.

## Features

- `distance_km` - Distance from the restaurant to the customer
- `traffic_level` - Low, Medium, or High
- `weather` - Clear, Rainy, Foggy, or Windy
- `preparation_time_min` - Food preparation time in minutes
- `order_hour` - Order hour in 24-hour format
- `courier_experience_years` - Delivery partner experience in years

## Target

- `delivery_time_min` - Predicted delivery time in minutes

## Models Compared

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

Categorical features are converted with One-Hot Encoding, and numeric features are scaled with StandardScaler.

## Results

| Model | MAE | RMSE | R2 Score |
|---|---:|---:|---:|
| Linear Regression | 3.88 | 4.80 | 0.9246 |
| Decision Tree Regressor | 5.87 | 7.79 | 0.8016 |
| Random Forest Regressor | 3.87 | 4.81 | 0.9244 |

Linear Regression performed best with the highest R2 Score. The trained model pipeline is saved as `best_model.pkl` when `train_model.py` is run.

## Project Files

- `generate_dataset.py` - Creates the synthetic dataset
- `food_delivery_data.csv` - Dataset
- `train_model.py` - Trains and compares the models
- `app.py` - Streamlit web app
- `requirements.txt` - Required Python packages

## How to Run

Install the required packages:

```bash
pip install -r requirements.txt
```

Generate the dataset:

```bash
python generate_dataset.py
```

Train the models:

```bash
python train_model.py
```

Run the Streamlit app:

```bash
streamlit run app.py
```

Enter the order details in the browser and click **Predict Delivery Time** to see the predicted delivery time in minutes.

## Tech Stack

Python, pandas, NumPy, scikit-learn, joblib, Streamlit
