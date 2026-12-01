
import os
import warnings
import numpy as np
import pandas as pd

from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. LOAD DATA
# --------------------------------------------------

INPUT_FILE = "outputs/topic_trend_analysis.csv"
OUTPUT_DIR = "outputs/forecasting"

os.makedirs(OUTPUT_DIR, exist_ok=True)

df = pd.read_csv(INPUT_FILE)

print("=" * 65)
print("RESEARCH TOPIC FORECASTING")
print("=" * 65)

# Use topic share percentages for forecasting
years = sorted(df["year"].unique())

# Hold out the final two years for evaluation
train_years = years[:-2]
test_years = years[-2:]

results = []
forecast_results = []

# Only forecast topics with sufficient historical observations
topic_counts = df.groupby("topic_list")["year"].nunique()
eligible_topics = topic_counts[topic_counts >= 8].index

print("Topics available:", df["topic_list"].nunique())
print("Topics selected:", len(eligible_topics))
print("Training years:", train_years[0], "-", train_years[-1])
print("Testing years:", test_years)


# --------------------------------------------------
# 2. HELPER: FORECAST ONE TOPIC
# --------------------------------------------------

def forecast_topic(history, future_steps):

    values = history["percentage"].to_numpy(dtype=float)
    x = history["year"].to_numpy(dtype=float).reshape(-1, 1)

    predictions = {}

    # Persistence
    predictions["Persistence"] = np.repeat(values[-1], future_steps)

    # Moving average of last 3 observations
    predictions["Moving Average"] = np.repeat(
        np.mean(values[-3:]), future_steps
    )

    # Linear Regression
    model = LinearRegression()
    model.fit(x, values)

    future_years = np.arange(
        int(history["year"].max()) + 1,
        int(history["year"].max()) + future_steps + 1
    ).reshape(-1, 1)

    predictions["Linear Regression"] = model.predict(future_years)

    # Holt's Damped Trend
    try:
        holt_model = ExponentialSmoothing(
            values,
            trend="add",
            damped_trend=True,
            initialization_method="estimated"
        ).fit(optimized=True)

        predictions["Holt Damped"] = holt_model.forecast(future_steps)

    except Exception:
        predictions["Holt Damped"] = np.repeat(values[-1], future_steps)

    return predictions


# --------------------------------------------------
# 3. MODEL EVALUATION
# --------------------------------------------------

print("\nEvaluating forecasting models...")

for topic in eligible_topics:

    topic_data = (
        df[df["topic_list"] == topic]
        .sort_values("year")
    )

    # Reindex to include missing years as zero topic share
    full_series = (
        topic_data.set_index("year")["percentage"]
        .reindex(years, fill_value=0)
    )

    train = pd.DataFrame({
        "year": train_years,
        "percentage": full_series.loc[train_years].values
    })

    actual = full_series.loc[test_years].values

    predictions = forecast_topic(train, len(test_years))

    for model_name, predicted in predictions.items():

        predicted = np.maximum(predicted, 0)

        mae = mean_absolute_error(actual, predicted)
        rmse = np.sqrt(mean_squared_error(actual, predicted))

        results.append({
            "topic": topic,
            "model": model_name,
            "MAE": mae,
            "RMSE": rmse
        })


# --------------------------------------------------
# 4. COMPARE MODELS
# --------------------------------------------------

evaluation_df = pd.DataFrame(results)

model_comparison = (
    evaluation_df.groupby("model")[["MAE", "RMSE"]]
    .mean()
    .sort_values("MAE")
)

evaluation_df.to_csv(
    os.path.join(OUTPUT_DIR, "topic_forecasting_evaluation_details.csv"),
    index=False
)

model_comparison.to_csv(
    os.path.join(OUTPUT_DIR, "topic_forecasting_model_comparison.csv")
)

print("\nMODEL COMPARISON")
print(model_comparison.round(4))

best_model = model_comparison.index[0]

print("\nBest model based on average MAE:", best_model)


# --------------------------------------------------
# 5. FORECAST 2026–2028
# --------------------------------------------------

print("\nGenerating future forecasts...")

future_years = [2026, 2027, 2028]

for topic in eligible_topics:

    topic_data = (
        df[df["topic_list"] == topic]
        .sort_values("year")
    )

    full_series = (
        topic_data.set_index("year")["percentage"]
        .reindex(years, fill_value=0)
    )

    history = pd.DataFrame({
        "year": years,
        "percentage": full_series.values
    })

    predictions = forecast_topic(history, len(future_years))

    selected_predictions = np.maximum(
        predictions[best_model], 0
    )

    for year, value in zip(future_years, selected_predictions):

        forecast_results.append({
            "topic": topic,
            "year": year,
            "predicted_percentage": round(float(value), 4),
            "selected_model": best_model
        })


# --------------------------------------------------
# 6. SAVE FORECASTS
# --------------------------------------------------

forecast_df = pd.DataFrame(forecast_results)

forecast_df.to_csv(
    os.path.join(OUTPUT_DIR, "future_topic_forecasts.csv"),
    index=False
)

print("\nTOP FORECASTED TOPICS FOR 2028")

top_2028 = (
    forecast_df[forecast_df["year"] == 2028]
    .sort_values("predicted_percentage", ascending=False)
    .head(15)
)

print(top_2028.to_string(index=False))

print("\nFiles saved in:", OUTPUT_DIR)

print("\nFORECASTING COMPLETED")
