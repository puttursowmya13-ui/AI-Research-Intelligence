
import os
import pandas as pd
import plotly.express as px

OUTPUT_DIR = "outputs/forecasting"
VIS_DIR = os.path.join(OUTPUT_DIR, "visualizations")

os.makedirs(VIS_DIR, exist_ok=True)

# Load results
trend_df = pd.read_csv("outputs/topic_trend_analysis.csv")
forecast_df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "future_topic_forecasts.csv")
)
comparison_df = pd.read_csv(
    os.path.join(OUTPUT_DIR, "topic_forecasting_model_comparison.csv")
)

# --------------------------------------------------
# 1. ACTUAL VS FORECASTED TOPIC TRENDS
# --------------------------------------------------

top_topics = (
    forecast_df[forecast_df["year"] == 2028]
    .nlargest(10, "predicted_percentage")["topic"]
    .tolist()
)

actual = trend_df[
    trend_df["topic_list"].isin(top_topics)
][["year", "topic_list", "percentage"]].copy()

actual = actual.rename(columns={
    "topic_list": "topic",
    "percentage": "topic_share"
})

actual["type"] = "Historical"

future = forecast_df[
    forecast_df["topic"].isin(top_topics)
][["year", "topic", "predicted_percentage"]].copy()

future = future.rename(columns={
    "predicted_percentage": "topic_share"
})

future["type"] = "Forecast"

combined = pd.concat([actual, future], ignore_index=True)

fig = px.line(
    combined,
    x="year",
    y="topic_share",
    color="topic",
    line_dash="type",
    markers=True,
    title="Historical and Forecasted Research Topic Trends",
    labels={
        "year": "Year",
        "topic_share": "Topic Share (%)",
        "topic": "Research Topic",
        "type": "Data Type"
    }
)

fig.add_vline(
    x=2025.5,
    line_dash="dash",
    annotation_text="Forecast begins"
)

fig.write_html(
    os.path.join(VIS_DIR, "historical_vs_forecasted_trends.html")
)

# --------------------------------------------------
# 2. FORECAST MODEL COMPARISON
# --------------------------------------------------

comparison_long = comparison_df.melt(
    id_vars="model",
    value_vars=["MAE", "RMSE"],
    var_name="Metric",
    value_name="Error"
)

fig2 = px.bar(
    comparison_long,
    x="model",
    y="Error",
    color="Metric",
    barmode="group",
    title="Forecasting Model Performance Comparison",
    labels={
        "model": "Forecasting Model",
        "Error": "Error (lower is better)"
    }
)

fig2.write_html(
    os.path.join(VIS_DIR, "forecast_model_comparison.html")
)

# --------------------------------------------------
# 3. TOP 15 FORECASTED TOPICS FOR 2028
# --------------------------------------------------

top_2028 = (
    forecast_df[forecast_df["year"] == 2028]
    .nlargest(15, "predicted_percentage")
)

fig3 = px.bar(
    top_2028.sort_values("predicted_percentage"),
    x="predicted_percentage",
    y="topic",
    orientation="h",
    title="Top 15 Predicted Research Topics for 2028",
    labels={
        "predicted_percentage": "Predicted Topic Share (%)",
        "topic": "Research Topic"
    }
)

fig3.write_html(
    os.path.join(VIS_DIR, "top_15_forecasted_topics.html")
)

print("=" * 60)
print("FORECAST VISUALIZATIONS COMPLETED")
print("=" * 60)

print("\nGenerated files:")

for filename in os.listdir(VIS_DIR):
    if filename.endswith(".html"):
        print(os.path.join(VIS_DIR, filename))
