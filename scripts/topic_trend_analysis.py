
import pandas as pd
from pathlib import Path

# Load cleaned research dataset
DATA_PATH = "data/research_papers_cleaned.csv"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH)

# Extract individual topics from semicolon-separated topic labels
df["topics"] = df["topics"].fillna("")

df["topic_list"] = df["topics"].apply(
    lambda x: [topic.strip() for topic in x.split(";") if topic.strip()]
)

# Convert each paper-topic pair into a separate row
topic_df = df.explode("topic_list")

topic_df = topic_df.dropna(subset=["topic_list"])

# Count papers per topic per year
trend_counts = (
    topic_df.groupby(["year", "topic_list"])
    .size()
    .reset_index(name="paper_count")
)

# Calculate topic percentage within each year
year_totals = (
    df.groupby("year")
    .size()
    .reset_index(name="total_papers")
)

trend_counts = trend_counts.merge(year_totals, on="year")

trend_counts["percentage"] = (
    trend_counts["paper_count"] /
    trend_counts["total_papers"] * 100
)

# Save results
trend_counts.to_csv(
    OUTPUT_DIR / "topic_trend_analysis.csv",
    index=False
)

print("=" * 60)
print("TOPIC TREND ANALYSIS COMPLETED")
print("=" * 60)

print("\nTotal papers:", len(df))
print("Unique topics:", topic_df["topic_list"].nunique())

print("\nTop 15 topics overall:")
print(
    topic_df["topic_list"]
    .value_counts()
    .head(15)
    .to_string()
)

print("\nYear-wise topic trend sample:")
print(trend_counts.head(20).to_string(index=False))

print("\nSaved: outputs/topic_trend_analysis.csv")
