
import pandas as pd
import numpy as np
from pathlib import Path

INPUT_PATH = "outputs/topic_trend_analysis.csv"
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(INPUT_PATH)

# Create year-topic percentage matrix
pivot = df.pivot_table(
    index="year",
    columns="topic_list",
    values="percentage",
    aggfunc="sum",
    fill_value=0
)

# Count total papers associated with each topic
topic_totals = (
    df.groupby("topic_list")["paper_count"]
    .sum()
)

# Filter rare topics
valid_topics = topic_totals[topic_totals >= 20].index
pivot = pivot[valid_topics]

# Calculate trend slope for every topic
results = []

for topic in pivot.columns:
    years = pivot.index.to_numpy(dtype=float)
    percentages = pivot[topic].to_numpy(dtype=float)

    slope = np.polyfit(years, percentages, 1)[0]

    results.append({
        "topic": topic,
        "total_papers": int(topic_totals[topic]),
        "trend_slope": slope,
        "first_year_percentage": percentages[0],
        "latest_year_percentage": percentages[-1],
        "percentage_change": percentages[-1] - percentages[0]
    })

results_df = pd.DataFrame(results)

# Rank rising and declining topics
rising = results_df.sort_values(
    "trend_slope", ascending=False
).head(20)

declining = results_df.sort_values(
    "trend_slope", ascending=True
).head(20)

# Save results
rising.to_csv(
    OUTPUT_DIR / "emerging_topics.csv", index=False
)

declining.to_csv(
    OUTPUT_DIR / "declining_topics.csv", index=False
)

results_df.to_csv(
    OUTPUT_DIR / "all_topic_trends.csv", index=False
)

print("=" * 65)
print("EMERGING TOPIC ANALYSIS COMPLETED")
print("=" * 65)

print("\nTopics analysed:", len(results_df))

print("\nTOP 20 RISING TOPICS")
print(rising.to_string(index=False))

print("\nTOP 20 DECLINING TOPICS")
print(declining.to_string(index=False))

print("\nSaved:")
print("outputs/emerging_topics.csv")
print("outputs/declining_topics.csv")
print("outputs/all_topic_trends.csv")
