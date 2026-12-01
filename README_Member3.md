# Member 3 – Dashboard and Integration

## What this adds
A Streamlit dashboard integrated with the Member 2 handover package.

### Dashboard pages
1. Home – dataset KPIs and topic overview.
2. Research Trends – topic-wise yearly publication counts and percentages.
3. Emerging Topics – rising-topic ranking and declining-topic table.
4. Trend Prediction – historical and forecast topic shares.
5. Paper Recommendations – semantic top-five recommendations using the saved embeddings.
6. Paper Clusters – K-Means cluster sizes and sample papers.

## Folder layout
```text
Member2_Handover/
  data/
  models/
  outputs/
  scripts/
  dashboard/
    app.py
  requirements.txt
  README_Member2.md
  README_Member3.md
```

## Run locally
Open a terminal in the extracted `Research_Intelligence_Member3` project folder (the folder containing `data/`, `models/`, and `dashboard/`) and run:

```bash
python -m venv .venv
# Windows:
.venv\\Scripts\\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run dashboard/app.py
```

The dashboard opens in the browser (normally at http://localhost:8501).

## Integration choices
- The Member 2 Python scripts are standalone command-line scripts, not reusable functions with stable function signatures. The dashboard therefore reads the generated CSV outputs and loads the saved embedding matrix directly.
- Trend, emerging-topic and forecast pages use the already-generated analysis CSVs.
- Semantic recommendations calculate cosine similarity against `paper_embeddings.npy`, excluding the selected paper itself and returning five results.
- Cluster exploration uses `outputs/clustered_research_papers.csv`.

## Data and model consistency
The recommendation page checks that the number of embeddings matches the number of rows in the cleaned dataset. Keep the dataset row order unchanged because each embedding row corresponds to the same-index paper row.

## Known limitations
- Forecasts are exploratory estimates, not guaranteed predictions.
- Topic labels may be multi-label; a paper can contribute to more than one topic.
- Cluster IDs are numeric group labels, not named research fields.
- Paper search currently searches titles, not abstracts.
- The dashboard depends on the Member 2 output files and model assets being present at their expected paths.
