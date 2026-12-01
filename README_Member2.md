# Member 2 – AI/ML and Research Analysis

## 1. Project Overview

This folder contains the AI/ML implementation developed by Member 2 for the AI Research Intelligence project.

The new pipeline uses a dataset of 5,003 research papers collected from OpenAlex, covering 2015–2025.

The main functionalities are:
- Research paper clustering
- Research topic trend analysis
- Emerging and declining topic detection
- Future topic forecasting
- Research paper recommendation
- Recommendation model evaluation

## 2. Dataset

Main cleaned dataset:

`data/research_papers_cleaned.csv`

Number of research papers: 5,003

The original dataset is preserved separately.

## 3. Technologies and Models Used

| Component | Technique |
|---|---|
| Data processing | Pandas, NumPy |
| Text embeddings | Sentence Transformers – all-MiniLM-L6-v2 |
| Clustering | K-Means |
| Text representation | TF-IDF |
| Semantic recommendation | Sentence Transformers and cosine similarity |
| Forecasting | Linear Regression, Holt Damped, Moving Average, Persistence |
| Visualization | Plotly, Matplotlib, Seaborn |
| Evaluation | Silhouette Score, MAE, RMSE, Precision@5, MRR |

## 4. Main Python Scripts

- `prepare_dataset.py` – Cleans and prepares the research paper dataset.
- `embedding_generator.py` – Generates semantic paper embeddings.
- `clustering.py` – Performs K-Means clustering.
- `validate_clusters.py` – Optional utility to inspect representative papers in clusters.
- `topic_trend_analysis.py` – Analyses yearly research topic trends.
- `emerging_topic_analysis.py` – Identifies emerging and declining topics.
- `topic_forecasting.py` – Compares forecasting models and generates future forecasts.
- `forecast_visualizations.py` – Generates forecasting visualizations.
- `paper_recommendation_5003.py` – TF-IDF-based paper recommendation.
- `paper_recommendation_semantic_5003.py` – Semantic similarity-based paper recommendation.
- `evaluate_recommendations.py` – Evaluates recommendation methods.
- `recommendation_evaluation_visualizations.py` – Generates recommendation evaluation charts.

## 5. Important Model Files

Stored inside `models/`:

- `paper_embeddings.npy`
- `cluster_labels.npy`
- `kmeans_model.pkl`
- `tfidf_vectorizer_5003.pkl`
- `tfidf_matrix_5003.pkl`

These files contain previously generated embeddings, clustering results, and TF-IDF representations.

## 6. Important Output Files

### Main outputs (`outputs/`)

- `clustered_research_papers.csv`
- `topic_trend_analysis.csv`
- `emerging_topics.csv`
- `declining_topics.csv`
- `all_topic_trends.csv`
- `paper_recommendations_5003.csv`
- `semantic_paper_recommendations_5003.csv`

### Forecasting (`outputs/forecasting/`)

- `future_topic_forecasts.csv`
- `topic_forecasting_model_comparison.csv`
- `topic_forecasting_evaluation_details.csv`

### Recommendation evaluation (`outputs/recommendation_evaluation/`)

- `model_comparison.csv`
- `tfidf_query_metrics.csv`
- `embedding_query_metrics.csv`

HTML visualizations are available in the corresponding `visualizations` subfolders.

## 7. Evaluation Results

### Clustering
- Selected K: 15
- Silhouette Score: 0.0629

### Forecasting

Best model: Linear Regression

- MAE: 0.5359
- RMSE: 0.5825

### Recommendation Evaluation

| Method | Precision@5 | MRR |
|---|---:|---:|
| TF-IDF | 0.69 | 0.8917 |
| Sentence Transformers | 0.80 | 0.9000 |

Recommendation evaluation used preliminary AI-assisted relevance labels.

## 8. Environment Setup

Install the required libraries using:

`pip install -r requirements.txt`

The project was tested using Python with the required dependencies installed.

## 9. Integration Notes

- The standalone AI/ML modules and their outputs have been tested.
- The generated models and outputs are included for reuse.
- The integration team should connect these modules to the application/backend.
- Verify file paths and dependencies in the integration environment.
- Test the complete application workflow after integration.

**Important:** The new 5,003-paper pipeline is separate from the earlier 780-paper dataset and its experimental citation-verification work. Keep those older files unchanged.