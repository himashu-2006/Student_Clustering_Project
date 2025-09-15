# Student Performance Clustering - Unsupervised Learning Project

This project demonstrates an end-to-end unsupervised learning workflow for clustering student performance using:
- PCA for dimensionality reduction
- K-Means for clustering
- t-SNE for visualization
- Elbow method and Silhouette score for cluster selection
- A simple hyperparameter search (Grid-like) over number of clusters

## Structure
- `generate_data.py` - generates a synthetic student performance dataset (CSV).
- `src/clustering_pipeline.py` - main script: data loading, preprocessing, PCA, clustering, visualization (plotly).
- `requirements.txt` - Python dependencies.
- `data/student_performance.csv` - generated dataset (if you run generate_data).
- `outputs/` - saved plots and artifacts.
- `student_clustering_project.zip` - zipped project (this archive).

## Quick start
1. Create a virtualenv and install requirements:
```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

2. Generate synthetic data:
```bash
python generate_data.py --out data/student_performance.csv --n 800
```

3. Run the clustering pipeline:
```bash
python src/clustering_pipeline.py --data data/student_performance.csv --out outputs
```

4. Open HTML plots in `outputs/` (Plotly HTML files).

## Notes
- This project uses a reproducible synthetic dataset so you can run it offline.
- The "Grid-like" search shows how to tune n_clusters and number of PCA components.