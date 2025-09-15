#!/usr/bin/env python3
"""
Clustering pipeline for student performance dataset
Generates PNG plots, grid search results, dendrogram, t-SNE, centroids.
"""

import argparse
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.metrics import silhouette_score, davies_bouldin_score
from sklearn.manifold import TSNE
from scipy.cluster.hierarchy import dendrogram, linkage
import matplotlib.pyplot as plt
import seaborn as sns


def run_pipeline(data_file, out_dir, use_pca=True, n_pca=2, kmin=2, kmax=10):
    os.makedirs(out_dir, exist_ok=True)

    # load data
    df = pd.read_csv(data_file)
    features = df.select_dtypes(include=[np.number]).drop(columns=["final_score"], errors="ignore")
    X = features.values

    # scale
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA
    if use_pca:
        pca = PCA(n_components=n_pca, random_state=42)
        X_reduced = pca.fit_transform(X_scaled)
    else:
        X_reduced = X_scaled

    # elbow, silhouette, davies–bouldin
    inertias, silhouettes, db_scores = [], [], []
    K = range(kmin, kmax + 1)
    for k in K:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(X_reduced)
        inertias.append(kmeans.inertia_)
        silhouettes.append(silhouette_score(X_reduced, labels))
        db_scores.append(davies_bouldin_score(X_reduced, labels))

    # save grid search results
    grid_df = pd.DataFrame({
        "n_clusters": list(K),
        "inertia": inertias,
        "silhouette": silhouettes,
        "davies_bouldin": db_scores
    })
    grid_df.to_csv(os.path.join(out_dir, "grid_search_results.csv"), index=False)

    # plot elbow + silhouette + db
    plt.figure(figsize=(8, 5))
    plt.plot(K, inertias, "o-", label="Inertia (Elbow)")
    plt.plot(K, silhouettes, "s--", label="Silhouette")
    plt.plot(K, db_scores, "d-.", label="Davies–Bouldin")
    plt.xlabel("Number of clusters (k)")
    plt.ylabel("Score")
    plt.title("Elbow, Silhouette & Davies–Bouldin")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "metrics.png"))
    plt.close()

    # best k by silhouette
    k_final = grid_df.loc[grid_df["silhouette"].idxmax(), "n_clusters"]
    kmeans = KMeans(n_clusters=int(k_final), random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_reduced)

    # scatter plot with centroids
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_reduced[:, 0], y=X_reduced[:, 1], hue=labels, palette="Set2", s=60)
    centers = kmeans.cluster_centers_
    plt.scatter(centers[:, 0], centers[:, 1], c="black", s=200, alpha=0.6, marker="X", label="Centroids")
    plt.title(f"KMeans Clusters with Centroids (k={k_final})")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend()
    plt.savefig(os.path.join(out_dir, "kmeans_centroids.png"))
    plt.close()

    # agglomerative clustering
    agg = AgglomerativeClustering(n_clusters=int(k_final))
    labels_h = agg.fit_predict(X_reduced)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_reduced[:, 0], y=X_reduced[:, 1], hue=labels_h, palette="coolwarm", s=60)
    plt.title(f"Agglomerative Clustering (PCA reduced, k={k_final})")
    plt.xlabel("PCA 1")
    plt.ylabel("PCA 2")
    plt.legend(title="Cluster")
    plt.savefig(os.path.join(out_dir, "agg_clusters.png"))
    plt.close()

    # dendrogram
    linked = linkage(X_reduced, method="ward")
    plt.figure(figsize=(10, 6))
    dendrogram(linked, truncate_mode="lastp", p=20, leaf_rotation=45., leaf_font_size=10)
    plt.title("Hierarchical Clustering Dendrogram")
    plt.savefig(os.path.join(out_dir, "dendrogram.png"))
    plt.close()

    # t-SNE visualization
    tsne = TSNE(n_components=2, random_state=42, perplexity=30, learning_rate="auto")
    X_tsne = tsne.fit_transform(X_scaled)
    plt.figure(figsize=(8, 6))
    sns.scatterplot(x=X_tsne[:, 0], y=X_tsne[:, 1], hue=labels, palette="Set2", s=60)
    plt.title("t-SNE Visualization of Clusters")
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    plt.legend(title="Cluster")
    plt.savefig(os.path.join(out_dir, "tsne_clusters.png"))
    plt.close()

    print(f"✅ Results saved in {out_dir}")
    print(f"📊 Best k by silhouette: {k_final}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, help="Path to input CSV")
    parser.add_argument("--out", type=str, default="output", help="Output directory")
    parser.add_argument("--pca", type=int, default=2, help="Number of PCA components")
    parser.add_argument("--use_pca", action="store_true", help="Whether to use PCA")
    parser.add_argument("--kmin", type=int, default=2, help="Minimum clusters for search")
    parser.add_argument("--kmax", type=int, default=10, help="Maximum clusters for search")

    args = parser.parse_args()
    run_pipeline(
        data_file=args.data,
        out_dir=args.out,
        use_pca=args.use_pca,
        n_pca=args.pca,
        kmin=args.kmin,
        kmax=args.kmax,
    )



