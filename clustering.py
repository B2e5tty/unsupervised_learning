import os
import time
import warnings
from itertools import combinations
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import numpy as np
import pandas as pd
import kmedoids
import umap

from wordcloud import WordCloud
from sentence_transformers import SentenceTransformer
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_samples, silhouette_score)
from sklearn.preprocessing import normalize

matplotlib.use("Agg")
warnings.filterwarnings("ignore", message="Glyph")
warnings.filterwarnings("ignore", category=FutureWarning)

"""
config
"""
transformed_dataset = "preprocessed/transformed_comments.csv"
out_dir = "results/clustering"
K = 3   # number of clusters 
features = "combined"
svd_components = 150
embedding_model = "sentence-transformers/LaBSE"
top_terms = 15
N_reprsentative = 5
RUN_TSNE = True
RUN_UMAP = True
RUN_WORDCLOUDS = True
RUN_SCALABILITY = True

algorithms = {"kmeans": "K-Means", "kmedoids": "K-Medoids", "agglomerative": "Agglomerative (Ward)"}

"""
Fonts
"""
def setup_fonts():
    available = {f.name: f.fname for f in fm.fontManager.ttflist}
    for name in ["Nirmala UI", "Noto Sans Ethiopic", "Abyssinica SIL", "Noto Serif Ethiopic"]:
        if name in available:
            plt.rcParams["font.family"] = name
            plt.rcParams["axes.unicode_minus"] = False
            return available[name]
    print("WARNING: no Ethiopic font found; Amharic words will show as boxes in plots. "
          "Install 'Noto Sans Ethiopic' to fix this.")
    return None

"""
Features
"""
def tfidf_svd(texts, **kwargs):
    X = TfidfVectorizer(sublinear_tf=True, **kwargs).fit_transform(texts)
    k = max(2, min(svd_components, X.shape[1] - 1, X.shape[0] - 1))
    Z = TruncatedSVD(n_components=k, random_state=42).fit_transform(X)
    return normalize(Z)

def build_features(df):
    if features == "embeddings":
        model = SentenceTransformer(embedding_model)
        return model.encode(df["text_clean"].tolist(), batch_size=64, show_progress_bar=True,
                            normalize_embeddings=True)
    parts = []
    if features in ("word", "combined"):
        parts.append(tfidf_svd(df["text_stemmed"], tokenizer=str.split, token_pattern=None,
                               lowercase=False, ngram_range=(1, 2), min_df=3, max_df=0.9))
    if features in ("char", "combined"):
        parts.append(tfidf_svd(df["text_tokens"], analyzer="char_wb", ngram_range=(2, 5),
                               min_df=3, max_df=0.9, max_features=60000))
    return normalize(np.hstack(parts)) if len(parts) > 1 else parts[0]

"""
Algorithms
"""
def cosine_distance_matrix(Z):
    Z32 = Z.astype(np.float32)
    D = 1.0 - Z32 @ Z32.T
    np.clip(D, 0, 2, out=D)
    np.fill_diagonal(D, 0)
    return D

def kmedoids_fallback(D, k, n_init=10, max_iter=100, seed=42):
    rng = np.random.RandomState(seed)
    n = D.shape[0]
    best_cost, best_labels = np.inf, None
    for _ in range(n_init):
        medoids = rng.choice(n, k, replace=False)
        for _ in range(max_iter):
            labels = D[:, medoids].argmin(axis=1)
            new = medoids.copy()
            for c in range(k):
                members = np.where(labels == c)[0]
                if len(members):
                    new[c] = members[D[np.ix_(members, members)].sum(axis=1).argmin()]
            if np.array_equal(new, medoids):
                break
            medoids = new
        labels = D[:, medoids].argmin(axis=1)
        cost = D[np.arange(n), medoids[labels]].sum()
        if cost < best_cost:
            best_cost, best_labels = cost, labels
    return best_labels

def run_kmeans(Z, k=K):
    t0 = time.perf_counter()
    labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(Z)
    return labels, time.perf_counter() - t0

def run_kmedoids(Z, k=K):
    t0 = time.perf_counter()
    D = cosine_distance_matrix(Z)
    try:
        best = None
        for seed in range(5):                       
            res = kmedoids.fasterpam(D, k, random_state=42 + seed)
            if best is None or res.loss < best.loss:
                best = res
        labels = np.asarray(best.labels)
    except ImportError:
        labels = kmedoids_fallback(D, k)
    return labels, time.perf_counter() - t0

def run_agglomerative(Z, k=K):
    t0 = time.perf_counter()
    labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(Z)
    return labels, time.perf_counter() - t0

def align_to(ref, other, k=K):
    M = np.zeros((k, k), dtype=int)
    for r, o in zip(ref, other):
        M[r, o] += 1
    rows, cols = linear_sum_assignment(-M)
    mapping = {c: r for r, c in zip(rows, cols)}
    return np.array([mapping[o] for o in other])

"""
Metrics
"""
def internal_metrics(Z, labels):
    if len(set(labels)) < 2:
        return {"silhouette": np.nan, "davies_bouldin": np.nan, "calinski_harabasz": np.nan}
    sample = 10000 if len(Z) > 10000 else None
    return {
        "silhouette": silhouette_score(Z, labels, metric="cosine", sample_size=sample,
                                       random_state=42),
        "davies_bouldin": davies_bouldin_score(Z, labels),       # lower is better
        "calinski_harabasz": calinski_harabasz_score(Z, labels),  # higher is better
    }

"""
Cluster analysis
"""
def term_scores(df, labels_by_algo, top_n=60):
    """Dominant words/phrases: terms whose mean TF-IDF in the cluster exceeds the overall mean."""
    vec = TfidfVectorizer(tokenizer=str.split, token_pattern=None, lowercase=False,
                          ngram_range=(1, 2), min_df=3, max_df=0.9, sublinear_tf=True)
    X = vec.fit_transform(df["text_tokens"])
    terms = np.array(vec.get_feature_names_out())
    overall = np.asarray(X.mean(axis=0)).ravel()
    out = {}
    for algo, labels in labels_by_algo.items():
        for c in sorted(set(labels)):
            mask = labels == c
            score = np.asarray(X[mask].mean(axis=0)).ravel() - overall
            idx = score.argsort()[::-1][:top_n]
            out[(algo, c)] = [(terms[i], float(score[i])) for i in idx if score[i] > 0]
    return out


def representatives(df, Z, mask, n=N_reprsentative):
    members = np.where(mask)[0]
    centroid = normalize(Z[members].mean(axis=0, keepdims=True))[0]
    sims = Z[members] @ centroid
    best = members[sims.argsort()[::-1][:n]]
    return [str(df["comment_text"].iloc[i]).replace("\n", " ")[:160] for i in best]


def analyse_clusters(df, Z, labels_by_algo, scores):
    N = len(df)
    summary, similarity = [], []
    for algo, labels in labels_by_algo.items():
        sil = silhouette_samples(Z, labels, metric="cosine")
        centroids = np.vstack([normalize(Z[labels == c].mean(axis=0, keepdims=True))
                               for c in range(K)])
        sim = centroids @ centroids.T
        for a, b in combinations(range(K), 2):
            similarity.append({"algorithm": algorithms[algo], "cluster_a": a, "cluster_b": b,
                               "centroid_cosine_similarity": round(float(sim[a, b]), 4)})
        for c in range(K):
            mask = labels == c
            lang = df.loc[mask, "language"].value_counts(normalize=True).head(3)
            summary.append({
                "algorithm": algorithms[algo], "cluster": c, "size": int(mask.sum()),
                "percent": round(100 * mask.sum() / N, 1),
                "mean_silhouette": round(float(sil[mask].mean()), 4),
                "top_terms": ", ".join(t for t, _ in scores[(algo, c)][:top_terms]),
                "language_mix": ", ".join(f"{l} {p:.0%}" for l, p in lang.items()),
                "representative_comments": " || ".join(representatives(df, Z, mask)),
            })
    return pd.DataFrame(summary), pd.DataFrame(similarity)

"""
Visualisation
"""
def plot_projection(coords, labels_by_algo, title, path):
    fig, axes = plt.subplots(1, len(labels_by_algo), figsize=(5.5 * len(labels_by_algo), 5),
                             sharex=True, sharey=True)
    cmap = plt.get_cmap("tab10")
    for ax, (algo, labels) in zip(np.atleast_1d(axes), labels_by_algo.items()):
        for c in sorted(set(labels)):
            m = labels == c
            ax.scatter(coords[m, 0], coords[m, 1], s=8, alpha=0.6, color=cmap(c),
                       label=f"cluster {c} (n={m.sum()})")
        ax.set_title(algorithms[algo])
        ax.legend(markerscale=2, fontsize=8)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_dendrogram(Z, path):
    L = linkage(Z, method="ward")
    cut = L[-(K - 1), 2]
    fig, ax = plt.subplots(figsize=(11, 5))
    dendrogram(L, truncate_mode="lastp", p=30, show_leaf_counts=True, no_labels=False,
               color_threshold=cut - 1e-9, above_threshold_color="grey", ax=ax)
    ax.axhline(cut, color="red", ls="--", lw=1, label=f"cut for k = {K}")
    ax.set_title("Hierarchical clustering dendrogram (Ward, last 30 merges)")
    ax.set_ylabel("merge distance")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_wordclouds(scores, font_path, fig_dir):
    for algo in algorithms:
        fig, axes = plt.subplots(1, K, figsize=(5 * K, 4))
        for c, ax in zip(range(K), axes):
            freqs = dict(scores[(algo, c)]) or {"(none)": 1.0}
            wc = WordCloud(width=700, height=450, background_color="white", font_path=font_path,
                           max_words=60, random_state=42).generate_from_frequencies(freqs)
            ax.imshow(wc, interpolation="bilinear")
            ax.set_title(f"{algorithms[algo]} - cluster {c}")
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(fig_dir, f"wordcloud_{algo}.png"), dpi=130)
        plt.close(fig)

def plot_metrics(metrics, path):
    cols = [("silhouette", "Silhouette (higher = better)"),
            ("davies_bouldin", "Davies-Bouldin (lower = better)"),
            ("calinski_harabasz", "Calinski-Harabasz (higher = better)"),
            ("runtime_sec", "Runtime, seconds")]
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, (col, title) in zip(axes, cols):
        ax.bar(metrics["algorithm"], metrics[col], color=["#4c72b0", "#55a868", "#c44e52"])
        ax.set_title(title, fontsize=10)
        ax.tick_params(axis="x", labelrotation=20)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def plot_scalability(df, path):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    for algo in algorithms:
        ax.plot(df["n_comments"], df[algo], marker="o", label=algorithms[algo])
    ax.set_xlabel("number of comments")
    ax.set_ylabel("runtime (seconds)")
    ax.set_yscale("log")
    ax.set_title("Scalability")
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)

def scalability_test(Z):
    N = len(Z)
    sizes = [s for s in (500, 1000, 2000, 4000, 8000) if s < N] + [N]
    rng = np.random.RandomState(42)
    rows = []
    for n in sizes:
        Zs = Z[rng.choice(N, n, replace=False)] if n < N else Z
        rows.append({"n_comments": n,
                     "kmeans": run_kmeans(Zs)[1],
                     "kmedoids": run_kmedoids(Zs)[1],
                     "agglomerative": run_agglomerative(Zs)[1]})
    return pd.DataFrame(rows)

def safe(step, fn, *args):
    try:
        fn(*args)
        print(f"  saved: {step}")
    except Exception as e:                                   
        print(f"  skipped {step}: {type(e).__name__}: {e}")

"""
Main
"""
def main():
    fig_dir = os.path.join(out_dir, "figures")
    os.makedirs(fig_dir, exist_ok=True)
    font_path = setup_fonts()

    df = pd.read_csv(transformed_dataset, encoding="utf-8-sig")
    df = df[df["text_tokens"].fillna("").str.strip() != ""].reset_index(drop=True)
    if "comment_id" not in df.columns:
        df.insert(0, "comment_id", np.arange(len(df)))
    print(f"{len(df)} comments, features = {features}")

    Z = build_features(df)
    print(f"feature matrix: {Z.shape}; all-zero rows: {(np.linalg.norm(Z, axis=1) == 0).sum()}")

    # --- run the three algorithms on the same features
    results = {"kmeans": run_kmeans(Z), "kmedoids": run_kmedoids(Z),
               "agglomerative": run_agglomerative(Z)}
    ref = results["kmeans"][0]
    labels_by_algo = {"kmeans": ref,
                      "kmedoids": align_to(ref, results["kmedoids"][0]),
                      "agglomerative": align_to(ref, results["agglomerative"][0])}

    # --- evaluation (internal metrics + runtime)
    rows = []
    for algo, labels in labels_by_algo.items():
        m = internal_metrics(Z, labels)
        rows.append({"algorithm": algorithms[algo], **{k: round(v, 4) for k, v in m.items()},
                     "runtime_sec": round(results[algo][1], 3),
                     "cluster_sizes": "/".join(str(int((labels == c).sum())) for c in range(K))})
    metrics = pd.DataFrame(rows)
    metrics.to_csv(os.path.join(out_dir, "clustering_metrics.csv"), index=False)
    print("\n" + metrics.to_string(index=False))

    names = list(algorithms)
    agree = pd.DataFrame(
        [[round(adjusted_rand_score(labels_by_algo[a], labels_by_algo[b]), 4) for b in names]
         for a in names], index=[algorithms[n] for n in names], columns=[algorithms[n] for n in names])
    agree.to_csv(os.path.join(out_dir, "algorithm_agreement.csv"))
    print("\nAgreement between algorithms (ARI):\n" + agree.to_string())

    # --- cluster analysis
    scores = term_scores(df, labels_by_algo)
    summary, similarity = analyse_clusters(df, Z, labels_by_algo, scores)
    summary.to_csv(os.path.join(out_dir, "cluster_summary.csv"), index=False, encoding="utf-8-sig")
    similarity.to_csv(os.path.join(out_dir, "cluster_similarity.csv"), index=False)
    print("\n" + summary[["algorithm", "cluster", "size", "percent", "mean_silhouette",
                          "language_mix"]].to_string(index=False))

    out = df.copy()
    for algo, labels in labels_by_algo.items():
        out[f"{algo}_cluster"] = labels
    out.to_csv(os.path.join(out_dir, "clustered_comments.csv"), index=False, encoding="utf-8-sig")

    # --- visualisations
    print("\nFigures:")
    safe("metrics_comparison.png", plot_metrics, metrics, os.path.join(fig_dir, "metrics_comparison.png"))
    safe("dendrogram.png", plot_dendrogram, Z, os.path.join(fig_dir, "dendrogram.png"))
    safe("projection_pca.png", lambda: plot_projection(
        PCA(n_components=2, random_state=42).fit_transform(Z), labels_by_algo,
        "PCA projection", os.path.join(fig_dir, "projection_pca.png")))
    if RUN_TSNE:
        safe("projection_tsne.png", lambda: plot_projection(
            TSNE(n_components=2, perplexity=min(30, (len(Z) - 1) / 3), init="pca",
                 learning_rate="auto", random_state=42).fit_transform(Z),
            labels_by_algo, "t-SNE projection", os.path.join(fig_dir, "projection_tsne.png")))
    if RUN_UMAP:
        def umap_plot():
            coords = umap.UMAP(n_components=2, metric="cosine", random_state=42).fit_transform(Z)
            plot_projection(coords, labels_by_algo, "UMAP projection",
                            os.path.join(fig_dir, "projection_umap.png"))
        safe("projection_umap.png", umap_plot)
    if RUN_WORDCLOUDS:
        safe("wordcloud_*.png", plot_wordclouds, scores, font_path, fig_dir)
    if RUN_SCALABILITY:
        def scal():
            s = scalability_test(Z)
            s.round(3).to_csv(os.path.join(out_dir, "scalability.csv"), index=False)
            plot_scalability(s, os.path.join(fig_dir, "scalability.png"))
            print("\n" + s.round(3).to_string(index=False))
        safe("scalability.png / scalability.csv", scal)

    print(f"\nDone. Results in ./{out_dir}/")


if __name__ == "__main__":
    main()
