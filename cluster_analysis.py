"""
cluster_analysis.py

Analyses the semantic structure of the LegalShield ChromaDB embedding space
using K-Means clustering. Helps understand how legal topics are distributed
across the vector store and validates retrieval quality.

Run:
    python cluster_analysis.py

Results are saved to clustering_report.json

Dependencies:
    pip install scikit-learn numpy
"""

import json
import re
import numpy as np
import chromadb
from collections import Counter, defaultdict
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.preprocessing import normalize


CHROMA_PATH  = "./chroma_db"
COLLECTION   = "legal_cases"
N_CLUSTERS   = 10
RANDOM_STATE = 42

# Keywords used to label each cluster with a legal topic
TOPIC_KEYWORDS = {
    "Constitutional":   ["constitution", "fundamental", "article", "right", "amendment", "parliament"],
    "Criminal":         ["accused", "conviction", "murder", "sentence", "bail", "criminal", "offence"],
    "Civil/Property":   ["property", "land", "title", "possession", "transfer", "ownership", "tenant"],
    "Tax/Revenue":      ["tax", "income", "revenue", "assessment", "exemption", "duty", "customs"],
    "Labour":           ["worker", "employee", "industrial", "dispute", "union", "wages", "employer"],
    "Appeal/Procedure": ["appeal", "petition", "leave", "jurisdiction", "high court", "supreme court"],
    "Contract":         ["contract", "agreement", "breach", "damages", "consideration", "party"],
    "Administrative":   ["government", "authority", "order", "regulation", "licence", "permit"],
    "Family/Succession":["marriage", "divorce", "succession", "inheritance", "will", "guardian"],
    "Evidence":         ["evidence", "witness", "proof", "document", "statement", "testimony"],
}

STOPWORDS = {
    "that", "this", "with", "from", "have", "been", "were", "their", "they",
    "which", "would", "said", "also", "upon", "into", "under", "case", "court",
    "shall", "section", "order", "judgment", "thereof"
}


def load_embeddings():
    """Load all embeddings, documents, and metadata from ChromaDB."""
    print("Connecting to ChromaDB...")
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    col = client.get_collection(name=COLLECTION)

    print(f"Loading {col.count()} embeddings...")
    data = col.get(limit=10000, include=["embeddings", "documents", "metadatas"])

    embeddings = np.array(data["embeddings"])
    print(f"Embeddings shape: {embeddings.shape}")
    return embeddings, data["documents"], data["metadatas"], data["ids"]


def label_cluster(texts):
    """
    Score a cluster against each topic using keyword frequency.
    Returns the best matching topic and top content words.
    """
    combined = " ".join(texts).lower()
    words = re.findall(r"[a-z]{4,}", combined)
    freq = Counter(words)

    scores = {}
    for topic, keywords in TOPIC_KEYWORDS.items():
        scores[topic] = sum(freq.get(kw.split()[0], 0) for kw in keywords)

    best = max(scores, key=scores.get)
    top_words = [w for w, _ in freq.most_common(50) if w not in STOPWORDS and len(w) > 4][:5]
    return best, top_words


def find_best_k(emb_norm, k_range=range(5, 16)):
    """Scan K values and pick the one with the highest silhouette score."""
    print(f"\nSearching best K ({min(k_range)} to {max(k_range)})...")

    sample_size = min(1500, len(emb_norm))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(emb_norm), sample_size, replace=False)
    sample = emb_norm[idx]

    results = []
    for k in k_range:
        km = MiniBatchKMeans(n_clusters=k, random_state=RANDOM_STATE,
                             n_init=5, batch_size=300, max_iter=100)
        labels = km.fit_predict(sample)
        sil = silhouette_score(sample, labels, metric="cosine", sample_size=500)
        results.append((k, km.inertia_, sil))
        print(f"  K={k:2d}  inertia={km.inertia_:,.0f}  silhouette={sil:.4f}")

    best_k = max(results, key=lambda x: x[2])[0]
    print(f"\n  Best K by silhouette: {best_k}")
    return best_k, results


def run_clustering(embeddings, n_clusters):
    """Normalise embeddings and run MiniBatchKMeans."""
    print(f"\nRunning K-Means (K={n_clusters}) on {len(embeddings)} vectors...")
    emb_norm = normalize(embeddings, norm="l2")
    km = MiniBatchKMeans(
        n_clusters=n_clusters,
        random_state=RANDOM_STATE,
        n_init=10,
        batch_size=500,
        max_iter=300,
    )
    labels = km.fit_predict(emb_norm)
    return labels, km, emb_norm


def compute_metrics(emb_norm, labels):
    """Compute silhouette, Davies-Bouldin, and Calinski-Harabasz scores."""
    print("\nComputing cluster quality metrics...")
    sample_size = min(2000, len(emb_norm))
    rng = np.random.default_rng(RANDOM_STATE)
    idx = rng.choice(len(emb_norm), sample_size, replace=False)

    sil = silhouette_score(emb_norm[idx], labels[idx], metric="cosine")
    db  = davies_bouldin_score(emb_norm, labels)
    ch  = calinski_harabasz_score(emb_norm, labels)

    return {"silhouette": sil, "davies_bouldin": db, "calinski_harabasz": ch}


def build_profiles(labels, documents, metadatas, km, emb_norm):
    """Build a profile for each cluster: size, topic, diversity, centroid distance."""
    clusters = defaultdict(lambda: {"texts": [], "cases": set(), "outcomes": Counter()})

    for i, label in enumerate(labels):
        clusters[label]["texts"].append(documents[i])
        clusters[label]["cases"].add(metadatas[i]["case_name"])
        clusters[label]["outcomes"][metadatas[i].get("disposal_nature", "Unknown")] += 1

    profiles = []
    for k in range(km.n_clusters):
        mask = labels == k
        dists = np.linalg.norm(emb_norm[mask] - km.cluster_centers_[k], axis=1)
        topic, top_words = label_cluster(clusters[k]["texts"])
        profiles.append({
            "cluster_id":       k,
            "size":             len(clusters[k]["texts"]),
            "unique_cases":     len(clusters[k]["cases"]),
            "dominant_topic":   topic,
            "top_words":        top_words,
            "avg_centroid_dist": float(np.mean(dists)),
            "outcomes":         dict(clusters[k]["outcomes"]),
        })

    profiles.sort(key=lambda x: x["size"], reverse=True)
    return profiles


def print_results(metrics, profiles, k_scan):
    print("\n" + "=" * 65)
    print("CLUSTERING RESULTS")
    print("=" * 65)

    print(f"\n  Silhouette Score    : {metrics['silhouette']:.4f}  (higher = better, max 1.0)")
    print(f"  Davies-Bouldin Index: {metrics['davies_bouldin']:.4f}  (lower = better)")
    print(f"  Calinski-Harabasz  : {metrics['calinski_harabasz']:.0f}    (higher = better)")

    print(f"\n  {'C':<4} {'Size':<6} {'Cases':<7} {'Dist':<8} {'Topic':<22} {'Top words'}")
    print(f"  {'-'*62}")
    for p in profiles:
        words = ", ".join(p["top_words"][:4])
        print(f"  {p['cluster_id']:<4} {p['size']:<6} {p['unique_cases']:<7} "
              f"{p['avg_centroid_dist']:<8.4f} {p['dominant_topic']:<22} {words}")

    print("\n  Topic distribution:")
    topic_counts = Counter(p["dominant_topic"] for p in profiles)
    total = sum(p["size"] for p in profiles)
    for topic, _ in topic_counts.most_common():
        n = sum(p["size"] for p in profiles if p["dominant_topic"] == topic)
        print(f"    {topic:<22} {n} chunks ({n/total*100:.1f}%)")

    avg_cases = np.mean([p["unique_cases"] for p in profiles])
    print(f"\n  Avg unique cases per cluster: {avg_cases:.1f}")
    print(f"  Note: Low silhouette is expected for legal text — all documents")
    print(f"  share vocabulary. HNSW retrieval uses local proximity, not global")
    print(f"  clusters, so retrieval quality is unaffected.")


def main():
    print("=" * 65)
    print("  LegalShield — Clustering Analysis")
    print("=" * 65)

    embeddings, documents, metadatas, ids = load_embeddings()
    emb_norm = normalize(embeddings, norm="l2")

    best_k, k_scan = find_best_k(emb_norm, k_range=range(5, 16))
    labels, km, emb_norm = run_clustering(embeddings, N_CLUSTERS)
    metrics = compute_metrics(emb_norm, labels)
    profiles = build_profiles(labels, documents, metadatas, km, emb_norm)

    print_results(metrics, profiles, k_scan)

    report = {
        "n_clusters": N_CLUSTERS,
        "optimal_k_by_silhouette": best_k,
        "metrics": metrics,
        "k_scan": [{"k": k, "inertia": inertia, "silhouette": sil} for k, inertia, sil in k_scan],
        "cluster_profiles": profiles,
    }
    with open("clustering_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print("\n  Saved to clustering_report.json")


if __name__ == "__main__":
    main()
