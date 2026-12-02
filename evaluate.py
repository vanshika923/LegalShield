"""
evaluate.py

Evaluation script for the LegalShield RAG system.
Measures retrieval quality, generation quality, and system latency.

Run:
    python evaluate.py

Results are saved to evaluation_report.json
"""

import time
import re
import json
import statistics
import chromadb
from sentence_transformers import SentenceTransformer
from ollama import Client


OLLAMA_MODEL = "tinyllama"
OLLAMA_HOST  = "http://localhost:11434"
CHROMA_PATH  = "./chroma_db"
COLLECTION   = "legal_cases"
EMBED_MODEL  = "all-MiniLM-L6-v2"


# Ground truth queries with expected keywords for evaluation
# These are based on actual content in the ChromaDB collection
GROUND_TRUTH = [
    {
        "id": "GT-01",
        "query": "What is the scope of the Supreme Court's power under Article 136?",
        "expected_keywords": ["discretion", "special leave", "appeal"],
        "category": "Constitutional",
    },
    {
        "id": "GT-02",
        "query": "What are the provisions of the Industrial Disputes Act regarding settlements?",
        "expected_keywords": ["industrial", "dispute", "settlement"],
        "category": "Labour",
    },
    {
        "id": "GT-03",
        "query": "What are the rights of an accused in criminal proceedings?",
        "expected_keywords": ["accused", "trial", "right"],
        "category": "Criminal",
    },
    {
        "id": "GT-04",
        "query": "How does the court interpret zamindari abolition laws?",
        "expected_keywords": ["zamindari", "land", "abolition"],
        "category": "Property",
    },
    {
        "id": "GT-05",
        "query": "What is the standard of proof in civil appeals?",
        "expected_keywords": ["appeal", "civil", "evidence"],
        "category": "Civil",
    },
    {
        "id": "GT-06",
        "query": "What does the court say about income tax assessment?",
        "expected_keywords": ["income", "tax", "assessment"],
        "category": "Tax",
    },
    {
        "id": "GT-07",
        "query": "What are the principles of natural justice in administrative decisions?",
        "expected_keywords": ["natural justice", "hearing", "decision"],
        "category": "Administrative",
    },
    {
        "id": "GT-08",
        "query": "What is the scope of fundamental rights under Part III of the Constitution?",
        "expected_keywords": ["fundamental", "right", "Constitution"],
        "category": "Constitutional",
    },
]


def get_collection():
    client = chromadb.PersistentClient(path=CHROMA_PATH)
    return client.get_collection(name=COLLECTION)


def embed_query(text, model):
    return model.encode(text).tolist()


def retrieve_with_timing(query, k, embed_model, collection):
    """Retrieve top-k chunks and return them along with query time in seconds."""
    t0 = time.perf_counter()
    q_emb = embed_query(query, embed_model)
    results = collection.query(query_embeddings=[q_emb], n_results=k)
    elapsed = time.perf_counter() - t0

    chunks = []
    if results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            chunks.append({
                "text": doc,
                "case_name": results["metadatas"][0][i]["case_name"],
                "cnr": results["metadatas"][0][i].get("cnr", ""),
                "disposal_nature": results["metadatas"][0][i].get("disposal_nature", "Unknown"),
                "chunk_number": results["metadatas"][0][i]["chunk_number"],
            })
    return chunks, elapsed


def call_ollama(prompt, max_tokens=300):
    """Send a prompt to Ollama and return (response_text, elapsed_seconds)."""
    client = Client(host=OLLAMA_HOST)
    t0 = time.perf_counter()
    resp = client.chat(
        model=OLLAMA_MODEL,
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.15, "num_predict": max_tokens},
    )
    elapsed = time.perf_counter() - t0
    return resp["message"]["content"], elapsed


def eval_retrieval(ground_truth, embed_model, collection, k=5):
    """
    Compute retrieval metrics over all ground truth queries.

    Metrics:
        Hit Rate@K  - at least one relevant chunk in top-K results
        Precision@K - fraction of top-K chunks that are relevant
        MRR         - mean reciprocal rank of first relevant chunk
    """
    print("\n" + "=" * 65)
    print("RETRIEVAL METRICS")
    print("=" * 65)
    print(f"{'ID':<8} {'Category':<16} {'Hit':<6} {'P@K':<8} {'RR':<8} {'ms'}")
    print("-" * 65)

    hits, precisions, rrs, latencies = [], [], [], []

    for gt in ground_truth:
        chunks, elapsed = retrieve_with_timing(gt["query"], k, embed_model, collection)
        elapsed_ms = elapsed * 1000
        keywords = [kw.lower() for kw in gt["expected_keywords"]]

        relevant = [any(kw in c["text"].lower() for kw in keywords) for c in chunks]
        hit = int(any(relevant))
        precision = sum(relevant) / k if chunks else 0.0

        rr = 0.0
        for rank, flag in enumerate(relevant, start=1):
            if flag:
                rr = 1.0 / rank
                break

        hits.append(hit)
        precisions.append(precision)
        rrs.append(rr)
        latencies.append(elapsed_ms)

        print(f"{gt['id']:<8} {gt['category']:<16} {hit:<6} {precision:<8.2f} {rr:<8.2f} {elapsed_ms:.0f}")

    print("-" * 65)
    print(f"{'MEAN':<24} {statistics.mean(hits):<6.2f} {statistics.mean(precisions):<8.2f} "
          f"{statistics.mean(rrs):<8.2f} {statistics.mean(latencies):.0f}")

    return {
        "hit_rate": statistics.mean(hits),
        "precision_at_k": statistics.mean(precisions),
        "mrr": statistics.mean(rrs),
        "avg_latency_ms": statistics.mean(latencies),
    }


def eval_generation(ground_truth, embed_model, collection, k=5):
    """
    Compute generation quality metrics.

    Metrics:
        Keyword Coverage - fraction of expected keywords present in the answer
        Citation Rate    - whether the answer contains [N] style citations
        Faithfulness     - proxy for groundedness (8-gram overlap with context)
        Hallucination    - inverse of faithfulness
    """
    print("\n" + "=" * 65)
    print("GENERATION METRICS")
    print("=" * 65)
    print(f"{'ID':<8} {'Coverage':<12} {'Citation':<10} {'Faithful':<10} {'Time(s)'}")
    print("-" * 65)

    coverages, citations, faithfulness_scores, gen_times = [], [], [], []

    for gt in ground_truth:
        chunks, _ = retrieve_with_timing(gt["query"], k, embed_model, collection)
        if not chunks:
            print(f"{gt['id']:<8} no chunks retrieved")
            continue

        context = "\n\n".join([c["text"] for c in chunks])

        prompt = f"""You are a legal research assistant. Answer the question using only the excerpts below.
Cite each source as [1], [2], etc.

Excerpts:
{context}

Question: {gt['query']}

Answer:"""

        answer, gen_elapsed = call_ollama(prompt, max_tokens=250)

        keywords = [kw.lower() for kw in gt["expected_keywords"]]
        matched = sum(1 for kw in keywords if kw in answer.lower())
        coverage = matched / len(keywords)

        has_citation = int(bool(re.search(r"\[\d+\]", answer)))

        # Faithfulness: check how many 8-grams in the answer overlap with context words
        answer_words = re.findall(r"[a-z]+", answer.lower())
        context_words = set(re.findall(r"[a-z]+", context.lower()))
        if len(answer_words) >= 8:
            ngrams = [tuple(answer_words[i:i+8]) for i in range(len(answer_words) - 7)]
            grounded = sum(1 for ng in ngrams if any(w in context_words for w in ng))
            faithfulness = grounded / len(ngrams)
        else:
            faithfulness = 1.0

        coverages.append(coverage)
        citations.append(has_citation)
        faithfulness_scores.append(faithfulness)
        gen_times.append(gen_elapsed)

        print(f"{gt['id']:<8} {coverage:<12.2f} {has_citation:<10} {faithfulness:<10.2f} {gen_elapsed:.1f}")

    print("-" * 65)
    if coverages:
        print(f"{'MEAN':<8} {statistics.mean(coverages):<12.2f} {statistics.mean(citations):<10.2f} "
              f"{statistics.mean(faithfulness_scores):<10.2f} {statistics.mean(gen_times):.1f}")

    return {
        "avg_keyword_coverage": statistics.mean(coverages) if coverages else 0,
        "citation_rate": statistics.mean(citations) if citations else 0,
        "avg_faithfulness": statistics.mean(faithfulness_scores) if faithfulness_scores else 0,
        "hallucination_rate": 1 - statistics.mean(faithfulness_scores) if faithfulness_scores else 1,
        "avg_gen_time_s": statistics.mean(gen_times) if gen_times else 0,
    }


def eval_latency(embed_model, collection, runs=3):
    """Measure embedding, retrieval, and generation latency over multiple runs."""
    print("\n" + "=" * 65)
    print("LATENCY BENCHMARK")
    print("=" * 65)

    query = "What are the rights of an accused in criminal proceedings?"
    embed_times, retrieval_times, gen_times = [], [], []

    for run in range(1, runs + 1):
        t0 = time.perf_counter()
        q_emb = embed_query(query, embed_model)
        embed_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        results = collection.query(query_embeddings=[q_emb], n_results=5)
        retrieval_times.append(time.perf_counter() - t0)

        context = results["documents"][0][0][:300] if results["documents"][0] else ""
        prompt = f"Answer briefly: {query}\n\nExcerpt: {context}\n\nAnswer:"
        _, gen_elapsed = call_ollama(prompt, max_tokens=80)
        gen_times.append(gen_elapsed)

        e2e = embed_times[-1] + retrieval_times[-1] + gen_times[-1]
        print(f"  Run {run}: embed={embed_times[-1]*1000:.0f}ms  "
              f"retrieval={retrieval_times[-1]*1000:.0f}ms  "
              f"gen={gen_times[-1]:.1f}s  e2e={e2e:.1f}s")

    print(f"\n  Avg embed:     {statistics.mean(embed_times)*1000:.0f} ms")
    print(f"  Avg retrieval: {statistics.mean(retrieval_times)*1000:.0f} ms")
    print(f"  Avg gen:       {statistics.mean(gen_times):.1f} s")
    print(f"  Avg e2e:       {sum([statistics.mean(embed_times), statistics.mean(retrieval_times), statistics.mean(gen_times)]):.1f} s")

    return {
        "mean_embed_ms":     statistics.mean(embed_times) * 1000,
        "mean_retrieval_ms": statistics.mean(retrieval_times) * 1000,
        "mean_gen_s":        statistics.mean(gen_times),
        "mean_e2e_s":        statistics.mean(embed_times) + statistics.mean(retrieval_times) + statistics.mean(gen_times),
    }


def eval_database(collection):
    """Check database stats — chunk count, length distribution, outcome coverage."""
    print("\n" + "=" * 65)
    print("DATABASE STATS")
    print("=" * 65)

    all_data = collection.get(limit=10000)
    total = len(all_data["ids"])
    unique_cases = set(m["case_name"] for m in all_data["metadatas"])
    word_counts = [len(doc.split()) for doc in all_data["documents"]]
    short = sum(1 for wc in word_counts if wc < 120)

    outcomes = {}
    for m in all_data["metadatas"]:
        o = m.get("disposal_nature", "Unknown")
        outcomes[o] = outcomes.get(o, 0) + 1

    print(f"  Total chunks    : {total}")
    print(f"  Unique cases    : {len(unique_cases)}")
    print(f"  Avg chunk words : {statistics.mean(word_counts):.0f}")
    print(f"  Min/Max words   : {min(word_counts)} / {max(word_counts)}")
    print(f"  Short (<120w)   : {short} ({short/total*100:.1f}%)")
    print(f"\n  Outcome distribution:")
    for outcome, count in sorted(outcomes.items(), key=lambda x: x[1], reverse=True):
        print(f"    {outcome:<35} {count} ({count/total*100:.1f}%)")

    return {
        "total_chunks": total,
        "unique_cases": len(unique_cases),
        "avg_chunk_words": statistics.mean(word_counts),
        "short_chunk_rate": short / total * 100,
        "outcome_distribution": outcomes,
    }


def main():
    print("\n" + "=" * 65)
    print(f"  LegalShield — Evaluation")
    print(f"  Model: {OLLAMA_MODEL}  |  Embeddings: {EMBED_MODEL}")
    print("=" * 65)

    print("\nLoading embedding model...")
    embed_model = SentenceTransformer(EMBED_MODEL)

    print("Connecting to ChromaDB...")
    collection = get_collection()
    print(f"Connected — {collection.count()} chunks in collection")

    db      = eval_database(collection)
    ret     = eval_retrieval(GROUND_TRUTH, embed_model, collection, k=5)
    gen     = eval_generation(GROUND_TRUTH, embed_model, collection, k=5)
    latency = eval_latency(embed_model, collection, runs=3)

    report = {
        "model": OLLAMA_MODEL,
        "embed_model": EMBED_MODEL,
        "database": db,
        "retrieval": ret,
        "generation": gen,
        "latency": latency,
    }
    report["database"]["outcome_distribution"] = dict(db["outcome_distribution"])

    with open("evaluation_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n" + "=" * 65)
    print("RESULTS SUMMARY")
    print("=" * 65)
    print(f"  Hit Rate@5       : {ret['hit_rate']:.3f}")
    print(f"  Precision@5      : {ret['precision_at_k']:.3f}")
    print(f"  MRR              : {ret['mrr']:.3f}")
    print(f"  Retrieval latency: {ret['avg_latency_ms']:.0f} ms")
    print(f"  Faithfulness     : {gen['avg_faithfulness']:.3f}")
    print(f"  Hallucination    : {gen['hallucination_rate']:.3f}")
    print(f"  Keyword coverage : {gen['avg_keyword_coverage']:.3f}")
    print(f"  Avg gen time     : {gen['avg_gen_time_s']:.1f} s")
    print(f"\n  Saved to evaluation_report.json")


if __name__ == "__main__":
    main()
