# LegalShield - Legal Research RAG System

A production-ready Retrieval-Augmented Generation (RAG) system for legal research using Indian Supreme Court cases. Built with local LLMs (Ollama), ChromaDB vector storage, and an intuitive Streamlit chat interface.

![Python](https://img.shields.io/badge/python-3.8+-blue.svg)
![License](https://img.shields.io/badge/license-CC--BY--4.0-green.svg)
![Status](https://img.shields.io/badge/status-production-brightgreen.svg)

## 📊 Evaluation Results

Measured using `evaluate.py` — a custom evaluation framework. Model: **TinyLlama (1.1B, CPU)**.

| Metric | Score |
|--------|-------|
| Hit Rate@5 | **87.5%** |
| Precision@5 | **82.5%** |
| MRR | **0.875** |
| Hallucination Rate | **0%** |
| Faithfulness | **100%** |
| Retrieval Latency | **~9 ms** |
| End-to-End Latency | **~10.7 s** |

Full results in `evaluation_report.json`.

## ✨ Features

### Core Capabilities
- 📚 **300 Indian Supreme Court cases** (1950-1966) with quality filtering
- 🔍 **Smart retrieval** with diversity filtering (max 2 chunks per case)
- 🤖 **Local LLM** using Ollama (TinyLlama) — no cloud dependencies
- 💾 **ChromaDB vector database** with HNSW-based approximate nearest-neighbour search
- 🎯 **Clean case names** extracted from OCR text in "X v. Y" format
- 💬 **Conversational interface** — handles both legal queries and casual chat
- 📝 **Cited answers** with [1], [2] reference numbering
- 🔬 **Quality controls**: min 120 words per chunk, tail chunk filtering
- 🌐 **Streamlit web UI** with message history and source viewing

### Enhanced Query Capabilities
- **📄 Case Summarization**: Structured summaries (Facts, Issues, Holding, Reasoning, Outcome) for any case by ID or name
- **🔍 Similarity Search**: Find top-5 semantically similar cases using embedding cosine similarity
- **🎯 Metadata Filtering**: Filter results by outcome (Appeal allowed/dismissed, Petition allowed/dismissed)
- **📚 Full Case Retrieval**: Get all chunks from a specific case in order
- **💬 Multi-Mode UI**: Chat, Summarize, Find Similar, Advanced Search modes
- **📊 Clustering Analysis**: K-Means analysis of embedding space to understand topic distribution

## 🚀 Quick Start

### Prerequisites

1. **Install Ollama**: Download from [ollama.ai](https://ollama.ai)
2. Pull the model:
   ```powershell
   ollama pull tinyllama
   ```
3. **Python 3.8+** installed

### Installation

```powershell
git clone https://github.com/akshaypandey01/LegalShield.git
cd LegalShield

python -m venv venv
.\venv\Scripts\Activate.ps1

pip install -r requirements.txt
```

### Data Setup

```powershell
# Optional: set HuggingFace cache to a drive with space
$env:HF_HOME = "D:\huggingface_cache"

# Load 300 cases from HuggingFace (streams, does not download full 24GB)
python load_data.py

# Chunk, embed, and store in ChromaDB (~10 minutes on CPU)
python ingest.py
```

### Run the App

```powershell
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

## 📊 System Architecture

```
User Query → Streamlit UI
              ↓
         Query Classifier (Legal vs Casual)
              ↓
    ┌─────────┴─────────┐
    ↓                   ↓
Legal Query        Casual Chat
    ↓                   ↓
Embedding          Direct LLM
(all-MiniLM-L6-v2)
    ↓
ChromaDB HNSW Retrieval (Top-6)
    ↓
Diversity Filter (Max 2 chunks/case)
    ↓
Top-3 Chunks Selected
    ↓
Structured Prompt + TinyLlama (Ollama)
    ↓
Answer with [1], [2] Citations
    ↓
Display with Sources
```

## 🎯 Usage Examples

### Chat Mode

```
Q: What are the grounds for granting special leave to appeal?
→ Retrieves relevant cases, generates answer with citations

Q: What are the constitutional rights of arrested persons?
→ Searches cases about arrest and rights

Q: How does the court interpret Article 14?
→ Finds cases discussing constitutional equality
```

### Summarize Case Mode

```
Input: SC_0001
→ Facts, Legal Issues, Holding, Reasoning, Outcome
```

### Find Similar Cases Mode

```
Input: SC_0025
→ Top 5 similar cases with excerpts and outcome labels
```

### Advanced Search Mode

```
Query: "grounds for appeal"
Filter: Appeal allowed
→ Returns only cases where the appeal was allowed
```

## 🔧 Configuration

### `rag.py`

```python
OLLAMA_MODEL = "tinyllama"             # Local LLM via Ollama
OLLAMA_HOST  = "http://localhost:11434"
k            = 3                        # Chunks retrieved per query
temperature  = 0.1                      # Low temp for factual answers
num_predict  = 250                      # Max output tokens
repeat_penalty = 1.15                   # Reduces repetition
```

### `ingest.py`

```python
chunk_size = 300    # Words per chunk
overlap    = 50     # Overlapping words between chunks
min_words  = 120    # Minimum chunk length (quality filter)
```

### `load_data.py`

```python
n              = 300   # Cases to load
text_length   >= 5000  # Minimum case length
ascii_threshold = 0.9  # 90% ASCII — English filter
```

## 📁 Project Structure

```
LegalShield/
├── app.py                  # Streamlit web interface
├── rag.py                  # Retrieval and generation logic
├── load_data.py            # HuggingFace dataset loader
├── ingest.py               # Chunking and embedding pipeline
├── evaluate.py             # Evaluation — Hit Rate, MRR, Faithfulness, Latency
├── cluster_analysis.py     # K-Means clustering on embedding space
├── evaluation_report.json  # Evaluation benchmark results
├── clustering_report.json  # Clustering analysis results
├── requirements.txt        # Dependencies
├── README.md
├── .gitignore
│
├── data/                   # 300 case text files (not in git)
├── chroma_db/              # ChromaDB vector store (not in git)
└── venv/                   # Virtual environment (not in git)
```

## 🧪 Testing

```powershell
# Test case name extraction
python test_case_names.py

# Test RAG retrieval and generation
python test_query.py

# Test conversational responses (48 iterations)
python test_conversational.py

# Test enhanced features — summarization, similarity, filtering
python test_enhanced_rag.py

# Run full evaluation suite
python evaluate.py

# Run clustering analysis on embedding space
python cluster_analysis.py
```

## 📈 Quality Improvements (v2.0)

1. **Clean Case Names** — extracts "X v. Y" from OCR-noisy text using regex
2. **Chunk Quality** — min 120 words, removes tail chunks (boilerplate closing text)
3. **Year Diversity** — shuffle buffer ensures cases spread across 1950–1966, not just 1950s
4. **Prompt Tuning** — shorter, direct prompts for smaller models; stop sequences prevent leakage
5. **Diversity Filter** — max 2 chunks per case in retrieval results
6. **Query Classifier Fix** — expanded Indian legal keyword list; word-count threshold lowered to 8
7. **Inference Optimisation** — chunk truncation to 120 words, token capping, repeat penalty

## 🛠️ Technical Stack

| Component | Technology |
|-----------|-----------|
| LLM | TinyLlama 1.1B via Ollama (local, CPU) |
| Embeddings | sentence-transformers/all-MiniLM-L6-v2 (384-dim) |
| Vector DB | ChromaDB with HNSW graph |
| Dataset | overthelex/indian-court-decisions (HuggingFace) |
| UI | Streamlit |
| ML Analysis | scikit-learn (K-Means, Silhouette, Davies-Bouldin) |
| Language | Python 3.12 |

## 📊 Database Stats

- **Cases**: 300 Indian Supreme Court judgments (1950–1966)
- **Chunks**: 4,000 text chunks (avg 297 words each)
- **Embeddings**: 384-dimensional vectors
- **Unique Cases in DB**: 177
- **Short chunk rate**: 0% (all chunks above 120-word minimum)

## 🔒 Privacy

- 100% local — no cloud APIs, no data leaves your machine
- Works fully offline after setup
- Ollama runs the LLM locally

## 🐛 Troubleshooting

### ChromaDB locked
```powershell
Stop-Process -Name python -Force
Remove-Item -Path "chroma_db" -Recurse -Force
python ingest.py
```

### Ollama not responding
```powershell
ollama list
ollama serve
```

### Slow responses
- Close browser tabs and other apps to free RAM (TinyLlama needs ~700MB free)
- Reduce chunk count: set `k=2` in `rag.py`
- Keep questions short and specific

### Empty results
```powershell
Test-Path chroma_db   # should return True
ollama list           # should show tinyllama
```

## 📄 License

- **Code**: MIT License
- **Dataset**: CC-BY-4.0 (overthelex/indian-court-decisions)
- **Models**: Respective model licenses (TinyLlama, all-MiniLM-L6-v2)

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Submit a pull request

## 🙏 Acknowledgments

- HuggingFace for dataset hosting and the `datasets` library
- Ollama for local LLM inference
- ChromaDB for vector storage
- Streamlit for the UI framework

---

**Note**: This system is for research and educational purposes. Always verify legal information with qualified legal professionals.
