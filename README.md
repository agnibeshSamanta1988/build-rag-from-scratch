<div align="center">

# 🤖 End-to-End RAG Pipeline

### Complete Beginner-to-Production Tutorial

**Retrieval-Augmented Generation — From Raw Documents to Grounded Answers**

<br/>

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://python.org)
[![LangChain](https://img.shields.io/badge/LangChain-0.2%2B-1C3C3C?style=flat-square&logo=chainlink&logoColor=white)](https://langchain.com)
[![HuggingFace](https://img.shields.io/badge/HuggingFace-Free%20API-FF9D00?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co)
[![FAISS](https://img.shields.io/badge/FAISS-Vector%20DB-0467DF?style=flat-square&logo=meta&logoColor=white)](https://github.com/facebookresearch/faiss)
[![Colab](https://img.shields.io/badge/Runs%20on-Colab-F9AB00?style=flat-square&logo=googlecolab&logoColor=white)](https://colab.research.google.com)
[![License](https://img.shields.io/badge/License-MIT-22C55E?style=flat-square)](LICENSE)

<br/>

> *"RAG solves the most fundamental problem in production AI: giving LLMs access to your private, up-to-date knowledge — without retraining."*

<br/>

| | |
|---|---|
| **Level** | Beginner → Advanced |
| **Sections** | 18 sections · 64 cells · 100+ code examples |
| **Stack** | LangChain · FAISS · Sentence-Transformers · FlashRank · HuggingFace |
| **Project** | AI Company Knowledge Assistant (HR Policies, Handbooks, FAQs) |
| **LLM** | HuggingFace Inference API — **free, no GPU needed** |

</div>

---

## Why This Project

Most RAG tutorials show you one retriever and one model.
This notebook shows you the **complete engineering stack** — every component, every trade-off, and every decision a production system requires.

It is built as a **demonstration of Generative AI engineering depth**: the ability to design, implement, evaluate, and explain a full RAG system — not just call an API.

---

## Pipeline Architecture

```
╔══════════════════════════════════════════════════════════════════════╗
║                      INDEXING PHASE                                  ║
║                                                                      ║
║  Raw Docs          Chunking           Embeddings        Vector DB    ║
║  ─────────   →   ──────────────  →  ────────────── →  ──────────    ║
║  TXT  PDF          Fixed-Size         all-MiniLM         FAISS       ║
║  CSV  DOCX         Recursive          BGE-Small          Chroma      ║
║  HTML              Sliding Win        E5-Base            Qdrant      ║
║  Images (OCR)      Parent-Child                          Pinecone    ║
╚══════════════════════════════════════════════════════════════════════╝

╔══════════════════════════════════════════════════════════════════════╗
║                       QUERY PHASE                                    ║
║                                                                      ║
║  User Question                                                       ║
║       │                                                              ║
║       ▼                                                              ║
║  Query Processing   →   Dense Retrieval (FAISS)  ──┐                ║
║  · Query rewrite                                   │                ║
║  · Multi-query      →   Sparse Retrieval (BM25)  ──┼→  RRF Fusion   ║
║  · Expansion                                       │      │         ║
║                                                    └──────┘         ║
║                                                        │            ║
║                                                        ▼            ║
║                                               Cross-Encoder         ║
║                                                Reranking            ║
║                                                    │                ║
║                                                    ▼                ║
║                                           Context Selection         ║
║                                           + Compression             ║
║                                                    │                ║
║                                                    ▼                ║
║                                         HuggingFace Inference API   ║
║                                         Zephyr · Mistral · Phi-3    ║
║                                                    │                ║
║                                                    ▼                ║
║                                     Answer + Sources + Confidence   ║
╚══════════════════════════════════════════════════════════════════════╝
```

---

## What's Inside — 18 Sections

| # | Section | What You Build / Learn |
|---|---------|------------------------|
| 0 | **Environment Setup** | GPU auto-detect (CUDA/MPS/CPU), HF token, package install |
| 1 | **Visual Architecture** | Matplotlib pipeline diagrams — indexing phase vs. query phase |
| 2 | **RAG Concepts** | When RAG beats fine-tuning, failure modes, design decisions |
| 3 | **Document Loaders** | TXT, PDF, CSV, DOCX, HTML (BeautifulSoup), OCR images (pytesseract) |
| 4 | **Chunking Strategies** | Fixed, Recursive, Sliding Window, Parent-Child — with comparison table |
| 5 | **Embeddings** | all-MiniLM, BGE, E5 — MTEB scores, size, cost, t-SNE visualization |
| 6 | **Vector Databases** | FAISS (Flat/IVF/HNSW/PQ) + ChromaDB — save/load/query |
| 7 | **Query Processing** | Query rewriting with LangChain, multi-query expansion |
| 8 | **Retrieval** | Dense (FAISS) + Sparse (BM25) + Hybrid RRF from scratch |
| 9 | **Reranking** | FlashRank + Cross-Encoder (ms-marco) — score comparison visual |
| 10 | **Context Selection** | Token budgeting, sentence-level compression |
| 11 | **Response Generation** | Prompt engineering, citation format, hallucination prevention |
| 12 | **Full Project** | AI Company Knowledge Assistant — complete end-to-end build |
| 13 | **Project Structure** | Production folder layout, config, logging best practices |
| 14 | **Complete Implementation** | Full runnable `rag_answer()` pipeline — all 7 stages |
| 15 | **Evaluation** | Recall@K, MRR, latency profiling, reranker impact analysis |
| 16 | **Advanced RAG** | Multi-Query, HyDE, Parent-Child, Agentic RAG, Graph RAG |
| 17 | **Learning Section** | 8 exercises + 20 interview Q&A with full answers |

---

## Generative AI Skills Demonstrated

### 🔍 Retrieval Engineering
- Built **Dense Retrieval** (FAISS cosine similarity) from scratch
- Built **BM25 Sparse Retrieval** (`rank-bm25`) for exact keyword matching
- Implemented **Reciprocal Rank Fusion** — `RRF(d) = Σ 1/(k + rank_i)` — combining both lists without parameter tuning
- Measured why hybrid beats single-modality retrieval

### 🎯 Neural Reranking
- Applied **Cross-Encoder** (`ms-marco-MiniLM-L-6-v2`) for deep query-passage scoring
- Applied **FlashRank** for fast production reranking
- Built side-by-side comparison of retrieval score vs. reranker score
- Understood the bi-encoder vs. cross-encoder architecture trade-off

### 🧩 Chunking & Indexing
- Compared **5 chunking strategies** with a benchmarking table (complexity, quality, speed, use case)
- Production rule surfaced: *"Start with Recursive, chunk_size=500, overlap=50"*
- Built **Parent-Child** chunking — index small chunks, return large parent for context

### 🔢 Embeddings
- Compared **7 embedding models** (all-MiniLM, BGE-small/large, E5-small/large, OpenAI) on MTEB score, size, latency, and cost
- Built t-SNE / PCA visualization of embedding space
- Auto-detected GPU (CUDA → MPS → CPU) for local inference

### 💬 Prompt Engineering & Generation
- Engineered a **hallucination-prevention prompt** with structured output (Answer / Sources / Confidence)
- Compared RAG answer vs. non-RAG hallucination side-by-side
- Integrated **HuggingFace Inference API** (`chat_completion`) — free, no local GPU
- Supported model switching: Zephyr-7B, Mistral-7B, Phi-3-mini

### 📊 Evaluation
- Implemented **Recall@K** and **MRR** from scratch
- Profiled latency at each pipeline stage
- Measured reranker impact on retrieval quality

### 🚀 Advanced Patterns
- **Multi-Query RAG**: generate N query variants, retrieve for each, deduplicate with RRF
- **HyDE** (Hypothetical Document Embeddings): embed a generated answer as the query vector
- **Agentic RAG**: LLM as a decision-maker for when and what to retrieve
- **Graph RAG**: entity + relationship extraction for connected knowledge queries

---

## Tech Stack

| Component | Library | Notes |
|-----------|---------|-------|
| Orchestration | LangChain 0.2+ | Document loaders, splitters, vectorstores |
| Vector DB | FAISS + ChromaDB | Local, no server needed |
| Embeddings | sentence-transformers | Runs locally — CPU is fine |
| Sparse Search | rank-bm25 | Pure Python, zero dependencies |
| Reranking | FlashRank + Cross-Encoder | Two backends, switchable |
| LLM | HuggingFace Inference API | Free, cloud-hosted, no local GPU |
| Models | Zephyr-7B / Mistral-7B / Phi-3 | All free on HF free tier |
| OCR | pytesseract + Pillow | Text from images/screenshots |
| Visualization | matplotlib | Architecture diagrams, t-SNE, score charts |

---

## Quick Start

### Run in Google Colab (Zero Setup)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YOUR_USERNAME/YOUR_REPO/blob/main/end_to_end_rag_pipeline.ipynb)

1. Click **Open in Colab**
2. Get a free token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
3. Paste it when prompted in **Cell 8**
4. **Runtime → Run All**

> All embedding and retrieval steps run locally on Colab's free CPU.
> LLM generation uses the HF Inference API — no Colab GPU needed.

### Run Locally

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install -r requirements.txt
jupyter notebook end_to_end_rag_pipeline.ipynb
```

---

## RAG Quick Reference Card

```
╔══════════════════════════════════════════════════════════════════╗
║                  RAG QUICK REFERENCE                             ║
╠══════════════════════════════════════════════════════════════════╣
║  CHUNKING        chunk_size=500, overlap=50, strategy=recursive  ║
║  EMBEDDING       all-MiniLM-L6-v2 (free) or bge-small-en-v1.5   ║
║  VECTOR DB       FAISS (local) → Qdrant (production)            ║
║  INDEX TYPE      Flat (<100k docs) → HNSW (production)          ║
║  RETRIEVAL       Hybrid = Dense + BM25 + RRF  (always)          ║
║  RERANKING       ms-marco-MiniLM-L-6-v2 cross-encoder           ║
║  K VALUES        k_retrieve=15, k_rerank=5                      ║
║  PROMPT          "Answer ONLY from context. Cite sources."      ║
║  EVALUATION      Hit@5 > 0.80, MRR > 0.70  (target)            ║
║  MONITORING      Log query + retrieved chunks + answer           ║
╠══════════════════════════════════════════════════════════════════╣
║  START:    RecursiveChunk → FAISS + BM25 → Cross-Encoder        ║
║  MEASURE:  Hit@5 before and after every change                  ║
║  RULE:     Never guess — always evaluate                        ║
╚══════════════════════════════════════════════════════════════════╝
```

---

## Key Design Decisions Explained

**Why Hybrid Search over pure dense retrieval?**
Dense (FAISS) captures semantic meaning but misses exact terms — product codes, policy numbers, names. BM25 handles exact matches but ignores paraphrasing. RRF fusion combines both: a document that ranks well in *either* list gets a strong fused score. Result: covers cases each modality misses entirely.

**Why rerank after retrieval instead of retrieving fewer results?**
Bi-encoders encode query and passage *independently* — fast but shallow. Cross-encoders read them *together* through full attention, giving much richer relevance signals. They're ~100x slower, so the pattern is: retrieve 15 cheaply, rerank to 5 with cross-encoder, send 5 to the LLM.

**Why `chunk_size=500, overlap=50` as a starting point?**
Too small → each chunk loses surrounding context, retrieval finds fragments. Too large → chunks cover multiple topics, retrieved chunk is noisy. 500 chars ≈ 2–3 sentences ≈ one coherent fact. Overlap prevents answers that span a chunk boundary from being missed.

**Why not just use GPT-4 for everything?**
RAG separates *retrieval* (finding what's relevant) from *generation* (forming an answer). A small embedding model + FAISS retrieval is faster and cheaper than asking a large model to search its parametric memory. The LLM only sees the top-5 retrieved chunks — focused, fast, auditable.

---

## Requirements

```
langchain>=0.2.0
langchain-community
langchain-core
langchain-huggingface
langchain-text-splitters
faiss-cpu
chromadb
sentence-transformers
rank-bm25
flashrank
huggingface_hub
pypdf
python-docx
beautifulsoup4
pytesseract
Pillow
numpy
pandas
matplotlib
scikit-learn
datasets
tqdm
```

---

## Interview Questions Covered (Section 17)

A sample of the 20 Q&A included in the notebook:

- What is RAG and when do you use it over fine-tuning?
- How does Reciprocal Rank Fusion work and why is it parameter-free?
- What is the difference between a bi-encoder and a cross-encoder?
- How do you prevent hallucination in a production RAG system?
- What chunk size should you start with and how do you tune it?
- How do you evaluate a RAG system without human labelers?
- What is HyDE and when does it outperform standard retrieval?
- How does Parent-Child chunking differ from standard chunking?
- What FAISS index type should you use for 10M vectors in production?
- How do you handle multi-document retrieval with conflicting information?

---

<div align="center">

### Built to demonstrate production Generative AI engineering

Every component in this notebook reflects a real engineering decision made in enterprise RAG systems — not a tutorial shortcut.

<br/>

**⭐ Star this repo if it helped you**

[![LinkedIn](https://img.shields.io/badge/Connect-LinkedIn-0A66C2?style=for-the-badge&logo=linkedin&logoColor=white)](https://linkedin.com/in/YOUR_PROFILE)
[![GitHub](https://img.shields.io/badge/Follow-GitHub-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/YOUR_USERNAME)

</div>
