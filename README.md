# Basic PDF RAG

This project is a PDF-based RAG system. It searches information from a PDF and uses a local AI model to answer user questions.

## How It Works

1. **PDF Loader:** Extracts text and page numbers from the PDF.
2. **Chunking:** Splits text into 1,200-character chunks with 200-character overlap.
3. **Embeddings:** Creates dense and sparse embeddings for searching.
4. **Qdrant:** Stores PDF chunks and performs hybrid search.
5. **Query Rewriting:** Creates alternative versions of the user's question.
6. **Multi-Query Retrieval:** Searches using multiple queries and combines results with RRF.
7. **Reranking:** Uses a CrossEncoder to select the best 5 chunks.
8. **Main:** Sends relevant chunks to Ollama and generates an answer with source citations.

## Technologies Used

- Python
- Ollama — Local AI model
- Qwen2.5-3B — Answer generation
- nomic-embed-text — Dense embeddings
- FastEmbed BM25 — Sparse search
- CrossEncoder — Reranking
- Qdrant — Vector database
- PyMuPDF — PDF text extraction
- Docker — Runs Qdrant

## Project Files

- `main.py` — Main RAG application
- `pdf_loader.py` — Reads PDF
- `chunking.py` — Splits text
- `embeddings.py` — Creates embeddings
- `vectordb.py` — Stores and searches data
- `query_rewriter.py` — Rewrites questions
- `retrieval.py` — Multi-query search and RRF
- `reranker.py` — Reranks results
- `evaluate.py` — Tests retrieval performance
- `bm25.py` — BM25 example

## Evaluation

The project compares three retrieval methods using 15 questions.

| Method | Hit@5 | MRR |
|---|---:|---:|
| Single-query | 1.00 | 0.86 |
| Multi-query | 1.00 | 0.90 |
| Multi-query + Reranking | 1.00 | 0.97 |

**Hit@5:** Checks whether the expected PDF page appears in the top 5 results.

**MRR:** Measures how high the relevant page appears in the results.

Reranking gave the best results in this evaluation.

## Project Summary

Built a PDF-based RAG system using Python, Ollama, and Qdrant. Started with basic RAG and improved it with hybrid search, query rewriting, multi-query retrieval, RRF, reranking, and source citations. Added Hit@5 and MRR to evaluate retrieval performance. The system retrieves relevant PDF content and uses it to generate answers with a local AI model.

