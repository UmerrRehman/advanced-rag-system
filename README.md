# Basic PDF RAG

This prototype indexes `data/ai_learning.pdf`, retrieves relevant passages, and uses a local Ollama model to answer questions from the PDF. The current evaluation measures retrieval quality; it does not score generated answers.

## How it works

1. `pdf_loader.py` extracts text from the PDF with PyMuPDF and keeps each page number.
2. `chunking.py` splits each page into 1,200-character chunks with a 200-character overlap.
3. `embeddings.py` creates dense vectors with Ollama's `nomic-embed-text` model and sparse vectors with FastEmbed's `Qdrant/bm25` model.
4. `vectordb.py` stores both vector types in the Qdrant collection `ai_learning_hybrid_v2`, along with each chunk's page number and text. Search combines dense and sparse results with Reciprocal Rank Fusion (RRF) and returns the top 5 chunks.
5. `main.py` sends the retrieved chunks as context to the Ollama answer model, `hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M`. Its prompt instructs the model to answer from the PDF context only.

If the collection already contains chunks, `main.py` reuses them. If you change the PDF or chunking settings, use a new collection name or remove the old collection from Qdrant; otherwise, the existing chunks will be reused.

## Requirements

- Python 3.10+
- A local Qdrant service at `http://localhost:6333`
- Ollama installed and running
- The `nomic-embed-text` embedding model and the answer model available in Ollama

Pull the Ollama models before running the app:

```bash
ollama pull nomic-embed-text
ollama pull hf.co/bartowski/Qwen2.5-3B-Instruct-GGUF:Q4_K_M
```

## Install and run the chat app

Run these commands from the `basic-rag` directory:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
```

On the first run, the app processes the PDF and creates the collection. Then enter questions at the prompt. Type `exit` to close the program.

## Run the retrieval evaluation

`evaluate.py` contains 15 fixed questions and their expected PDF page numbers. For each question, it checks the top 5 retrieved chunks. `Hit@5` is the fraction of questions where the expected page appears in the top 5. `MRR` rewards higher ranks for the expected page (rank 1 = 1.0, rank 2 = 0.5, and so on). These are retrieval metrics, not answer-correctness metrics.

Start Qdrant and Ollama, and make sure the `ai_learning_hybrid_v2` collection exists. If it has not been indexed yet, run `python main.py` once to create it. Then run:

```bash
python evaluate.py
```

The output reports `Hit@5` and `MRR`, each between 0 and 1. A `MISS` line identifies a question whose expected page was not found in the top 5.

## Project files

- `main.py` — indexing orchestration and interactive PDF question answering
- `evaluate.py` — retrieval evaluation using the fixed golden questions
- `pdf_loader.py` — PDF text extraction
- `chunking.py` — page-based overlapping chunks
- `embeddings.py` — dense Ollama and sparse FastEmbed embeddings
- `vectordb.py` — Qdrant collection management, storage, and hybrid search
- `bm25.py` — a small sparse BM25 embedding example
- `data/ai_learning.pdf` — the active source PDF

Update the Qdrant URL, active collection, PDF path, answer model, or evaluation questions in `vectordb.py`, `main.py`, and `evaluate.py` as needed.
