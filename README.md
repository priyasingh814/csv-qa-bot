# CSV Q&A Bot (Lightweight RAG) — Python + OpenAI API

Ask questions about any CSV (sales, survey, etc.). The script finds the most relevant rows using TF‑IDF + cosine similarity and (optionally) asks an LLM to answer using that context.

> Works even **without** an API key (it will show relevant rows). With an API key, it generates a concise answer.

## ✨ Features
- Load any CSV and query it in natural language
- Lightweight retrieval (TF‑IDF + cosine similarity)
- Optional LLM answer via OpenAI-compatible API (e.g., OpenAI)
- Clean CLI + source rows preview for transparency

## 🛠️ Setup
1) **Create a virtual environment (recommended)**
```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate
```

2) **Install requirements**
```bash
pip install -r requirements.txt
```

3) **(Optional) Set API key for LLM**
- Copy `.env.example` to `.env` and set:
```
OPENAI_API_KEY=your_key_here
OPENAI_MODEL=gpt-4o-mini   # or gpt-3.5-turbo or any available
# OPENAI_BASE_URL=          # leave empty for OpenAI; set if using a compatible endpoint
```
- Alternatively, export env vars directly:
```bash
# Windows (Powershell)
$env:OPENAI_API_KEY="your_key"
# macOS/Linux
export OPENAI_API_KEY="your_key"
```

## ▶️ Run
Try with the included sample file first:
```bash
python app.py --csv data/sample_sales.csv --k 5
```
Example queries:
```
What was the total revenue in the East region?
Show top selling product overall.
How many units of "Gizmo" sold in March?
```

Use your own CSV:
```bash
python app.py --csv path/to/your.csv --k 5
```

## 📦 Project Structure
```
csv-qa-bot/
  app.py
  rag.py
  requirements.txt
  .env.example
  data/sample_sales.csv
  README.md
```

## 🧠 How it works (Quick)
- Loads CSV → concatenates each row’s text into a document
- Computes TF‑IDF vectors → finds top‑k rows closest to the query (cosine similarity)
- If API key is present → builds a prompt with those rows as **context** and calls LLM
- If no API key → prints the relevant rows so you can answer manually

## 📝 Notes for Recruiters
- This is a **lightweight RAG** demo designed to be simple and transparent
- The code is clean, commented, and productionized enough to extend (Streamlit UI, caching, etc.)

## ✅ Ready for GitHub
1) Initialize and push:
```bash
git init
git add .
git commit -m "Add CSV Q&A Bot (lightweight RAG)"
git branch -M main
git remote add origin https://github.com/your-username/csv-qa-bot.git
git push -u origin main
```
2) Add screenshots (optional) under `screenshots/` and update this README with examples.
