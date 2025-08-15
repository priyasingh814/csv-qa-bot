from __future__ import annotations
import os
import json
import pandas as pd
from typing import List, Tuple, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def df_to_documents(df: pd.DataFrame) -> Tuple[list[str], list[dict]]:
    """Combine all columns per row into a single text doc; keep row dict as metadata."""
    docs, metas = [], []
    for _, row in df.iterrows():
        # Convert to {col: val} strings and join
        pairs = []
        for col, val in row.items():
            if pd.isna(val):
                continue
            pairs.append(f"{col}: {val}")
        text = " | ".join(pairs)
        docs.append(text)
        metas.append(row.to_dict())
    return docs, metas

class Retriever:
    def __init__(self, docs: List[str]):
        self.vectorizer = TfidfVectorizer(stop_words="english")
        self.doc_matrix = self.vectorizer.fit_transform(docs)
        self.docs = docs

    def top_k(self, query: str, k: int = 5) -> List[int]:
        qv = self.vectorizer.transform([query])
        sims = cosine_similarity(qv, self.doc_matrix).flatten()
        idxs = sims.argsort()[::-1][:k]
        return idxs.tolist()

def build_prompt(query: str, contexts: List[dict]) -> str:
    context_json = json.dumps(contexts, ensure_ascii=False, indent=2)
    prompt = f"""
You are a helpful data assistant. Answer the user's question using ONLY the following CSV rows as context.
If the answer is not in the context, say: "I don't know based on the dataset." Be concise and include numbers where relevant.

Question: {query}

Context (CSV rows):
{context_json}
"""
    return prompt.strip()
