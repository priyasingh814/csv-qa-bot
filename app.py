from __future__ import annotations
import os, argparse, sys, json
import pandas as pd
from dotenv import load_dotenv
from rag import Retriever, df_to_documents, build_prompt

def try_llm(prompt: str) -> str | None:
    """Return LLM answer if API key is set; otherwise None."""
    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
    base_url = os.getenv("OPENAI_BASE_URL", None)

    if not api_key:
        return None

    try:
        from openai import OpenAI
        client_kwargs = {}
        if base_url:
            client_kwargs["base_url"] = base_url
        client = OpenAI(**client_kwargs)
        resp = client.chat.completions.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a precise data assistant."},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM error] {e}"

def main():
    parser = argparse.ArgumentParser(description="CSV Q&A Bot (Lightweight RAG)")
    parser.add_argument("--csv", required=True, help="Path to CSV file")
    parser.add_argument("--k", type=int, default=5, help="Top-k rows to retrieve")
    args = parser.parse_args()

    if not os.path.exists(args.csv):
        print(f"CSV not found: {args.csv}")
        sys.exit(1)

    df = pd.read_csv(args.csv)
    docs, metas = df_to_documents(df)
    retriever = Retriever(docs)

    print("✅ Loaded CSV with", len(df), "rows.")
    print("Type your question (or 'exit'):")

    while True:
        try:
            query = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not query or query.lower() in {"exit", "quit", "q"}:
            print("Bye!")
            break

        idxs = retriever.top_k(query, k=args.k)
        contexts = [metas[i] for i in idxs]

        print("\n--- Top Context Rows ---")
        for i, ctx in enumerate(contexts, 1):
            print(f"[{i}] {json.dumps(ctx, ensure_ascii=False)}")

        prompt = build_prompt(query, contexts)
        ans = try_llm(prompt)
        if ans is None:
            print("\n(ℹ️ No API key found. Showing top rows as context.)")
            print("You can set OPENAI_API_KEY to get a generated answer.")
        else:
            print("\n--- Answer ---")
            print(ans)
        print("\n")

if __name__ == "__main__":
    main()
