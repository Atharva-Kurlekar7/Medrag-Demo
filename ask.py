from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medrag_demo.dataset import load_env, load_json
from medrag_demo.pipeline import MiniMedRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask a free-form question against the mini MedRAG corpus.")
    parser.add_argument("--question", required=True)
    parser.add_argument("--provider", choices=("heuristic", "openai", "gemini"), default="heuristic")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    load_env(ROOT / ".env")
    documents = load_json(ROOT / "data" / "corpus.json")
    # This path is the simplest live demo: retrieve evidence, then answer one question.
    pipeline = MiniMedRAG(documents, provider=args.provider)

    answer, retrieved_docs = pipeline.ask(args.question, top_k=args.top_k)
    print("\nQUESTION")
    print(args.question)
    print("\nANSWER")
    print(answer)
    print("\nRETRIEVED DOCUMENTS")
    for doc in retrieved_docs:
        print(f"- {doc.doc_id} | score={doc.score:.3f} | {doc.title}")
        print(f"  {doc.text}")


if __name__ == "__main__":
    main()
