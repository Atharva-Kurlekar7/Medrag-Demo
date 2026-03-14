from __future__ import annotations

import argparse
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medrag_demo.dataset import load_json
from medrag_demo.dataset import load_env
from medrag_demo.pipeline import MiniMedRAG


def run(provider: str) -> None:
    load_env(ROOT / ".env")
    documents = load_json(ROOT / "data" / "corpus.json")
    questions = load_json(ROOT / "data" / "questions.json")
    # The benchmark reuses the same QA pipeline in no-retrieval and retrieval modes.
    pipeline = MiniMedRAG(documents, provider=provider)

    results_by_mode: dict[str, list[bool]] = {"cot": [], "rag": []}

    for mode in ("cot", "rag"):
        print(f"\n=== {mode.upper()} ({provider}) ===")
        for item in questions:
            prediction = pipeline.answer_question(item, mode=mode, top_k=3)
            results_by_mode[mode].append(prediction.correct)

            print(f"\n[{item['id']}] {item['question']}")
            for letter, option in item["options"].items():
                print(f"  {letter}. {option}")
            print(f"Predicted: {prediction.predicted}")
            print(f"Gold:      {prediction.gold}")
            print(f"Correct:   {prediction.correct}")
            print(f"Why:       {prediction.explanation}")

            if prediction.retrieved_docs:
                print("Retrieved:")
                for doc in prediction.retrieved_docs:
                    print(f"  - {doc.doc_id} | score={doc.score:.3f} | {doc.title}")

        # Accuracy is computed separately for the no-retrieval and retrieval runs.
        accuracy = statistics.mean(results_by_mode[mode]) if results_by_mode[mode] else 0.0
        print(f"\nAccuracy for {mode}: {accuracy:.2%}")

    cot_accuracy = statistics.mean(results_by_mode["cot"])
    rag_accuracy = statistics.mean(results_by_mode["rag"])
    print("\n=== SUMMARY ===")
    print(f"COT accuracy: {cot_accuracy:.2%}")
    print(f"RAG accuracy: {rag_accuracy:.2%}")
    print(f"Lift:         {rag_accuracy - cot_accuracy:+.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the mini MedRAG benchmark.")
    parser.add_argument("--provider", choices=("heuristic", "openai", "gemini"), default="heuristic")
    args = parser.parse_args()
    run(provider=args.provider)


if __name__ == "__main__":
    main()
