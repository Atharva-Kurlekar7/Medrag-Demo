from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medrag_demo.dataset import load_env, load_json
from medrag_demo.pipeline import MiniMedRAG


def run_provider(provider: str, symptoms: str) -> dict:
    documents = load_json(ROOT / "data" / "corpus.json")
    kg = load_json(ROOT / "data" / "diagnostic_kg.json")
    # Each provider sees the same KG and retrieval setup so the comparison is fair.
    pipeline = MiniMedRAG(documents, kg, provider=provider)
    return pipeline.differential_diagnosis(symptoms)


def print_result(provider: str, result: dict) -> None:
    print(f"\n=== {provider.upper()} ===")
    print("Top candidates:")
    for candidate in result["candidates"]:
        print(f"- {candidate.disease_name} | score={candidate.score:.1f}")
    print("Discriminatory symptoms:")
    for line in result["discriminatory_symptoms"]:
        print(f"- {line}")
    print("Follow-up questions:")
    for item in result["follow_up_questions"]:
        print(f"- {item.question}")
    print("Assessment:")
    print(result["assessment"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare GPT and Gemini outputs on the same MedRAG differential case.")
    parser.add_argument("--symptoms", required=True, help="Free-text presentation from the doctor or patient.")
    parser.add_argument("--providers", nargs="+", default=["openai", "gemini"], choices=("openai", "gemini", "heuristic"))
    args = parser.parse_args()

    load_env(ROOT / ".env")
    print("FOUR-STEP MEDRAG FLOW")
    print("1. Extract manifestations from the input presentation.")
    print("2. Match manifestations into the four-tier diagnostic KG.")
    print("3. Retrieve similar EHR notes for the leading candidate diseases.")
    print("4. Ask each model to assess the same KG matches and retrieved EHRs.")

    for provider in args.providers:
        try:
            # Provider failures are isolated so one bad API call does not stop the whole comparison.
            result = run_provider(provider, args.symptoms)
        except Exception as exc:
            print(f"\n=== {provider.upper()} ===")
            print(f"Provider failed: {exc}")
            continue
        print_result(provider, result)


if __name__ == "__main__":
    main()
