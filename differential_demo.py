from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medrag_demo.dataset import load_env, load_json
from medrag_demo.pipeline import MiniMedRAG


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a MedRAG-style differential diagnosis demo.")
    parser.add_argument("--symptoms", required=True, help="Free-text presentation from the doctor or patient.")
    parser.add_argument("--provider", choices=("heuristic", "openai", "gemini"), default="heuristic")
    args = parser.parse_args()

    load_env(ROOT / ".env")
    documents = load_json(ROOT / "data" / "corpus.json")
    kg = load_json(ROOT / "data" / "diagnostic_kg.json")
    # The CLI demo combines KG matching and retrieval in the same way as the UI.
    pipeline = MiniMedRAG(documents, kg, provider=args.provider)

    result = pipeline.differential_diagnosis(args.symptoms)
    print("\nFOUR-STEP MEDRAG FLOW")
    print("1. Extract manifestations from the input presentation.")
    print("2. Match manifestations into the four-tier diagnostic KG.")
    print("3. Retrieve similar EHR notes for the leading candidate diseases.")
    print("4. Combine KG differences and retrieved EHRs to produce diagnosis, discriminatory symptoms, and follow-up questions.")

    print("\nTOP CANDIDATES")
    for candidate in result["candidates"]:
        print(f"- {candidate.disease_name} | score={candidate.score:.1f} | {candidate.l1_category} > {candidate.l2_subcategory}")
        if candidate.matched_features:
            print(f"  matched: {', '.join(candidate.matched_features)}")
        if candidate.discriminators:
            print(f"  discriminators: {', '.join(candidate.discriminators)}")

    print("\nRETRIEVED EHRs")
    for doc in result["retrieved_docs"]:
        print(f"- {doc.doc_id} | score={doc.score:.3f} | {doc.title}")
        print(f"  {doc.text}")

    print("\nDISCRIMINATORY SYMPTOMS")
    for line in result["discriminatory_symptoms"]:
        print(f"- {line}")

    print("\nFOLLOW-UP QUESTIONS FOR THE DOCTOR")
    for item in result["follow_up_questions"]:
        print(f"- {item.question}")
        print(f"  {item.why}")

    print("\nASSESSMENT")
    print(result["assessment"])


if __name__ == "__main__":
    main()
