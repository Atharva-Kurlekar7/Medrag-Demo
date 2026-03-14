from __future__ import annotations

from dataclasses import dataclass

from medrag_demo.kg import DiagnosticKnowledgeGraph
from medrag_demo.llm import build_answerer
from medrag_demo.retriever import RetrievedDocument, TfidfRetriever


@dataclass
class QaPrediction:
    question_id: str
    mode: str
    predicted: str
    gold: str
    correct: bool
    explanation: str
    retrieved_docs: list[RetrievedDocument]


class MiniMedRAG:
    def __init__(self, documents: list[dict], kg_payload: dict | None = None, provider: str = "heuristic"):
        self.retriever = TfidfRetriever(documents)
        self.kg = DiagnosticKnowledgeGraph(kg_payload) if kg_payload else None
        self.answerer = build_answerer(provider)

    def answer_question(self, item: dict, mode: str = "rag", top_k: int = 3) -> QaPrediction:
        retrieved_docs: list[RetrievedDocument] = []
        contexts: list[str] = []
        if mode == "rag":
            retrieved_docs = self.retriever.search(item["question"], top_k=top_k)
            contexts = [doc.text for doc in retrieved_docs]

        result = self.answerer.answer_mcq(
            question=item["question"],
            options=item["options"],
            contexts=contexts,
        )

        return QaPrediction(
            question_id=item["id"],
            mode=mode,
            predicted=result.answer,
            gold=item["answer"],
            correct=result.answer == item["answer"],
            explanation=result.explanation,
            retrieved_docs=retrieved_docs,
        )

    def ask(self, question: str, top_k: int = 3) -> tuple[str, list[RetrievedDocument]]:
        retrieved_docs = self.retriever.search(question, top_k=top_k)
        answer = self.answerer.answer_freeform(question, [doc.text for doc in retrieved_docs])
        return answer, retrieved_docs

    def differential_diagnosis(self, patient_text: str, top_k: int = 3) -> dict:
        if not self.kg:
            raise ValueError("Knowledge graph payload is required for differential diagnosis.")

        # Stage 1: score diseases from the four-tier KG.
        candidates = self.kg.match(patient_text)
        disease_filter = {candidate.disease_id for candidate in candidates[:2]}
        # Stage 2: retrieve supporting EHR-like evidence for the best KG matches.
        retrieved_docs = self.retriever.search(patient_text, top_k=top_k, disease_filter=disease_filter)
        follow_up_questions = self.kg.build_follow_up_questions(candidates)

        discriminatory_symptoms: list[str] = []
        for candidate in candidates[:2]:
            for text in candidate.discriminators:
                if text not in discriminatory_symptoms:
                    discriminatory_symptoms.append(text)

        assessment = self.answerer.answer_differential(
            patient_text=patient_text,
            candidates=candidates[:2],
            contexts=[doc.text for doc in retrieved_docs],
            discriminatory_symptoms=discriminatory_symptoms,
            follow_up_questions=follow_up_questions,
        )
        # The refinement block drives the side-by-side model comparison UI.
        refinement = self.answerer.refine_differential(
            patient_text=patient_text,
            candidates=candidates[:2],
            contexts=[doc.text for doc in retrieved_docs],
            discriminatory_symptoms=discriminatory_symptoms,
            follow_up_questions=follow_up_questions,
        )

        return {
            "candidates": candidates[:3],
            "retrieved_docs": retrieved_docs,
            "discriminatory_symptoms": discriminatory_symptoms,
            "follow_up_questions": follow_up_questions,
            "assessment": assessment,
            "refinement": refinement,
        }
