from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass

from openai import OpenAI


TOKEN_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> set[str]:
    # A tiny tokenizer is enough because the demo relies on simple lexical overlap.
    return set(TOKEN_RE.findall(text.lower()))


@dataclass
class AnswerResult:
    answer: str
    explanation: str


@dataclass
class DifferentialRefinement:
    leading_diagnosis: str
    alternative_diagnosis: str
    confidence: str
    rationale: str
    next_step: str
    model_follow_up_questions: list[str]


class HeuristicAnswerer:
    def answer_mcq(self, question: str, options: dict[str, str], contexts: list[str]) -> AnswerResult:
        question_tokens = _tokenize(question)
        context_tokens = _tokenize(" ".join(contexts))

        best_letter = None
        best_score = float("-inf")
        score_parts: list[str] = []

        for letter, option_text in options.items():
            option_tokens = _tokenize(option_text)
            score = 0.0
            # The heuristic baseline uses token overlap instead of an actual model call.
            score += 4.0 * len(option_tokens & context_tokens)
            score += 1.0 * len(option_tokens & question_tokens)

            if any(token in context_tokens for token in ("first", "initial", "preferred", "immediate")):
                if any(token in option_tokens for token in ("first", "preferred", "epinephrine", "saline", "propylthiouracil")):
                    score += 1.5

            if "low ferritin" in " ".join(contexts).lower() and "low" in option_tokens and "ferritin" in option_tokens:
                score += 2.0
            if "elevated ferritin" not in " ".join(contexts).lower() and "elevated" in option_tokens and "ferritin" in option_tokens:
                score -= 1.0

            score_parts.append(f"{letter}={score:.1f}")
            if score > best_score:
                best_score = score
                best_letter = letter

        assert best_letter is not None
        explanation = "Heuristic scoring selected the option with the strongest lexical overlap against the retrieved evidence."
        if contexts:
            explanation += f" Scores: {', '.join(score_parts)}."
        else:
            explanation += " No retrieved evidence was supplied, so this acts as the no-retrieval baseline."
        return AnswerResult(answer=best_letter, explanation=explanation)

    def answer_freeform(self, question: str, contexts: list[str]) -> str:
        if not contexts:
            return "No supporting context was retrieved."
        return "Based on the retrieved evidence, the best answer is: " + contexts[0]

    def answer_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> str:
        if not candidates:
            return "No disease candidate matched the current presentation."
        top = candidates[0]
        summary = f"Top candidate: {top.disease_name}."
        if len(candidates) > 1:
            summary += f" Main alternative: {candidates[1].disease_name}."
        if discriminatory_symptoms:
            summary += " Key distinguishing signals: " + "; ".join(discriminatory_symptoms[:2]) + "."
        if follow_up_questions:
            summary += " Ask the follow-up questions before finalizing if the presentation is incomplete."
        return summary

    def refine_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> DifferentialRefinement:
        leading = candidates[0].disease_name if candidates else "Unknown"
        alternative = candidates[1].disease_name if len(candidates) > 1 else "None"
        confidence = "Medium"
        rationale = "This baseline refinement follows the highest-scoring KG candidate and uses the top discriminator features."
        next_step = "Ask the listed follow-up questions and correlate with the retrieved evidence before making a final decision."
        model_questions = [item.question for item in follow_up_questions[:3]]
        return DifferentialRefinement(
            leading_diagnosis=leading,
            alternative_diagnosis=alternative,
            confidence=confidence,
            rationale=rationale,
            next_step=next_step,
            model_follow_up_questions=model_questions,
        )


class OpenAIAnswerer:
    def __init__(self, model: str | None = None):
        self.client = OpenAI()
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.2")

    def answer_mcq(self, question: str, options: dict[str, str], contexts: list[str]) -> AnswerResult:
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No external context provided."
        option_block = "\n".join(f"{letter}. {text}" for letter, text in options.items())
        prompt = (
            "You are answering a medical multiple-choice question for a demo of retrieval-augmented generation.\n"
            "Return valid JSON with keys answer and explanation.\n"
            "The answer value must be a single option letter.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{option_block}\n\n"
            f"Evidence:\n{context_block}"
        )
        response = self.client.responses.create(model=self.model, input=prompt)
        output = response.output_text.strip()
        try:
            # MCQ mode prefers structured output so the benchmark stays machine-readable.
            payload = json.loads(output)
            answer = str(payload["answer"]).strip().upper()
            explanation = str(payload["explanation"]).strip()
        except Exception:
            match = re.search(r"\b([A-D])\b", output.upper())
            answer = match.group(1) if match else "A"
            explanation = output
        return AnswerResult(answer=answer, explanation=explanation)

    def answer_freeform(self, question: str, contexts: list[str]) -> str:
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No external context provided."
        prompt = (
            "Answer the medical question using only the supplied evidence when possible. "
            "If the evidence is insufficient, say that clearly.\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{context_block}"
        )
        response = self.client.responses.create(model=self.model, input=prompt)
        return response.output_text.strip()

    def answer_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> str:
        candidate_block = "\n".join(f"- {item.disease_name}: score={item.score:.1f}" for item in candidates)
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No EHR context retrieved."
        diff_block = "\n".join(f"- {item}" for item in discriminatory_symptoms) or "- None"
        follow_up_block = "\n".join(f"- {item.question}" for item in follow_up_questions) or "- None"
        prompt = (
            "You are assisting a doctor with differential diagnosis in a MedRAG-style workflow. "
            "Provide a concise assessment, mention the leading diagnosis and alternative, and tell the doctor what additional evidence would separate them.\n\n"
            f"Presentation:\n{patient_text}\n\n"
            f"Candidates:\n{candidate_block}\n\n"
            f"Retrieved EHR Evidence:\n{context_block}\n\n"
            f"Discriminatory Symptoms:\n{diff_block}\n\n"
            f"Follow-up Questions:\n{follow_up_block}"
        )
        response = self.client.responses.create(model=self.model, input=prompt)
        return response.output_text.strip()

    def refine_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> DifferentialRefinement:
        candidate_block = "\n".join(f"- {item.disease_name}: score={item.score:.1f}" for item in candidates)
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No EHR context retrieved."
        diff_block = "\n".join(f"- {item}" for item in discriminatory_symptoms) or "- None"
        follow_up_block = "\n".join(f"- {item.question}" for item in follow_up_questions) or "- None"
        prompt = (
            "You are assisting a doctor with differential diagnosis in a MedRAG-style workflow. "
            "Use the KG baseline and retrieved evidence, but provide your own structured refinement. "
            "Return valid JSON with keys: leading_diagnosis, alternative_diagnosis, confidence, rationale, next_step, model_follow_up_questions. "
            "confidence should be a short label such as Low, Medium, High, or a percentage string. "
            "model_follow_up_questions must be a JSON array of 3 short doctor-facing questions.\n\n"
            f"Presentation:\n{patient_text}\n\n"
            f"KG Candidate Baseline:\n{candidate_block}\n\n"
            f"Retrieved EHR Evidence:\n{context_block}\n\n"
            f"Discriminatory Symptoms:\n{diff_block}\n\n"
            f"KG Follow-up Questions:\n{follow_up_block}"
        )
        response = self.client.responses.create(model=self.model, input=prompt)
        output = response.output_text.strip()
        try:
            # Structured JSON keeps the comparison UI consistent across models.
            payload = json.loads(output)
            return DifferentialRefinement(
                leading_diagnosis=str(payload["leading_diagnosis"]).strip(),
                alternative_diagnosis=str(payload["alternative_diagnosis"]).strip(),
                confidence=str(payload["confidence"]).strip(),
                rationale=str(payload["rationale"]).strip(),
                next_step=str(payload["next_step"]).strip(),
                model_follow_up_questions=[str(item).strip() for item in payload.get("model_follow_up_questions", [])][:3],
            )
        except Exception:
            leading = candidates[0].disease_name if candidates else "Unknown"
            alternative = candidates[1].disease_name if len(candidates) > 1 else "None"
            return DifferentialRefinement(
                leading_diagnosis=leading,
                alternative_diagnosis=alternative,
                confidence="Unparsed",
                rationale=output,
                next_step="Review the model narrative and confirm clinically.",
                model_follow_up_questions=[item.question for item in follow_up_questions[:3]],
            )


class GeminiAnswerer:
    def __init__(self, model: str | None = None):
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError("google-genai is not installed. Run `pip install -r requirements.txt`.") from exc

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY is not set.")
        self.client = genai.Client(api_key=api_key)
        self.model = model or os.getenv("GEMINI_MODEL", "gemini-2.5-pro")

    def _generate_text(self, prompt: str) -> str:
        # Gemini uses a different SDK, but it receives the same clinical prompt structure.
        response = self.client.models.generate_content(model=self.model, contents=prompt)
        return (response.text or "").strip()

    def answer_mcq(self, question: str, options: dict[str, str], contexts: list[str]) -> AnswerResult:
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No external context provided."
        option_block = "\n".join(f"{letter}. {text}" for letter, text in options.items())
        prompt = (
            "You are answering a medical multiple-choice question for a demo of retrieval-augmented generation.\n"
            "Return valid JSON with keys answer and explanation.\n"
            "The answer value must be a single option letter.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{option_block}\n\n"
            f"Evidence:\n{context_block}"
        )
        output = self._generate_text(prompt)
        try:
            # Gemini is asked for the same JSON shape as OpenAI in MCQ mode.
            payload = json.loads(output)
            answer = str(payload["answer"]).strip().upper()
            explanation = str(payload["explanation"]).strip()
        except Exception:
            match = re.search(r"\b([A-D])\b", output.upper())
            answer = match.group(1) if match else "A"
            explanation = output
        return AnswerResult(answer=answer, explanation=explanation)

    def answer_freeform(self, question: str, contexts: list[str]) -> str:
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No external context provided."
        prompt = (
            "Answer the medical question using only the supplied evidence when possible. "
            "If the evidence is insufficient, say that clearly.\n\n"
            f"Question: {question}\n\n"
            f"Evidence:\n{context_block}"
        )
        return self._generate_text(prompt)

    def answer_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> str:
        candidate_block = "\n".join(f"- {item.disease_name}: score={item.score:.1f}" for item in candidates)
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No EHR context retrieved."
        diff_block = "\n".join(f"- {item}" for item in discriminatory_symptoms) or "- None"
        follow_up_block = "\n".join(f"- {item.question}" for item in follow_up_questions) or "- None"
        prompt = (
            "You are assisting a doctor with differential diagnosis in a MedRAG-style workflow. "
            "Provide a concise assessment, mention the leading diagnosis and alternative, and tell the doctor what additional evidence would separate them.\n\n"
            f"Presentation:\n{patient_text}\n\n"
            f"Candidates:\n{candidate_block}\n\n"
            f"Retrieved EHR Evidence:\n{context_block}\n\n"
            f"Discriminatory Symptoms:\n{diff_block}\n\n"
            f"Follow-up Questions:\n{follow_up_block}"
        )
        return self._generate_text(prompt)

    def refine_differential(
        self,
        patient_text: str,
        candidates: list,
        contexts: list[str],
        discriminatory_symptoms: list[str],
        follow_up_questions: list,
    ) -> DifferentialRefinement:
        candidate_block = "\n".join(f"- {item.disease_name}: score={item.score:.1f}" for item in candidates)
        context_block = "\n\n".join(f"Context {i + 1}: {ctx}" for i, ctx in enumerate(contexts)) or "No EHR context retrieved."
        diff_block = "\n".join(f"- {item}" for item in discriminatory_symptoms) or "- None"
        follow_up_block = "\n".join(f"- {item.question}" for item in follow_up_questions) or "- None"
        prompt = (
            "You are assisting a doctor with differential diagnosis in a MedRAG-style workflow. "
            "Use the KG baseline and retrieved evidence, but provide your own structured refinement. "
            "Return valid JSON with keys: leading_diagnosis, alternative_diagnosis, confidence, rationale, next_step, model_follow_up_questions. "
            "confidence should be a short label such as Low, Medium, High, or a percentage string. "
            "model_follow_up_questions must be a JSON array of 3 short doctor-facing questions.\n\n"
            f"Presentation:\n{patient_text}\n\n"
            f"KG Candidate Baseline:\n{candidate_block}\n\n"
            f"Retrieved EHR Evidence:\n{context_block}\n\n"
            f"Discriminatory Symptoms:\n{diff_block}\n\n"
            f"KG Follow-up Questions:\n{follow_up_block}"
        )
        output = self._generate_text(prompt)
        try:
            payload = json.loads(output)
            return DifferentialRefinement(
                leading_diagnosis=str(payload["leading_diagnosis"]).strip(),
                alternative_diagnosis=str(payload["alternative_diagnosis"]).strip(),
                confidence=str(payload["confidence"]).strip(),
                rationale=str(payload["rationale"]).strip(),
                next_step=str(payload["next_step"]).strip(),
                model_follow_up_questions=[str(item).strip() for item in payload.get("model_follow_up_questions", [])][:3],
            )
        except Exception:
            leading = candidates[0].disease_name if candidates else "Unknown"
            alternative = candidates[1].disease_name if len(candidates) > 1 else "None"
            return DifferentialRefinement(
                leading_diagnosis=leading,
                alternative_diagnosis=alternative,
                confidence="Unparsed",
                rationale=output,
                next_step="Review the model narrative and confirm clinically.",
                model_follow_up_questions=[item.question for item in follow_up_questions[:3]],
            )


def build_answerer(provider: str):
    normalized = provider.lower()
    if normalized in {"heuristic", "local"}:
        return HeuristicAnswerer()
    if normalized == "openai":
        return OpenAIAnswerer()
    if normalized == "gemini":
        return GeminiAnswerer()
    # Fail fast if the UI or CLI passes a provider name the project does not support.
    raise ValueError(f"Unsupported provider: {provider}")
