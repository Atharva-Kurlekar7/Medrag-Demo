from __future__ import annotations

import statistics
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

from medrag_demo.dataset import load_env, load_json
from medrag_demo.pipeline import MiniMedRAG


load_env(ROOT / ".env")

st.set_page_config(
    page_title="Mini MedRAG Demo",
    page_icon=":hospital:",
    layout="wide",
)


@st.cache_resource
def load_resources() -> tuple[list[dict], dict, list[dict]]:
    # Cache the demo assets so Streamlit reruns stay fast.
    documents = load_json(ROOT / "data" / "corpus.json")
    kg = load_json(ROOT / "data" / "diagnostic_kg.json")
    questions = load_json(ROOT / "data" / "questions.json")
    return documents, kg, questions


def build_pipeline(provider: str) -> MiniMedRAG:
    documents, kg, _ = load_resources()
    return MiniMedRAG(documents, kg, provider=provider)


def render_differential_result(result: dict) -> None:
    top_col, evidence_col = st.columns([1, 1])

    with top_col:
        st.subheader("Top Candidates")
        for candidate in result["candidates"]:
            with st.container(border=True):
                st.markdown(f"**{candidate.disease_name}**")
                st.caption(f"Score: {candidate.score:.1f} | {candidate.l1_category} > {candidate.l2_subcategory}")
                if candidate.matched_features:
                    st.write("Matched features:", ", ".join(candidate.matched_features))
                if candidate.discriminators:
                    st.write("Discriminators:", "; ".join(candidate.discriminators))

        st.subheader("Discriminatory Symptoms")
        if result["discriminatory_symptoms"]:
            for item in result["discriminatory_symptoms"]:
                st.write(f"- {item}")
        else:
            st.write("No explicit discriminatory symptoms found.")

        st.subheader("Follow-up Questions")
        if result["follow_up_questions"]:
            for item in result["follow_up_questions"]:
                with st.container(border=True):
                    st.write(item.question)
                    st.caption(item.why)
        else:
            st.write("No follow-up questions generated.")

    with evidence_col:
        st.subheader("Retrieved EHR Evidence")
        if result["retrieved_docs"]:
            for doc in result["retrieved_docs"]:
                with st.container(border=True):
                    st.markdown(f"**{doc.title}**")
                    st.caption(f"{doc.doc_id} | score={doc.score:.3f}")
                    st.write(doc.text)
        else:
            st.write("No documents retrieved.")

        st.subheader("Assessment")
        st.write(result["assessment"])


def run_benchmark_ui(provider: str) -> None:
    documents, _, questions = load_resources()
    # The benchmark tab uses the same backend logic as the CLI benchmark script.
    pipeline = MiniMedRAG(documents, provider=provider)
    summary: dict[str, float] = {}

    for mode in ("cot", "rag"):
        predictions = [pipeline.answer_question(item, mode=mode, top_k=3) for item in questions]
        accuracy = statistics.mean(pred.correct for pred in predictions) if predictions else 0.0
        summary[mode] = accuracy

        st.subheader(f"{mode.upper()} Results")
        for item, prediction in zip(questions, predictions):
            with st.expander(f"{item['id']}: {item['question']}"):
                st.write("Predicted:", prediction.predicted)
                st.write("Gold:", prediction.gold)
                st.write("Correct:", prediction.correct)
                st.write("Why:", prediction.explanation)
                if prediction.retrieved_docs:
                    st.write("Retrieved documents:")
                    for doc in prediction.retrieved_docs:
                        st.write(f"- {doc.doc_id} | score={doc.score:.3f} | {doc.title}")

    metric_col1, metric_col2, metric_col3 = st.columns(3)
    metric_col1.metric("COT Accuracy", f"{summary['cot']:.0%}")
    metric_col2.metric("RAG Accuracy", f"{summary['rag']:.0%}")
    metric_col3.metric("Lift", f"{summary['rag'] - summary['cot']:+.0%}")


st.title("Mini MedRAG Demo")
st.caption("Four-step KG-guided retrieval-augmented differential diagnosis demo with OpenAI and Gemini comparison.")

st.markdown(
    """
1. Extract manifestations from the patient presentation.
2. Match them into the four-tier diagnostic knowledge graph.
3. Retrieve similar EHR notes for the leading candidate diseases.
4. Generate assessment, discriminatory symptoms, and follow-up questions.
"""
)

tab_diff, tab_compare, tab_benchmark, tab_ask = st.tabs(
    ["Differential Diagnosis", "OpenAI vs Gemini", "Benchmark", "Ask a Question"]
)

with tab_diff:
    st.subheader("Run Differential Diagnosis")
    symptoms = st.text_area(
        "Patient presentation",
        value="Patient has wheezing, hives, lip swelling, and low blood pressure after peanut exposure.",
        height=140,
    )
    provider = st.selectbox("Provider", options=["heuristic", "openai", "gemini"], index=0, key="diff_provider")

    if st.button("Run Differential Diagnosis", type="primary"):
        try:
            pipeline = build_pipeline(provider)
            result = pipeline.differential_diagnosis(symptoms)
        except Exception as exc:
            st.error(f"Run failed: {exc}")
        else:
            render_differential_result(result)

with tab_compare:
    st.subheader("Compare KG Baseline, Heuristic, OpenAI, and Gemini")
    compare_symptoms = st.text_area(
        "Shared patient presentation",
        value="Patient has fever, headache, neck stiffness, and photophobia.",
        height=140,
    )
    st.caption("This section always runs all three providers together on the same KG matches and retrieved evidence.")
    if st.button("Run Full Comparison", type="primary"):
        # Show the shared deterministic baseline first so model differences are easier to see.
        baseline_pipeline = build_pipeline("heuristic")
        baseline_result = baseline_pipeline.differential_diagnosis(compare_symptoms)

        st.markdown("### KG Baseline")
        base_col1, base_col2 = st.columns(2)
        with base_col1:
            st.write("Candidate scores:")
            for candidate in baseline_result["candidates"]:
                st.write(f"- {candidate.disease_name}: {candidate.score:.1f}")
            st.write("Discriminatory symptoms:")
            for item in baseline_result["discriminatory_symptoms"]:
                st.write(f"- {item}")
        with base_col2:
            st.write("KG follow-up questions:")
            for item in baseline_result["follow_up_questions"]:
                st.write(f"- {item.question}")
            st.write("Retrieved evidence:")
            for doc in baseline_result["retrieved_docs"]:
                st.write(f"- {doc.title} ({doc.score:.3f})")

        compare_col1, compare_col2, compare_col3 = st.columns(3)
        for column, provider_name in (
            (compare_col1, "heuristic"),
            (compare_col2, "openai"),
            (compare_col3, "gemini"),
        ):
            with column:
                st.markdown(f"### {provider_name.title()}")
                try:
                    # Each column reruns the same case with a different answerer.
                    pipeline = build_pipeline(provider_name)
                    result = pipeline.differential_diagnosis(compare_symptoms)
                except Exception as exc:
                    st.error(f"{provider_name} failed: {exc}")
                else:
                    refinement = result["refinement"]
                    st.write("Leading diagnosis:", refinement.leading_diagnosis)
                    st.write("Alternative diagnosis:", refinement.alternative_diagnosis)
                    st.write("Confidence:", refinement.confidence)
                    st.write("Rationale:", refinement.rationale)
                    st.write("Next step:", refinement.next_step)
                    st.write("Model follow-up questions:")
                    for item in refinement.model_follow_up_questions:
                        st.write(f"- {item}")
                    with st.expander("Full assessment"):
                        st.write(result["assessment"])

with tab_benchmark:
    st.subheader("Run Tiny Benchmark")
    benchmark_provider = st.selectbox("Benchmark provider", options=["heuristic", "openai", "gemini"], index=0)
    st.write("This runs the small handcrafted question set in both `cot` and `rag` modes.")
    if st.button("Run Benchmark", type="primary"):
        try:
            run_benchmark_ui(benchmark_provider)
        except Exception as exc:
            st.error(f"Benchmark failed: {exc}")

with tab_ask:
    st.subheader("Ask a Free-form Question")
    question = st.text_input("Question", value="What diagnosis fits fever, headache, and neck stiffness?")
    ask_provider = st.selectbox("Question provider", options=["heuristic", "openai", "gemini"], index=0)
    if st.button("Ask", type="primary"):
        try:
            pipeline = build_pipeline(ask_provider)
            answer, retrieved_docs = pipeline.ask(question, top_k=3)
        except Exception as exc:
            st.error(f"Question failed: {exc}")
        else:
            st.write("Answer")
            st.write(answer)
            st.write("Retrieved documents")
            for doc in retrieved_docs:
                with st.container(border=True):
                    st.markdown(f"**{doc.title}**")
                    st.caption(f"{doc.doc_id} | score={doc.score:.3f}")
                    st.write(doc.text)
