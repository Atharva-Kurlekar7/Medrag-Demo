# Mini MedRAG Demo

This project is a small demo inspired by the research paper `MedRAG: Enhancing Retrieval-augmented Generation with Knowledge Graph-Elicited Reasoning for Healthcare Copilot`.

It now mirrors the paper more closely by adding a four-tier diagnostic knowledge graph and follow-up-question generation for ambiguous disease pairs.

## Paper-style four steps

1. Extract manifestations from the patient presentation.
2. Match them into a four-tier diagnostic KG:
   L1 broad category -> L2 subcategory -> L3 disease -> L4 manifestations and diagnostic differences.
3. Retrieve similar EHR notes for the leading candidate diseases.
4. Combine KG differences and retrieved EHR evidence to produce diagnosis support, discriminatory symptoms, and follow-up questions for the doctor to ask the patient.

## Project structure

- `data/corpus.json`: tiny EHR-like note corpus used for retrieval.
- `data/questions.json`: tiny multiple-choice benchmark for `cot` vs `rag`.
- `data/diagnostic_kg.json`: small four-tier diagnostic knowledge graph.
- `src/medrag_demo/kg.py`: four-tier KG matching and follow-up question generation.
- `src/medrag_demo/retriever.py`: TF-IDF retriever over the mini EHR corpus.
- `src/medrag_demo/pipeline.py`: MedRAG-style pipeline for QA and differential diagnosis.
- `src/medrag_demo/llm.py`: heuristic answerer and optional OpenAI answerer.
- `compare_models.py`: compares GPT and Gemini on the same differential diagnosis case.
- `app.py`: Streamlit UI that exposes differential diagnosis, model comparison, benchmark, and question answering.
- `run_benchmark.py`: compares no-retrieval baseline vs retrieval benchmark.
- `ask.py`: simple free-form retrieval demo.
- `differential_demo.py`: main MedRAG-style differential diagnosis demo.
- `.env.example`: environment variables for OpenAI-backed runs.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

If you want OpenAI responses:

```bash
export OPENAI_API_KEY=your_key
export OPENAI_MODEL=gpt-5.2
export GEMINI_API_KEY=your_key
export GEMINI_MODEL=gemini-2.5-pro
```

## Run

Benchmark:

```bash
python3 run_benchmark.py
```

Single retrieval question:

```bash
python3 ask.py --question "What is the first-line treatment for anaphylaxis?"
```

Paper-style differential diagnosis demo:

```bash
python3 differential_demo.py --symptoms "Patient has wheezing, shortness of breath, and hives after peanut exposure with low blood pressure"
```

Streamlit UI:

```bash
streamlit run app.py
```

OpenAI-backed differential diagnosis:

```bash
python3 differential_demo.py --provider openai --symptoms "Patient has vomiting, abdominal pain, polyuria, polydipsia, and fruity breath"
```

Compare OpenAI vs Gemini:

```bash
python3 compare_models.py --symptoms "Patient has fever, headache, neck stiffness, and photophobia"
```

## Notes

- This is still a tiny demo, not the full DDXPlus or CPDD research setup.
- The KG is hand-authored and intentionally small, but it follows the paper’s four-tier idea.
- The follow-up questions are explicitly generated from discriminatory manifestations between the top candidate diseases.
