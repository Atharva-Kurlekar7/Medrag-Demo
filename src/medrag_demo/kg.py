from __future__ import annotations

from dataclasses import dataclass

from medrag_demo.llm import _tokenize


@dataclass
class DiseaseCandidate:
    disease_id: str
    disease_name: str
    l1_category: str
    l2_subcategory: str
    score: float
    matched_features: list[str]
    discriminators: list[str]


@dataclass
class FollowUpQuestion:
    question: str
    why: str
    target_diseases: list[str]


class DiagnosticKnowledgeGraph:
    def __init__(self, payload: dict):
        tiers = payload["tiers"]
        self.l1 = {item["id"]: item for item in tiers["L1"]}
        self.l2 = {item["id"]: item for item in tiers["L2"]}
        self.l3 = {item["id"]: item for item in tiers["L3"]}
        # L4 stores the symptom and discriminator nodes used for matching.
        self.l4 = list(tiers["L4"])

    def _disease_hierarchy(self, disease_id: str) -> tuple[str, str]:
        disease = self.l3[disease_id]
        l2 = self.l2[disease["parent"]]
        l1 = self.l1[l2["parent"]]
        return l1["name"], l2["name"]

    def match(self, patient_text: str) -> list[DiseaseCandidate]:
        tokens = _tokenize(patient_text)
        # Every disease starts at zero and gains score when patient text matches KG nodes.
        scores: dict[str, float] = {disease_id: 0.0 for disease_id in self.l3}
        matched_features: dict[str, list[str]] = {disease_id: [] for disease_id in self.l3}
        discriminators: dict[str, list[str]] = {disease_id: [] for disease_id in self.l3}

        for node in self.l4:
            node_tokens = _tokenize(node["text"])
            overlap = len(tokens & node_tokens)
            if overlap == 0:
                continue

            # Discriminator nodes matter more because they separate similar diseases.
            weight = 2.5 if node["type"] == "difference" else 1.0
            for disease_id in node["diseases"]:
                scores[disease_id] += overlap * weight
                if node["type"] == "difference":
                    discriminators[disease_id].append(node["text"])
                else:
                    matched_features[disease_id].append(node["text"])

        ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
        results: list[DiseaseCandidate] = []
        for disease_id, score in ranked:
            if score <= 0:
                continue
            l1_name, l2_name = self._disease_hierarchy(disease_id)
            results.append(
                DiseaseCandidate(
                    disease_id=disease_id,
                    disease_name=self.l3[disease_id]["name"],
                    l1_category=l1_name,
                    l2_subcategory=l2_name,
                    score=score,
                    matched_features=matched_features[disease_id],
                    discriminators=discriminators[disease_id],
                )
            )
        return results

    def build_follow_up_questions(self, candidates: list[DiseaseCandidate]) -> list[FollowUpQuestion]:
        if len(candidates) < 2:
            return []

        # Follow-up questions are generated only for the top competing diagnoses.
        top_ids = [candidate.disease_id for candidate in candidates[:2]]
        questions: list[FollowUpQuestion] = []
        seen: set[str] = set()

        for node in self.l4:
            disease_set = set(node["diseases"])
            if not disease_set.intersection(top_ids):
                continue
            if len(disease_set) == 1 and node["type"] in {"feature", "difference"}:
                disease_id = next(iter(disease_set))
                other_id = top_ids[1] if disease_id == top_ids[0] else top_ids[0]
                disease_name = self.l3[disease_id]["name"]
                other_name = self.l3[other_id]["name"]
                feature = node["text"]
                question = self._feature_to_question(feature)
                if question in seen:
                    continue
                seen.add(question)
                questions.append(
                    FollowUpQuestion(
                        question=question,
                        why=f"This helps distinguish {disease_name} from {other_name}.",
                        target_diseases=[disease_name, other_name],
                    )
                )
        return questions[:4]

    def _feature_to_question(self, feature: str) -> str:
        prompts = {
            "hives": "Ask whether the patient has hives or a diffuse skin rash.",
            "lip swelling": "Ask whether there is lip, tongue, or facial swelling.",
            "polyuria": "Ask whether the patient has been urinating more than usual.",
            "polydipsia": "Ask whether the patient has been unusually thirsty.",
            "fruity breath": "Ask whether anyone noticed a fruity odor on the breath.",
            "diarrhea": "Ask whether diarrhea is present.",
            "fever": "Ask whether the patient has fever.",
            "neck stiffness": "Ask whether neck stiffness or pain with neck flexion is present.",
            "hypotension after allergen exposure strongly favors anaphylaxis over asthma exacerbation": "Ask whether symptoms started after a clear allergen exposure and whether blood pressure dropped.",
            "absence of rash and stable blood pressure favor asthma exacerbation over anaphylaxis": "Ask whether there is no rash and whether blood pressure has stayed stable.",
            "marked hyperglycemia with polyuria and fruity breath favors diabetic ketoacidosis over gastroenteritis": "Ask whether the patient has marked hyperglycemia, polyuria, or fruity breath.",
            "diarrhea and sick contact without hyperglycemia favor gastroenteritis over diabetic ketoacidosis": "Ask whether diarrhea followed a sick contact and whether there is no hyperglycemia.",
            "fever and neck stiffness strongly favor bacterial meningitis over migraine": "Ask whether fever and neck stiffness are both present.",
            "recurrent similar unilateral headaches without fever favor migraine over meningitis": "Ask whether this is a recurrent similar headache pattern without fever."
        }
        return prompts.get(feature, f"Ask specifically whether the patient has {feature}.")
