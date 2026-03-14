from __future__ import annotations

from dataclasses import dataclass

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@dataclass
class RetrievedDocument:
    doc_id: str
    title: str
    source: str
    text: str
    score: float


class TfidfRetriever:
    def __init__(self, documents: list[dict]):
        self.documents = documents
        # The demo keeps retrieval local and lightweight with sparse lexical matching.
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self.doc_texts = [self._join_document(doc) for doc in documents]
        self.doc_vectors = self.vectorizer.fit_transform(self.doc_texts)

    def _join_document(self, doc: dict) -> str:
        return f"{doc['title']} {doc['text']}"

    def search(self, query: str, top_k: int = 3, disease_filter: set[str] | None = None) -> list[RetrievedDocument]:
        query_vector = self.vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.doc_vectors)[0]
        ranked_indices = similarities.argsort()[::-1]

        results: list[RetrievedDocument] = []
        for idx in ranked_indices:
            if similarities[idx] <= 0:
                continue
            doc = self.documents[idx]
            # Differential mode narrows retrieval to the top KG disease candidates.
            if disease_filter and doc.get("disease") not in disease_filter:
                continue
            results.append(
                RetrievedDocument(
                    doc_id=doc["id"],
                    title=doc["title"],
                    source=doc["source"],
                    text=doc["text"],
                    score=float(similarities[idx]),
                )
            )
            if len(results) >= top_k:
                break
        return results
