"""Map a metric phrase to a World Bank indicator.

Two methods:
  * "tfidf"  - keyword baseline: TF-IDF cosine over indicator name + source note.
  * "embed"  - sentence-transformers (all-MiniLM-L6-v2) cosine over name + source note.

Only the text in the snapshot (indicator name and source note) is used as the
indicator description; no hand-written synonyms are added.
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional

import numpy as np

from .data import Dataset, load_dataset

EMBED_MODEL = "all-MiniLM-L6-v2"


@dataclass
class Candidate:
    indicator_id: str
    indicator_name: str
    score: float
    definition: str
    method: str

    def to_dict(self) -> dict:
        return asdict(self)


class _Base:
    method = "base"

    def __init__(self, dataset: Optional[Dataset] = None):
        self.ds = dataset or load_dataset()
        self.ids = sorted(self.ds.indicators)
        self.docs = [self._doc(i) for i in self.ids]

    def _doc(self, iid: str) -> str:
        ind = self.ds.indicators[iid]
        return f"{ind.name}. {ind.source_note}"

    def scores(self, phrase: str) -> np.ndarray:  # pragma: no cover - abstract
        raise NotImplementedError

    def find(self, phrase: str, k: int = 5) -> List[Candidate]:
        phrase = (phrase or "").strip()
        if not phrase:
            return []
        sc = self.scores(phrase)
        order = np.argsort(-sc)[:k]
        out = []
        for j in order:
            ind = self.ds.indicators[self.ids[j]]
            out.append(Candidate(ind.id, ind.name, float(sc[j]), f"{ind.name}. {ind.source_note}", self.method))
        return out


class TfidfMatcher(_Base):
    method = "tfidf"

    def __init__(self, dataset: Optional[Dataset] = None):
        super().__init__(dataset)
        from sklearn.feature_extraction.text import TfidfVectorizer
        # names are weighted by repeating them once more than the note
        docs = [f"{self.ds.indicators[i].name}. {self.ds.indicators[i].name}. {self.ds.indicators[i].source_note}"
                for i in self.ids]
        self.vec = TfidfVectorizer(stop_words="english", sublinear_tf=True, ngram_range=(1, 2),
                                   token_pattern=r"(?u)\b[A-Za-z][A-Za-z0-9]+\b")
        self.mat = self.vec.fit_transform(docs)

    def scores(self, phrase: str) -> np.ndarray:
        q = self.vec.transform([phrase])
        return (self.mat @ q.T).toarray().ravel()


class EmbedMatcher(_Base):
    method = "embed"
    _model = None

    def __init__(self, dataset: Optional[Dataset] = None, model_name: str = EMBED_MODEL):
        super().__init__(dataset)
        self.model_name = model_name
        self.model = self._load_model(model_name)
        self.doc_vecs = self._enc(self.docs)
        self.name_vecs = self._enc([self.ds.indicators[i].name for i in self.ids])

    @classmethod
    def _load_model(cls, name: str):
        if cls._model is None:
            os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
            os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
            from sentence_transformers import SentenceTransformer
            cls._model = SentenceTransformer(name)
        return cls._model

    def _enc(self, texts: List[str]) -> np.ndarray:
        v = self.model.encode(texts, show_progress_bar=False, normalize_embeddings=True)
        return np.asarray(v, dtype=float)

    def scores(self, phrase: str) -> np.ndarray:
        q = self._enc([phrase])[0]
        # indicator score = max(similarity to name, similarity to name+definition)
        return np.maximum(self.doc_vecs @ q, self.name_vecs @ q)


_CACHE: Dict[tuple, _Base] = {}


def get_matcher(method: str = "embed", dataset: Optional[Dataset] = None) -> _Base:
    """Matcher over the indicators of `dataset` (default: the World Bank snapshot); one cached matcher per
    (method, store object)."""
    # the default World Bank snapshot shares one entry; any other store object gets its own entry (keyed by identity)
    key = (method, 0 if dataset is None or dataset is load_dataset() else id(dataset))
    if key not in _CACHE:
        if method == "tfidf":
            _CACHE[key] = TfidfMatcher(dataset)
        elif method == "embed":
            _CACHE[key] = EmbedMatcher(dataset)
        else:
            raise ValueError(f"unknown matching method {method!r} (use 'tfidf' or 'embed')")
    return _CACHE[key]


def find_indicator(phrase: str, k: int = 5, method: str = "embed", dataset: Optional[Dataset] = None) -> List[Candidate]:
    return get_matcher(method, dataset).find(phrase, k)
