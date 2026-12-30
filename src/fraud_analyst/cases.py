"""Retrieval over past investigations, with FAISS.

Two indexes answer two questions. "Which cases were flagged for the same reasons as this payment?"
compares SHAP vectors. "Which cases mention what the analyst asked about?" compares text
embeddings. See the README for how the first was chosen over text search.

    uv run python -m fraud_analyst.cases     # build the text embeddings
"""

from pathlib import Path
from typing import Protocol

import faiss
import numpy as np
import pandas as pd

from fraud_analyst.config import ARTIFACTS, DATA_DIR

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
faiss.omp_set_num_threads(1)


class Encoder(Protocol):
    def __call__(self, texts: list[str]) -> np.ndarray: ...


class FastEmbedEncoder:
    """Runs locally, so case text never leaves the machine for retrieval."""

    def __init__(self, cache_dir: Path = ARTIFACTS / "embedding_model"):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(cache_dir))

    def __call__(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts, batch_size=8)), dtype="float32")


def unit(vectors: np.ndarray) -> np.ndarray:
    vectors = np.ascontiguousarray(vectors, dtype="float32")
    return vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)


class CaseIndex:
    """Cosine similarity over one vector per case."""

    def __init__(self, cases: pd.DataFrame, vectors: np.ndarray):
        if len(vectors) != len(cases):
            raise ValueError("case vectors do not match the case table; rebuild them")
        self.cases = cases.reset_index(drop=True)
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(unit(vectors))

    def search(self, vector: np.ndarray, before: pd.Timestamp, k: int = 3) -> list[dict]:
        """Nearest cases that were already closed at `before`."""
        eligible = np.flatnonzero((self.cases["closed_at"] < before).to_numpy())
        if not len(eligible):
            return []
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(eligible.astype("int64")))
        scores, ids = self.index.search(
            unit(vector.reshape(1, -1)), min(k, len(eligible)), params=params)
        return [
            {**self.cases.iloc[i][["case_id", "transaction_id", "outcome", "typology",
                                   "summary"]].to_dict(),
             "closed_at": self.cases.iloc[i]["closed_at"].isoformat(),
             "similarity": round(float(s), 3)}
            for s, i in zip(scores[0], ids[0], strict=True) if i >= 0
        ]


def build_text_vectors(data_dir: Path, artifacts: Path, encoder: Encoder) -> None:
    cases = pd.read_parquet(Path(data_dir) / "cases.parquet")
    np.save(Path(artifacts) / "case_vectors.npy", encoder(cases["summary"].tolist()))


if __name__ == "__main__":
    build_text_vectors(DATA_DIR, ARTIFACTS, FastEmbedEncoder())
