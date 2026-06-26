import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INDEX_PATH = Path("data/kb/medical_kb.faiss")
META_PATH = Path("data/kb/medical_kb_meta.pkl")
EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class KBRetriever:
    def __init__(self):
        if not INDEX_PATH.exists():
            raise FileNotFoundError(f"FAISS 索引不存在: {INDEX_PATH}")
        if not META_PATH.exists():
            raise FileNotFoundError(f"元数据文件不存在: {META_PATH}")

        self.index = faiss.read_index(str(INDEX_PATH))
        with open(META_PATH, "rb") as f:
            self.meta = pickle.load(f)

        self.model = SentenceTransformer(EMBED_MODEL_NAME)

    def retrieve(self, query, top_k=3):
        query = str(query).strip()
        if not query:
            return "[Retrieved]\n1. 查询为空"

        query_emb = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

        scores, indices = self.index.search(query_emb, top_k)

        lines = ["[Retrieved]"]
        for rank, (score, idx) in enumerate(zip(scores[0], indices[0]), start=1):
            if idx < 0 or idx >= len(self.meta):
                continue
            item = self.meta[idx]
            text = item.get("text", "")
            disease = item.get("related_diseases", "")
            label = item.get("label", "")

            prefix_parts = []
            if disease:
                prefix_parts.append(f"疾病: {disease}")
            if label:
                prefix_parts.append(f"科室: {label}")

            prefix = "；".join(prefix_parts)
            if prefix:
                lines.append(f"{rank}. {prefix}。{text}")
            else:
                lines.append(f"{rank}. {text}")

        return "\n".join(lines)


_retriever = None


def get_retriever():
    global _retriever
    if _retriever is None:
        _retriever = KBRetriever()
    return _retriever


def retrieve_from_kb(query, top_k=3):
    retriever = get_retriever()
    return retriever.retrieve(query, top_k=top_k)


if __name__ == "__main__":
    retriever = get_retriever()
    demo_query = "前列腺炎 并发症"
    print(retriever.retrieve(demo_query, top_k=3))
