import json
import re
import pickle
from pathlib import Path

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

INPUT_CANDIDATES = [
    Path("data/train/train_2000.json"),
    Path("data/processed/cleaned_all.json"),
    Path("data/processed/debug_200.json"),
]

OUTPUT_DIR = Path("data/kb")
INDEX_PATH = OUTPUT_DIR / "medical_kb.faiss"
META_PATH = OUTPUT_DIR / "medical_kb_meta.pkl"

EMBED_MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
CHUNK_MAX_LEN = 180


def clean_text(text):
    if text is None:
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def pick_input_file():
    for path in INPUT_CANDIDATES:
        if path.exists():
            return path
    raise FileNotFoundError(f"找不到输入文件，候选路径: {INPUT_CANDIDATES}")


def simple_split_text(text, max_len=180):
    """
    简单中文切分：
    优先按句号、分号、问号、叹号切，再合并为长度合适的 chunk
    """
    text = clean_text(text)
    if not text:
        return []

    parts = re.split(r"[。；！？;!?]", text)
    parts = [clean_text(p) for p in parts if clean_text(p)]

    chunks = []
    current = ""

    for part in parts:
        if len(current) + len(part) + 1 <= max_len:
            current = f"{current}。{part}" if current else part
        else:
            if current:
                chunks.append(current)
            if len(part) <= max_len:
                current = part
            else:
                # 对超长句再按长度硬切
                for i in range(0, len(part), max_len):
                    chunks.append(part[i:i + max_len])
                current = ""

    if current:
        chunks.append(current)

    return chunks


def build_documents(data):
    """
    将 QA 数据转成适合检索的文本块。
    """
    documents = []

    for idx, item in enumerate(data):
        question = clean_text(item.get("input", ""))
        answer = clean_text(item.get("output", ""))
        label = clean_text(item.get("label", ""))
        disease = clean_text(item.get("related_diseases", ""))

        if not answer:
            continue

        base_text = ""
        if disease and label:
            base_text = f"疾病: {disease}。科室: {label}。问题: {question}。回答: {answer}"
        elif label:
            base_text = f"科室: {label}。问题: {question}。回答: {answer}"
        else:
            base_text = f"问题: {question}。回答: {answer}"

        chunks = simple_split_text(base_text, max_len=CHUNK_MAX_LEN)

        for chunk_id, chunk in enumerate(chunks):
            documents.append({
                "doc_id": idx,
                "chunk_id": chunk_id,
                "question": question,
                "answer": answer,
                "label": label,
                "related_diseases": disease,
                "text": chunk
            })

    return documents


def main():
    input_path = pick_input_file()
    print(f"使用输入文件: {input_path}")

    with open(input_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    documents = build_documents(data)
    print(f"生成文本块数量: {len(documents)}")

    texts = [doc["text"] for doc in documents]

    print(f"加载 embedding 模型: {EMBED_MODEL_NAME}")
    model = SentenceTransformer(EMBED_MODEL_NAME)

    print("开始编码文本块...")
    embeddings = model.encode(
        texts,
        batch_size=32,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    embeddings = embeddings.astype("float32")
    dim = embeddings.shape[1]

    print("构建 FAISS 索引...")
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    faiss.write_index(index, str(INDEX_PATH))
    with open(META_PATH, "wb") as f:
        pickle.dump(documents, f)

    print(f"已保存索引: {INDEX_PATH}")
    print(f"已保存元数据: {META_PATH}")
    print(f"向量维度: {dim}")
    print(f"索引条目数: {index.ntotal}")


if __name__ == "__main__":
    main()
