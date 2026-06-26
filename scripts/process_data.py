import json
import re
from pathlib import Path

RAW_PATH = Path("data/raw/huatuo26m_lite_train.json")
PROCESSED_DIR = Path("data/processed")
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

CLEANED_PATH = PROCESSED_DIR / "cleaned_all.json"


def is_empty_text(text):
    return text is None or len(str(text).strip()) == 0


def is_too_short(question, answer):
    return len(question.strip()) < 3 or len(answer.strip()) < 5


def has_garbled_text(text):
    text = str(text)
    if "�" in text:
        return True

    # 统计中文、英文、数字的数量
    valid_chars = re.findall(r'[\u4e00-\u9fffA-Za-z0-9]', text)
    if len(text) > 0 and len(valid_chars) / max(len(text), 1) < 0.3:
        return True

    return False


def is_meaningless_answer(answer):
    bad_answers = {
        "不知道", "不清楚", "无", "嗯", "好的", "咨询医生", "建议咨询医生"
    }
    return answer.strip() in bad_answers


with open(RAW_PATH, "r", encoding="utf-8") as f:
    raw_data = json.load(f)

print(f"原始样本数: {len(raw_data)}")

cleaned_data = []
seen_pairs = set()

removed_empty = 0
removed_short = 0
removed_garbled = 0
removed_meaningless = 0
removed_duplicate = 0

for item in raw_data:
    question = str(item.get("question", "")).strip()
    answer = str(item.get("answer", "")).strip()

    if is_empty_text(question) or is_empty_text(answer):
        removed_empty += 1
        continue

    if is_too_short(question, answer):
        removed_short += 1
        continue

    if has_garbled_text(question) or has_garbled_text(answer):
        removed_garbled += 1
        continue

    if is_meaningless_answer(answer):
        removed_meaningless += 1
        continue

    pair_key = (question, answer)
    if pair_key in seen_pairs:
        removed_duplicate += 1
        continue
    seen_pairs.add(pair_key)

    normalized_item = {
        "instruction": "请回答下面的医疗问题。",
        "input": question,
        "output": answer,
        "label": item.get("label", ""),
        "score": item.get("score", None),
        "related_diseases": item.get("related_diseases", "")
    }

    cleaned_data.append(normalized_item)

with open(CLEANED_PATH, "w", encoding="utf-8") as f:
    json.dump(cleaned_data, f, ensure_ascii=False, indent=2)

print(f"清洗后样本数: {len(cleaned_data)}")
print(f"删除空样本: {removed_empty}")
print(f"删除过短样本: {removed_short}")
print(f"删除乱码样本: {removed_garbled}")
print(f"删除无意义样本: {removed_meaningless}")
print(f"删除重复样本: {removed_duplicate}")
print(f"清洗结果已保存到: {CLEANED_PATH}")

print("\n清洗后第一条样本:")
print(cleaned_data[0])

import random

TRAIN_DIR = Path("data/train")
DEV_DIR = Path("data/dev")
TEST_DIR = Path("data/test")

TRAIN_DIR.mkdir(parents=True, exist_ok=True)
DEV_DIR.mkdir(parents=True, exist_ok=True)
TEST_DIR.mkdir(parents=True, exist_ok=True)

DEBUG_PATH = PROCESSED_DIR / "debug_200.json"
TRAIN_PATH = TRAIN_DIR / "train_2000.json"
DEV_PATH = DEV_DIR / "dev_200.json"
TEST_PATH = TEST_DIR / "test_200.json"

random.seed(42)
random.shuffle(cleaned_data)

debug_size = min(200, len(cleaned_data))
train_size = min(2000, max(0, len(cleaned_data) - 400))
dev_size = min(200, max(0, len(cleaned_data) - debug_size - train_size))
test_size = min(200, max(0, len(cleaned_data) - debug_size - train_size - dev_size))

debug_data = cleaned_data[:debug_size]
train_data = cleaned_data[debug_size:debug_size + train_size]
dev_data = cleaned_data[debug_size + train_size:debug_size + train_size + dev_size]
test_data = cleaned_data[debug_size + train_size + dev_size:debug_size + train_size + dev_size + test_size]

with open(DEBUG_PATH, "w", encoding="utf-8") as f:
    json.dump(debug_data, f, ensure_ascii=False, indent=2)

with open(TRAIN_PATH, "w", encoding="utf-8") as f:
    json.dump(train_data, f, ensure_ascii=False, indent=2)

with open(DEV_PATH, "w", encoding="utf-8") as f:
    json.dump(dev_data, f, ensure_ascii=False, indent=2)

with open(TEST_PATH, "w", encoding="utf-8") as f:
    json.dump(test_data, f, ensure_ascii=False, indent=2)

print("\n数据划分完成:")
print(f"debug: {len(debug_data)} -> {DEBUG_PATH}")
print(f"train: {len(train_data)} -> {TRAIN_PATH}")
print(f"dev:   {len(dev_data)} -> {DEV_PATH}")
print(f"test:  {len(test_data)} -> {TEST_PATH}")
