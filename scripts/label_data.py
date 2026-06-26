import json
from pathlib import Path

INPUT_PATH = Path("data/processed/debug_200.json")
OUTPUT_PATH = Path("data/processed/labeled_debug_200.json")


def assign_task_type(sample):
    text = (sample["input"] + " " + sample["output"]).lower()

    calc_keywords = ["多少", "剂量", "几次", "每天", "每次", "mg", "毫克", "体重", "年龄", "计算"]
    retrieval_keywords = ["能不能", "是否可以", "适合吗", "怎么办", "原因", "症状", "治疗", "副作用", "禁忌"]
    error_keywords = ["如果没有效果", "失败", "无效", "不适合", "过敏", "查不到", "不明确"]

    if any(k in text for k in calc_keywords):
        return "calculation_needed"
    elif any(k in text for k in error_keywords):
        return "error_recovery_candidate"
    elif any(k in text for k in retrieval_keywords):
        return "retrieval_needed"
    else:
        return "direct_answer"


with open(INPUT_PATH, "r", encoding="utf-8") as f:
    data = json.load(f)

for item in data:
    item["task_type"] = assign_task_type(item)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(data, f, ensure_ascii=False, indent=2)

print(f"已保存带标签数据到: {OUTPUT_PATH}")

# 统计分布
stats = {}
for item in data:
    t = item["task_type"]
    stats[t] = stats.get(t, 0) + 1

print("任务类型统计:")
for k, v in stats.items():
    print(f"{k}: {v}")
