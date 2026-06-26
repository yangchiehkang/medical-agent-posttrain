import json
import random
import re
from pathlib import Path
from collections import Counter

INPUT_PATH = Path("data/agent/agent_train_seed.json")
OUTPUT_JSON_PATH = Path("data/agent/manual_refine_candidates.json")
OUTPUT_JSONL_PATH = Path("data/agent/manual_refine_candidates.jsonl")
OUTPUT_STATS_PATH = Path("data/agent/manual_refine_stats.json")

TARGET_DIRECT = 20
TARGET_TOOL = 20
TARGET_ERROR = 10


def clean_text(text):
    if text is None:
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def score_sample(sample):
    """
    为人工精选候选打分：
    分数越高，越适合纳入人工修订模板库。
    """
    score = 0

    user = clean_text(sample.get("user", ""))
    assistant = clean_text(sample.get("assistant", ""))
    sample_type = sample.get("type", "")

    # 1. 问题长度适中更好：太短信息不足，太长难改
    user_len = len(user)
    if 20 <= user_len <= 120:
        score += 3
    elif 121 <= user_len <= 180:
        score += 2
    elif 10 <= user_len < 20:
        score += 1

    # 2. assistant 结构完整加分
    if "Thought:" in assistant:
        score += 1
    if "Final Answer:" in assistant:
        score += 1
    if sample_type in ["tool_call", "error_recovery"] and "Action:" in assistant:
        score += 2
    if sample_type in ["tool_call", "error_recovery"] and "Observation:" in assistant:
        score += 2

    # 3. query 太机械则扣分
    if '医疗处理建议' in assistant:
        score -= 2
    if 'retrieve_from_kb("从' in assistant:
        score -= 3
    if 'retrieve_from_kb("患者' in assistant:
        score -= 2

    # 4. 错误恢复样本本身更有价值
    if sample_type == "error_recovery":
        score += 3
    elif sample_type == "tool_call":
        score += 2
    elif sample_type == "direct_answer":
        score += 1

    # 5. 避免过高风险或特别难规范的语气
    risky_keywords = ["必须", "唯一", "绝对", "立刻大量服用"]
    for kw in risky_keywords:
        if kw in assistant:
            score -= 2

    # 6. 如果 related_diseases 非空，通常更好修
    if clean_text(sample.get("related_diseases", "")):
        score += 2

    return score


def pick_top_k(samples, k):
    scored = [(score_sample(s), s) for s in samples]
    scored.sort(key=lambda x: x[0], reverse=True)
    return [item[1] for item in scored[:k]]


def build_refine_note(sample):
    """
    给每条样本自动附一个人工修改提示。
    """
    sample_type = sample.get("type", "")

    if sample_type == "direct_answer":
        return (
            "人工修改建议：检查 Final Answer 的医学措辞是否更稳妥；"
            "避免绝对化结论；补充必要的就医建议；保持无需工具调用。"
        )

    if sample_type == "tool_call":
        return (
            "人工修改建议：重点修改 query，使其更像真实检索关键词；"
            "将 Observation 改成知识库摘要风格；"
            "让 Final Answer 明显基于 Observation，并保持医疗表达审慎。"
        )

    if sample_type == "error_recovery":
        return (
            "人工修改建议：重点修改失败原因与重试逻辑；"
            "避免所有样本都用同一种失败模式；"
            "让第二次 Action 更具体，Observation 更可信。"
        )

    return "人工修改建议：检查整体表达是否自然、规范、可训练。"


def transform_for_manual_refine(sample, idx):
    return {
        "id": f"manual_refine_{idx:03d}",
        "type": sample.get("type", ""),
        "task_type": sample.get("task_type", ""),
        "source_label": sample.get("source_label", ""),
        "related_diseases": sample.get("related_diseases", ""),
        "user": sample.get("user", ""),
        "assistant_original": sample.get("assistant", ""),
        "assistant_revised": "",
        "refine_note": build_refine_note(sample),
        "quality_focus": {
            "query": sample.get("type") in ["tool_call", "error_recovery"],
            "observation": sample.get("type") in ["tool_call", "error_recovery"],
            "final_answer_style": True
        }
    }


def main():
    random.seed(42)

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    direct_samples = [x for x in data if x.get("type") == "direct_answer"]
    tool_samples = [x for x in data if x.get("type") == "tool_call"]
    error_samples = [x for x in data if x.get("type") == "error_recovery"]

    selected_direct = pick_top_k(direct_samples, TARGET_DIRECT)
    selected_tool = pick_top_k(tool_samples, TARGET_TOOL)
    selected_error = pick_top_k(error_samples, TARGET_ERROR)

    selected = selected_direct + selected_tool + selected_error
    random.shuffle(selected)

    final_data = [
        transform_for_manual_refine(sample, idx + 1)
        for idx, sample in enumerate(selected)
    ]

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(final_data, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_JSONL_PATH, "w", encoding="utf-8") as f:
        for item in final_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    stats = {
        "total_selected": len(final_data),
        "type_distribution": dict(Counter(item["type"] for item in final_data)),
        "task_type_distribution": dict(Counter(item["task_type"] for item in final_data)),
        "source_label_distribution": dict(Counter(item["source_label"] for item in final_data)),
    }

    with open(OUTPUT_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"已生成人工精修候选集 JSON:  {OUTPUT_JSON_PATH}")
    print(f"已生成人工精修候选集 JSONL: {OUTPUT_JSONL_PATH}")
    print(f"已生成统计信息:            {OUTPUT_STATS_PATH}")
    print(f"\n总候选数: {len(final_data)}")
    print("类型分布:")
    for k, v in stats["type_distribution"].items():
        print(f"  {k}: {v}")

    if final_data:
        print("\n第一条候选样本预览:\n")
        print(json.dumps(final_data[0], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
