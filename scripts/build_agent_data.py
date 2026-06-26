import json
import random
import re
from pathlib import Path
from collections import Counter

INPUT_PATH = Path("data/processed/labeled_debug_200.json")
OUTPUT_JSON_PATH = Path("data/agent/agent_train_seed.json")
OUTPUT_JSONL_PATH = Path("data/agent/agent_train_seed.jsonl")
OUTPUT_STATS_PATH = Path("data/agent/agent_stats.json")

SYSTEM_PROMPT = """[System]
你是一个中文医疗专家智能体。
你可以使用以下工具：
- retrieve_from_kb(query: str) -> str: 从本地医疗知识库检索信息
- calculator(expression: str) -> str: 计算数学表达式

输出格式：
Thought: 说明下一步计划
Action: 工具名(参数)
Observation: 工具返回结果
...（可重复）
Final Answer: 给出最终回答

规则：
- 先思考再行动
- 不要编造工具输出
- 如果工具失败，重新规划
- 最终答案必须依据观察结果
"""


def clean_text(text):
    if text is None:
        return ""
    text = str(text).replace("\r", " ").replace("\n", " ").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def make_observation_from_answer(answer, max_len=120):
    answer = clean_text(answer)
    if len(answer) <= max_len:
        return answer
    return answer[:max_len] + "..."


def build_retrieval_query(sample):
    disease = clean_text(sample.get("related_diseases", ""))
    user_query = clean_text(sample.get("input", ""))

    if disease:
        return f"{disease} 治疗 注意事项"

    return f"{user_query[:20]} 医疗处理建议"


def try_extract_expression(user_query):
    text = clean_text(user_query)

    patterns = [
        r"一天(\d+)次.*?(\d+)天",
        r"每日(\d+)次.*?(\d+)天",
        r"每天(\d+)次.*?(\d+)天",
        r"一日(\d+)次.*?(\d+)天",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)
        if match:
            a = match.group(1)
            b = match.group(2)
            return f"{a} * {b}"

    return None


def safe_eval_expression(expr):
    if not expr:
        return None
    if not re.fullmatch(r"\d+\s*[\*\+\-\/]\s*\d+", expr):
        return None
    try:
        return str(eval(expr))
    except Exception:
        return None


def build_direct_answer(sample):
    answer = clean_text(sample.get("output", ""))
    return f"""[Assistant]
Thought: 该问题可以直接根据医学常识回答，无需调用工具。
Final Answer: {answer}"""


def build_tool_call(sample):
    user_query = clean_text(sample.get("input", ""))
    answer = clean_text(sample.get("output", ""))

    expr = try_extract_expression(user_query)
    calc_result = safe_eval_expression(expr)

    if expr and calc_result:
        return f"""[Assistant]
Thought: 该问题包含明确的频次和天数信息，我先进行简单计算。
Action: calculator("{expr}")
Observation: {calc_result}
Final Answer: {answer}"""

    query = build_retrieval_query(sample)
    obs = make_observation_from_answer(answer, max_len=120)

    return f"""[Assistant]
Thought: 我需要先检索相关医疗信息。
Action: retrieve_from_kb("{query}")
Observation: {obs}
Final Answer: {answer}"""


def build_error_recovery(sample):
    answer = clean_text(sample.get("output", ""))
    user_query = clean_text(sample.get("input", ""))
    query = build_retrieval_query(sample)
    obs = make_observation_from_answer(answer, max_len=120)

    bad_expr = user_query[:18]
    if not bad_expr:
        bad_expr = "医疗问题"

    return f"""[Assistant]
Thought: 我先尝试计算用户问题。
Action: calculator("{bad_expr}")
Observation: Error: invalid expression
Thought: 该问题并非数学计算，应改为知识检索。
Action: retrieve_from_kb("{query}")
Observation: {obs}
Final Answer: {answer}"""


def wrap_sample(sample, agent_type, assistant_text):
    user_text = f"[User]\n{clean_text(sample['input'])}"
    full_text = f"""{SYSTEM_PROMPT}

{user_text}

{assistant_text}"""

    return {
        "type": agent_type,
        "task_type": sample.get("task_type", ""),
        "source_label": sample.get("label", ""),
        "related_diseases": sample.get("related_diseases", ""),
        "system": SYSTEM_PROMPT,
        "user": user_text,
        "assistant": assistant_text,
        "text": full_text
    }


def main():
    random.seed(42)

    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    direct_pool = []
    tool_pool = []
    error_pool = []

    for sample in data:
        task_type = sample.get("task_type", "")

        if task_type == "direct_answer":
            direct_pool.append(wrap_sample(sample, "direct_answer", build_direct_answer(sample)))

        elif task_type == "retrieval_needed":
            tool_pool.append(wrap_sample(sample, "tool_call", build_tool_call(sample)))

        elif task_type == "calculation_needed":
            # 能算则归入工具调用，不能算也先归到工具调用池，保持实验比例
            tool_pool.append(wrap_sample(sample, "tool_call", build_tool_call(sample)))

        elif task_type == "error_recovery_candidate":
            error_pool.append(wrap_sample(sample, "error_recovery", build_error_recovery(sample)))

        else:
            direct_pool.append(wrap_sample(sample, "direct_answer", build_direct_answer(sample)))

    # 目标比例：direct 30%, tool 50%, error 20%
    total_target = min(len(data), 200)
    target_direct = int(total_target * 0.3)
    target_tool = int(total_target * 0.5)
    target_error = total_target - target_direct - target_tool

    random.shuffle(direct_pool)
    random.shuffle(tool_pool)
    random.shuffle(error_pool)

    selected = []

    selected.extend(direct_pool[:target_direct])
    selected.extend(tool_pool[:target_tool])
    selected.extend(error_pool[:target_error])

    # 如果某类不够，用其他池补齐
    remaining_needed = total_target - len(selected)
    if remaining_needed > 0:
        leftovers = (
            direct_pool[target_direct:] +
            tool_pool[target_tool:] +
            error_pool[target_error:]
        )
        random.shuffle(leftovers)
        selected.extend(leftovers[:remaining_needed])

    random.shuffle(selected)

    OUTPUT_JSON_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(selected, f, ensure_ascii=False, indent=2)

    with open(OUTPUT_JSONL_PATH, "w", encoding="utf-8") as f:
        for item in selected:
            f.write(json.dumps({"text": item["text"]}, ensure_ascii=False) + "\n")

    stats = {
        "total_samples": len(selected),
        "type_distribution": dict(Counter(item["type"] for item in selected)),
        "task_type_distribution": dict(Counter(item["task_type"] for item in selected)),
        "source_label_distribution": dict(Counter(item["source_label"] for item in selected))
    }

    with open(OUTPUT_STATS_PATH, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)

    print(f"已生成 Agent 训练数据 JSON:  {OUTPUT_JSON_PATH}")
    print(f"已生成 Agent 训练数据 JSONL: {OUTPUT_JSONL_PATH}")
    print(f"已生成统计信息:            {OUTPUT_STATS_PATH}")
    print(f"\n总样本数: {len(selected)}")
    print("样本类型分布:")
    for k, v in stats["type_distribution"].items():
        print(f"  {k}: {v}")

    if selected:
        print("\n第一条样本预览:\n")
        print(selected[0]["text"])


if __name__ == "__main__":
    main()
