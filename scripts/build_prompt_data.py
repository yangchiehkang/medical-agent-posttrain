import json
import re
from pathlib import Path

INPUT_PATH = Path("data/processed/labeled_debug_200.json")
OUTPUT_PATH = Path("data/processed/prompt_debug_200_v2_refined.json")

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
    """
    从参考答案中提取一段较短内容，模拟更具体的知识库返回结果。
    注意：这仍然是近似构造，不是真实 KB 检索。
    """
    answer = clean_text(answer)
    if len(answer) <= max_len:
        return answer
    return answer[:max_len] + "..."


def build_retrieval_query(sample):
    """
    优先使用疾病名；没有则退回到用户问题前半段关键词。
    """
    disease = clean_text(sample.get("related_diseases", ""))
    user_query = clean_text(sample.get("input", ""))

    if disease:
        return f"{disease} 治疗 注意事项"

    short_query = user_query[:20]
    return f"{short_query} 医疗处理建议"


def try_extract_expression(user_query):
    """
    尝试从用户问题中提取简单可计算模式。
    这里只处理非常简单、低风险的数学结构，例如：
    - 一天3次，7天 -> 3 * 7
    - 每天2次，连续14天 -> 2 * 14

    如果提取失败，返回 None。
    """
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
    """
    只允许形如 '3 * 7' 的简单表达式。
    """
    if not expr:
        return None
    if not re.fullmatch(r"\d+\s*[\*\+\-\/]\s*\d+", expr):
        return None
    try:
        return str(eval(expr))
    except Exception:
        return None


def build_assistant(sample):
    task_type = sample.get("task_type", "direct_answer")
    user_query = clean_text(sample.get("input", ""))
    answer = clean_text(sample.get("output", ""))

    if task_type == "direct_answer":
        return f"""[Assistant]
Thought: 这是一个常见医疗问题，可以直接依据已有医学常识回答，无需调用工具。
Final Answer: {answer}"""

    elif task_type == "retrieval_needed":
        query = build_retrieval_query(sample)
        obs = make_observation_from_answer(answer, max_len=120)
        return f"""[Assistant]
Thought: 这是一个需要专业知识支持的问题，先从医疗知识库检索相关信息。
Action: retrieve_from_kb("{query}")
Observation: {obs}
Final Answer: {answer}"""

    elif task_type == "calculation_needed":
        expr = try_extract_expression(user_query)
        calc_result = safe_eval_expression(expr)

        if expr and calc_result:
            return f"""[Assistant]
Thought: 这个问题包含明确的频次与天数信息，先进行简单计算，再给出回答。
Action: calculator("{expr}")
Observation: {calc_result}
Final Answer: {answer}"""
        else:
            return f"""[Assistant]
Thought: 这个问题表面上涉及数值信息，但当前样本中缺少明确且适合自动计算的表达式，因此直接依据已有医学信息回答。
Final Answer: {answer}"""

    elif task_type == "error_recovery_candidate":
        first_query = clean_text(sample.get("related_diseases", ""))
        if not first_query:
            first_query = user_query[:12]

        second_query = build_retrieval_query(sample)
        obs = make_observation_from_answer(answer, max_len=120)

        return f"""[Assistant]
Thought: 先尝试根据核心疾病或症状检索相关医学信息。
Action: retrieve_from_kb("{first_query}")
Observation: 检索结果较少，缺乏足够具体的处理建议。
Thought: 上一步结果不足，需要调整检索词，补充治疗和注意事项等关键信息后重新查询。
Action: retrieve_from_kb("{second_query}")
Observation: {obs}
Final Answer: {answer}"""

    else:
        return f"""[Assistant]
Thought: 这是一个医疗问题，先直接给出回答。
Final Answer: {answer}"""


def main():
    with open(INPUT_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    prompt_data = []

    for item in data:
        user_text = f"[User]\n{clean_text(item['input'])}"
        assistant_text = build_assistant(item)

        full_text = f"""{SYSTEM_PROMPT}

{user_text}

{assistant_text}"""

        sample = {
            "system": SYSTEM_PROMPT,
            "user": user_text,
            "assistant": assistant_text,
            "text": full_text,
            "task_type": item.get("task_type", ""),
            "source_label": item.get("label", ""),
            "related_diseases": item.get("related_diseases", "")
        }
        prompt_data.append(sample)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(prompt_data, f, ensure_ascii=False, indent=2)

    print(f"已生成统一 Prompt 数据: {OUTPUT_PATH}")
    print(f"样本数: {len(prompt_data)}")

    if prompt_data:
        print("\n第一条样本预览:\n")
        print(prompt_data[0]["system"])
        print(prompt_data[0]["user"])
        print(prompt_data[0]["assistant"])


if __name__ == "__main__":
    main()
