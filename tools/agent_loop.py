import re
from pathlib import Path

from tools.kb_retriever import retrieve_from_kb
from tools.calculator import calculator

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


def parse_action(text):
    """
    解析最后一个 Action: tool("arg")
    """
    pattern = r'Action:\s*([a-zA-Z_][a-zA-Z0-9_]*)\("(.+?)"\)'
    matches = re.findall(pattern, text, flags=re.DOTALL)
    if not matches:
        return None, None
    tool_name, arg = matches[-1]
    return tool_name, arg


def call_tool(tool_name, arg):
    if tool_name == "retrieve_from_kb":
        return retrieve_from_kb(arg, top_k=3)
    elif tool_name == "calculator":
        return calculator(arg)
    else:
        return f"Error: unknown tool {tool_name}"


def run_agent_loop(user_input, simulated_steps, max_steps=5):
    """
    simulated_steps: 一个列表，模拟每轮模型输出。
    目的是先调通 agent loop，而不是先接大模型。
    """
    conversation = f"""{SYSTEM_PROMPT}

[User]
{user_input}
"""

    print("\n=== 初始上下文 ===")
    print(conversation)

    for step_id in range(min(max_steps, len(simulated_steps))):
        model_output = simulated_steps[step_id].strip()

        print(f"\n=== 第 {step_id + 1} 轮模型输出 ===")
        print(model_output)

        conversation += f"\n[Assistant]\n{model_output}\n"

        if "Final Answer:" in model_output:
            print("\n=== Agent 已结束 ===")
            break

        tool_name, arg = parse_action(model_output)
        if not tool_name:
            print("\n未检测到 Action，循环停止。")
            break

        obs = call_tool(tool_name, arg)

        print(f"\n=== 工具调用: {tool_name} ===")
        print(f"参数: {arg}")
        print("Observation:")
        print(obs)

        conversation += f"Observation: {obs}\n"

    print("\n=== 最终上下文 ===")
    print(conversation)
    return conversation


def demo_cases():
    print("\n==============================")
    print("Demo 1: 检索工具")
    print("==============================")
    run_agent_loop(
        user_input="前列腺炎常见的并发症有哪些？",
        simulated_steps=[
            'Thought: 我需要先检索相关医疗信息。\nAction: retrieve_from_kb("前列腺炎 并发症")',
            'Thought: 根据检索结果，我可以给出回答。\nFinal Answer: 前列腺炎可能伴随排尿不适、会阴部不适以及性功能相关症状等问题，具体情况需结合病情评估。'
        ]
    )

    print("\n==============================")
    print("Demo 2: 计算工具")
    print("==============================")
    run_agent_loop(
        user_input="一天3次，连续7天，一共多少次？",
        simulated_steps=[
            'Thought: 这个问题包含明确频次和天数，我先进行计算。\nAction: calculator("3 * 7")',
            'Thought: 已得到计算结果，可以直接回答。\nFinal Answer: 如果一天3次，连续7天，总共是21次。'
        ]
    )

    print("\n==============================")
    print("Demo 3: 错误恢复")
    print("==============================")
    run_agent_loop(
        user_input="布洛芬和阿莫西林能一起服用吗？",
        simulated_steps=[
            'Thought: 我先尝试计算用户问题。\nAction: calculator("布洛芬和阿莫西林能一起服用吗")',
            'Thought: 该问题并非数学计算，应改为知识检索。\nAction: retrieve_from_kb("布洛芬 阿莫西林 联合用药")',
            'Thought: 根据检索结果，我可以给出回答。\nFinal Answer: 是否可以同时使用需要结合具体病情、过敏史和医生建议判断，不应自行长期联用。'
        ]
    )


if __name__ == "__main__":
    demo_cases()
