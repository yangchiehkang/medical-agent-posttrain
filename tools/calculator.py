import ast
import operator
import re


ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


class SafeCalculator:
    def __init__(self):
        pass

    def normalize_expression(self, expression: str) -> str:
        expr = str(expression).strip().lower()

        replacements = {
            "×": "*",
            "÷": "/",
            "（": "(",
            "）": ")",
            "％": "%",
            "，": ",",
        }

        for old, new in replacements.items():
            expr = expr.replace(old, new)

        expr = expr.strip()

        # 处理百分比：50% -> (50/100)
        expr = re.sub(r"(\d+(?:\.\d+)?)%", r"(\1/100)", expr)

        # 处理简单单位换算
        unit_map = {
            "mg": 1,
            "g": 1000,
            "kg": 1000000,
            "ml": 1,
            "l": 1000,
        }

        # 例如 2g -> (2*1000)
        for unit, factor in unit_map.items():
            expr = re.sub(
                rf"(\d+(?:\.\d+)?)\s*{unit}\b",
                rf"(\1*{factor})",
                expr
            )

        return expr

    def eval_node(self, node):
        if isinstance(node, ast.Expression):
            return self.eval_node(node.body)

        if isinstance(node, ast.Num):
            return node.n

        if hasattr(ast, "Constant") and isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return node.value
            raise ValueError("只允许数字常量")

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in ALLOWED_OPERATORS:
                raise ValueError(f"不支持的运算符: {op_type}")
            left = self.eval_node(node.left)
            right = self.eval_node(node.right)
            return ALLOWED_OPERATORS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in ALLOWED_OPERATORS:
                raise ValueError(f"不支持的一元运算符: {op_type}")
            operand = self.eval_node(node.operand)
            return ALLOWED_OPERATORS[op_type](operand)

        raise ValueError("表达式包含不允许的结构")

    def calculate(self, expression: str) -> str:
        if not expression or not str(expression).strip():
            return "Error: empty expression"

        try:
            normalized = self.normalize_expression(expression)

            # 仅允许数字、运算符、空格、小数点、括号
            if not re.fullmatch(r"[0-9\.\+\-\*/\(\)\s]+", normalized):
                return "Error: invalid expression"

            tree = ast.parse(normalized, mode="eval")
            result = self.eval_node(tree)

            if isinstance(result, float):
                if result.is_integer():
                    result = int(result)

            return str(result)

        except ZeroDivisionError:
            return "Error: division by zero"
        except Exception:
            return "Error: invalid expression"


_calculator = SafeCalculator()


def calculator(expression: str) -> str:
    return _calculator.calculate(expression)


if __name__ == "__main__":
    tests = [
        "3 * 7",
        "2g + 500mg",
        "1L / 4",
        "50%",
        "2 × (3 + 4)",
        "__import__('os').system('dir')"
    ]

    for t in tests:
        print(f"{t} = {calculator(t)}")
