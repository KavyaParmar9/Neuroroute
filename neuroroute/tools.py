"""Deterministic tools the router can invoke instead of (or before) a model."""
from __future__ import annotations

import ast
import operator
import re

_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}

# "what is 17*23", "calculate (12+5)/3", "17 x 23 = ?"
# spoken / transcribed forms: "17 times 23", "100 divided by 4" -> operators (only between numbers)
_WORD_OPS = [(r"times|multiplied by", "*"), (r"divided by|over", "/"), (r"plus", "+"), (r"minus", "-")]
_EXPR = re.compile(r"^[\s\w,?:]*?([-+*/%^().\d\sx×÷]+?)[\s=?]*$", re.IGNORECASE)


def _eval(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval(node.left), _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("unsupported expression")


def extract_expression(text: str) -> str | None:
    """Return an arithmetic expression if the query is *purely* arithmetic, else None."""
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # thousands separators: "3,948" -> "3948"
    for words, op in _WORD_OPS:
        text = re.sub(rf"(?<=\d)\s+(?:{words})\s+(?=\d)", f" {op} ", text, flags=re.IGNORECASE)
    m = _EXPR.match(text.strip())
    if not m:
        return None
    expr = m.group(1).strip()
    if not re.search(r"\d", expr) or not re.search(r"[-+*/%^x×÷]", expr):
        return None
    expr = expr.replace("×", "*").replace("÷", "/").replace("^", "**")
    expr = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", expr).strip()
    if not re.fullmatch(r"[-(\d][-+*/%().\d\s]*", expr):   # leftover letters (e.g. "Box 3") -> not arithmetic
        return None
    return expr


def calculator(expr: str) -> str:
    value = _eval(ast.parse(expr, mode="eval").body)
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return str(round(value, 10) if isinstance(value, float) else value)
