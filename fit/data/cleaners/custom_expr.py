"""Safe researcher regex and restricted-AST / Polars expression filter plugins."""

from __future__ import annotations

import ast
from dataclasses import replace
from typing import Any, Literal

import polars as pl
import regex
from pydantic import Field, model_validator

from fit.core.registry import StrictParams
from fit.data.cleaners.base import CleanerPlugin, count_script_chars
from fit.data.records import Document

_MAX_EXPR_LEN = 1000
_MAX_AST_NODES = 128
_MAX_AST_DEPTH = 16
_MAX_PATTERN_LEN = 2000

ALLOWED_EXPR_VARS: frozenset[str] = frozenset(
    {
        "char_len",
        "byte_len",
        "word_count",
        "line_count",
        "thai_ratio",
        "latin_ratio",
        "digit_ratio",
        "whitespace_ratio",
        "symbol_ratio",
        "upper_ratio",
        "non_ascii_ratio",
        "source",
        "lang",
        "confidence",
        "text",
    }
)

ALLOWED_EXPR_FUNCS: frozenset[str] = frozenset(
    {
        "contains",
        "icontains",
        "startswith",
        "endswith",
        "count",
        "regex_match",
        "regex_count",
        "len",
        "min",
        "max",
        "abs",
    }
)

_ALLOWED_BINOPS = (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
_ALLOWED_UNARYOPS = (ast.Not, ast.UAdd, ast.USub)
_ALLOWED_BOOLOPS = (ast.And, ast.Or)
_ALLOWED_CMPOPS = (ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.In, ast.NotIn)


class UnsafeExpressionError(ValueError):
    """Raised when a user expression violates the safe AST allowlist."""


def _validate_ast(tree: ast.AST) -> None:
    node_count = 0

    def _walk(node: ast.AST, depth: int) -> None:
        nonlocal node_count
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise UnsafeExpressionError(
                f"Expression exceeds maximum AST node limit ({_MAX_AST_NODES})"
            )
        if depth > _MAX_AST_DEPTH:
            raise UnsafeExpressionError(
                f"Expression exceeds maximum nesting depth ({_MAX_AST_DEPTH})"
            )

        if isinstance(node, ast.Expression):
            _walk(node.body, depth + 1)
        elif isinstance(node, ast.BoolOp):
            if not isinstance(node.op, _ALLOWED_BOOLOPS):
                raise UnsafeExpressionError(
                    f"Disallowed boolean operator: {type(node.op).__name__}"
                )
            for val in node.values:
                _walk(val, depth + 1)
        elif isinstance(node, ast.UnaryOp):
            if not isinstance(node.op, _ALLOWED_UNARYOPS):
                raise UnsafeExpressionError(f"Disallowed unary operator: {type(node.op).__name__}")
            _walk(node.operand, depth + 1)
        elif isinstance(node, ast.BinOp):
            if not isinstance(node.op, _ALLOWED_BINOPS):
                raise UnsafeExpressionError(f"Disallowed binary operator: {type(node.op).__name__}")
            _walk(node.left, depth + 1)
            _walk(node.right, depth + 1)
        elif isinstance(node, ast.Compare):
            _walk(node.left, depth + 1)
            for op in node.ops:
                if not isinstance(op, _ALLOWED_CMPOPS):
                    raise UnsafeExpressionError(
                        f"Disallowed comparison operator: {type(op).__name__}"
                    )
            for comp in node.comparators:
                _walk(comp, depth + 1)
        elif isinstance(node, ast.Constant):
            if not isinstance(node.value, (int, float, str, bool, type(None))):
                raise UnsafeExpressionError(
                    f"Disallowed constant type: {type(node.value).__name__}"
                )
        elif isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            for elt in node.elts:
                _walk(elt, depth + 1)
        elif isinstance(node, ast.Name):
            if node.id not in ALLOWED_EXPR_VARS:
                raise UnsafeExpressionError(
                    f"Unknown or disallowed identifier {node.id!r}. "
                    f"Allowed variables: {sorted(ALLOWED_EXPR_VARS)}"
                )
        elif isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name):
                raise UnsafeExpressionError("Attribute calls and indirect calls are not allowed")
            if node.func.id not in ALLOWED_EXPR_FUNCS:
                raise UnsafeExpressionError(
                    f"Disallowed function {node.func.id!r}. "
                    f"Allowed functions: {sorted(ALLOWED_EXPR_FUNCS)}"
                )
            if node.keywords:
                raise UnsafeExpressionError(
                    "Keyword arguments are not allowed in filter expressions"
                )
            for arg in node.args:
                _walk(arg, depth + 1)
        else:
            raise UnsafeExpressionError(f"Disallowed syntax node: {type(node).__name__}")

    _walk(tree, 0)


def parse_safe_expression(expr: str) -> ast.Expression:
    """Parse and strictly validate a researcher filter expression AST."""
    if not expr or not expr.strip():
        raise UnsafeExpressionError("Expression must be a non-empty string")
    if len(expr) > _MAX_EXPR_LEN:
        raise UnsafeExpressionError(f"Expression exceeds maximum length of {_MAX_EXPR_LEN} chars")
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError as exc:
        raise UnsafeExpressionError(f"Invalid expression syntax: {exc}") from None
    _validate_ast(tree)
    return tree


def _doc_features(doc: Document) -> dict[str, Any]:
    text = doc.text
    counts = count_script_chars(text)
    total = counts["total"]
    non_ws = counts["non_whitespace"]
    denom = non_ws or 1
    upper_count = sum(1 for ch in text if ch.isupper())
    non_ascii_count = sum(1 for ch in text if ord(ch) > 127)
    return {
        "char_len": total,
        "byte_len": len(text.encode("utf-8")),
        "word_count": len(text.split()),
        "line_count": len(text.splitlines()) if text else 0,
        "thai_ratio": counts["thai"] / denom if non_ws else 0.0,
        "latin_ratio": counts["latin"] / denom if non_ws else 0.0,
        "digit_ratio": counts["digit"] / denom if non_ws else 0.0,
        "whitespace_ratio": counts["whitespace"] / total if total else 0.0,
        "symbol_ratio": counts["other"] / denom if non_ws else 0.0,
        "upper_ratio": upper_count / denom if non_ws else 0.0,
        "non_ascii_ratio": non_ascii_count / denom if non_ws else 0.0,
        "source": doc.source,
        "lang": doc.lang,
        "confidence": doc.confidence,
        "text": text,
    }


class SafeExpressionEvaluator:
    """Deterministic, zero-eval interpreter for validated researcher filter ASTs."""

    def __init__(self, expr: str, *, timeout_s: float = 0.05) -> None:
        self.expr_str = expr
        self.timeout_s = timeout_s
        self._tree = parse_safe_expression(expr)
        self._regex_cache: dict[str, regex.Pattern[str]] = {}

    def _compile_cached(self, pattern: str) -> regex.Pattern[str]:
        if len(pattern) > _MAX_PATTERN_LEN:
            raise ValueError(f"Regex pattern exceeds max length {_MAX_PATTERN_LEN}")
        compiled = self._regex_cache.get(pattern)
        if compiled is None:
            compiled = regex.compile(pattern)
            if len(self._regex_cache) >= 64:
                self._regex_cache.pop(next(iter(self._regex_cache)))
            self._regex_cache[pattern] = compiled
        return compiled

    def evaluate(self, doc: Document) -> bool:
        env = _doc_features(doc)
        text = doc.text
        lowered_text = text.lower()

        def _call(name: str, args: list[Any]) -> Any:
            if name == "contains":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("contains(sub) expects 1 string argument")
                return args[0] in text
            if name == "icontains":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("icontains(sub) expects 1 string argument")
                return args[0].lower() in lowered_text
            if name == "startswith":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("startswith(prefix) expects 1 string argument")
                return text.startswith(args[0])
            if name == "endswith":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("endswith(suffix) expects 1 string argument")
                return text.endswith(args[0])
            if name == "count":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("count(sub) expects 1 string argument")
                return text.count(args[0])
            if name == "regex_match":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("regex_match(pattern) expects 1 string argument")
                pat = self._compile_cached(args[0])
                return pat.search(text, timeout=self.timeout_s) is not None
            if name == "regex_count":
                if len(args) != 1 or not isinstance(args[0], str):
                    raise ValueError("regex_count(pattern) expects 1 string argument")
                pat = self._compile_cached(args[0])
                return len(pat.findall(text, timeout=self.timeout_s))
            if name == "len":
                if len(args) != 1:
                    raise ValueError("len(x) expects 1 argument")
                return len(args[0])
            if name == "abs":
                if len(args) != 1:
                    raise ValueError("abs(x) expects 1 argument")
                return abs(args[0])
            if name == "min":
                return min(*args)
            if name == "max":
                return max(*args)
            raise UnsafeExpressionError(f"Unsupported function: {name}")

        def _eval(node: ast.AST) -> Any:
            if isinstance(node, ast.Expression):
                return _eval(node.body)
            if isinstance(node, ast.Constant):
                return node.value
            if isinstance(node, ast.Name):
                return env[node.id]
            if isinstance(node, ast.List):
                return [_eval(e) for e in node.elts]
            if isinstance(node, ast.Tuple):
                return tuple(_eval(e) for e in node.elts)
            if isinstance(node, ast.Set):
                return {_eval(e) for e in node.elts}
            if isinstance(node, ast.UnaryOp):
                val = _eval(node.operand)
                if isinstance(node.op, ast.Not):
                    return not val
                if isinstance(node.op, ast.UAdd):
                    return +val
                if isinstance(node.op, ast.USub):
                    return -val
            if isinstance(node, ast.BoolOp):
                if isinstance(node.op, ast.And):
                    result = True
                    for v in node.values:
                        result = _eval(v)
                        if not result:
                            return False
                    return bool(result)
                if isinstance(node.op, ast.Or):
                    for v in node.values:
                        result = _eval(v)
                        if result:
                            return True
                    return False
            if isinstance(node, ast.BinOp):
                left = _eval(node.left)
                right = _eval(node.right)
                if not isinstance(left, (int, float)) or not isinstance(right, (int, float)):
                    raise UnsafeExpressionError("Arithmetic requires numeric operands")
                if isinstance(node.op, ast.Add):
                    return left + right
                if isinstance(node.op, ast.Sub):
                    return left - right
                if isinstance(node.op, ast.Mult):
                    return left * right
                if isinstance(node.op, ast.Div):
                    return left / right if right != 0 else 0.0
                if isinstance(node.op, ast.FloorDiv):
                    return left // right if right != 0 else 0
                if isinstance(node.op, ast.Mod):
                    return left % right if right != 0 else 0
            if isinstance(node, ast.Compare):
                left = _eval(node.left)
                for op, comp_node in zip(node.ops, node.comparators, strict=True):
                    right = _eval(comp_node)
                    ok = (
                        (left == right)
                        if isinstance(op, ast.Eq)
                        else (left != right)
                        if isinstance(op, ast.NotEq)
                        else (left < right)
                        if isinstance(op, ast.Lt)
                        else (left <= right)
                        if isinstance(op, ast.LtE)
                        else (left > right)
                        if isinstance(op, ast.Gt)
                        else (left >= right)
                        if isinstance(op, ast.GtE)
                        else (left in right)
                        if isinstance(op, ast.In)
                        else (left not in right)
                    )
                    if not ok:
                        return False
                    left = right
                return True
            if isinstance(node, ast.Call):
                assert isinstance(node.func, ast.Name)
                args = [_eval(a) for a in node.args]
                return _call(node.func.id, args)
            raise UnsafeExpressionError(f"Unexpected AST node: {type(node).__name__}")

        return bool(_eval(self._tree))


def compile_to_polars_expr(expr: str, *, text_column: str = "text") -> pl.Expr:
    """Compile a validated safe expression subset into a Polars predicate expression.

    Supports ``char_len``, ``byte_len``, ``text``, ``contains(s)``, ``icontains(s)``,
    ``startswith(s)``, ``endswith(s)``, ``regex_match(p)``, comparisons, and boolean ops.
    """
    tree = parse_safe_expression(expr)
    text_col = pl.col(text_column).cast(pl.String)

    def _to_pl(node: ast.AST) -> pl.Expr:
        if isinstance(node, ast.Expression):
            return _to_pl(node.body)
        if isinstance(node, ast.Constant):
            return pl.lit(node.value)
        if isinstance(node, ast.Name):
            if node.id == "char_len":
                return text_col.str.len_chars()
            if node.id == "byte_len":
                return text_col.str.len_bytes()
            if node.id == "text":
                return text_col
            raise UnsafeExpressionError(
                f"Variable {node.id!r} is not directly supported in Polars pushdown compilation"
            )
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            return ~_to_pl(node.operand)
        if isinstance(node, ast.BoolOp):
            parts = [_to_pl(v) for v in node.values]
            acc = parts[0]
            for part in parts[1:]:
                acc = (acc & part) if isinstance(node.op, ast.And) else (acc | part)
            return acc
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            left = _to_pl(node.left)
            right = _to_pl(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return left == right
            if isinstance(op, ast.NotEq):
                return left != right
            if isinstance(op, ast.Lt):
                return left < right
            if isinstance(op, ast.LtE):
                return left <= right
            if isinstance(op, ast.Gt):
                return left > right
            if isinstance(op, ast.GtE):
                return left >= right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fname = node.func.id
            if (
                len(node.args) == 1
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            ):
                arg = node.args[0].value
                if fname == "contains":
                    return text_col.str.contains(arg, literal=True)
                if fname == "icontains":
                    return text_col.str.to_lowercase().str.contains(arg.lower(), literal=True)
                if fname == "startswith":
                    return text_col.str.starts_with(arg)
                if fname == "endswith":
                    return text_col.str.ends_with(arg)
                if fname == "regex_match":
                    return text_col.str.contains(arg, literal=False)
        raise UnsafeExpressionError(
            f"Expression node {type(node).__name__} cannot be compiled to Polars pushdown"
        )

    return _to_pl(tree)


class CustomRegexFilterParams(StrictParams):
    pattern: str | None = Field(
        default=None,
        description="Regex pattern (evaluated with ReDoS timeout protection).",
    )
    mode: Literal["drop_if_match", "keep_if_match", "replace"] = Field(
        default="drop_if_match",
        description="Action to take for regex pattern matches.",
    )
    replacement: str = Field(
        default="",
        description="Replacement string used when mode='replace'.",
    )
    ignore_case: bool = Field(default=False, description="Enable case-insensitive regex matching.")
    multiline: bool = Field(default=False, description="Enable multiline ^/$ anchors.")
    dotall: bool = Field(default=False, description="Allow '.' to match newlines.")
    timeout_s: float = Field(
        default=0.05,
        gt=0.0,
        le=5.0,
        description="Per-document regex execution timeout in seconds (ReDoS guard).",
    )
    expr: str | None = Field(
        default=None,
        description="Optional safe boolean filter expression (restricted AST, no eval).",
    )
    expr_action: Literal["keep_if_true", "drop_if_true"] = Field(
        default="keep_if_true",
        description="Whether documents satisfying 'expr' are kept or dropped.",
    )

    @model_validator(mode="after")
    def _validate_inputs(self) -> CustomRegexFilterParams:
        if self.pattern is None and self.expr is None:
            raise ValueError("custom_regex_filter requires at least one of 'pattern' or 'expr'")
        if self.pattern is not None:
            if len(self.pattern) > _MAX_PATTERN_LEN:
                raise ValueError(f"Regex pattern exceeds maximum length ({_MAX_PATTERN_LEN})")
            flags = 0
            if self.ignore_case:
                flags |= regex.IGNORECASE
            if self.multiline:
                flags |= regex.MULTILINE
            if self.dotall:
                flags |= regex.DOTALL
            try:
                regex.compile(self.pattern, flags)
            except regex.error as exc:
                raise ValueError(f"Invalid regex pattern: {exc}") from None
        if self.expr is not None:
            parse_safe_expression(self.expr)
        return self


class CustomRegexFilter(CleanerPlugin):
    name = "custom_regex_filter"

    def __init__(
        self,
        *,
        pattern: str | None = None,
        mode: Literal["drop_if_match", "keep_if_match", "replace"] = "drop_if_match",
        replacement: str = "",
        ignore_case: bool = False,
        multiline: bool = False,
        dotall: bool = False,
        timeout_s: float = 0.05,
        expr: str | None = None,
        expr_action: Literal["keep_if_true", "drop_if_true"] = "keep_if_true",
    ) -> None:
        self.mode = mode
        self.replacement = replacement
        self.timeout_s = timeout_s
        self.expr_action = expr_action
        self._timeouts = 0
        self._replacements = 0

        flags = 0
        if ignore_case:
            flags |= regex.IGNORECASE
        if multiline:
            flags |= regex.MULTILINE
        if dotall:
            flags |= regex.DOTALL

        self._compiled = regex.compile(pattern, flags) if pattern is not None else None
        self._evaluator = (
            SafeExpressionEvaluator(expr, timeout_s=timeout_s) if expr is not None else None
        )

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        current = doc
        if self._compiled is not None:
            try:
                if self.mode == "drop_if_match":
                    if self._compiled.search(current.text, timeout=self.timeout_s) is not None:
                        return None, "regex_matched"
                elif self.mode == "keep_if_match":
                    if self._compiled.search(current.text, timeout=self.timeout_s) is None:
                        return None, "regex_not_matched"
                elif self.mode == "replace":
                    new_text, count = self._compiled.subn(
                        self.replacement, current.text, timeout=self.timeout_s
                    )
                    if count > 0:
                        self._replacements += count
                        current = replace(current, text=new_text)
            except TimeoutError:
                self._timeouts += 1
                return None, "regex_timeout"

        if self._evaluator is not None:
            try:
                matched = self._evaluator.evaluate(current)
            except TimeoutError:
                self._timeouts += 1
                return None, "expr_regex_timeout"
            if self.expr_action == "keep_if_true" and not matched:
                return None, "expr_false"
            if self.expr_action == "drop_if_true" and matched:
                return None, "expr_matched_drop"

        return current, None

    def stats(self) -> dict[str, int]:
        return {
            "regex_timeouts": self._timeouts,
            "regex_replacements": self._replacements,
        }


class CustomExprFilterParams(StrictParams):
    expr: str = Field(
        description="Safe boolean filter expression evaluated via strict AST allowlist (no eval).",
    )
    action: Literal["keep_if_true", "drop_if_true"] = Field(
        default="keep_if_true",
        description="Whether documents satisfying 'expr' are kept or dropped.",
    )
    timeout_s: float = Field(
        default=0.05,
        gt=0.0,
        le=5.0,
        description="Timeout in seconds for any regex_match/regex_count calls inside expr.",
    )

    @model_validator(mode="after")
    def _validate_expr(self) -> CustomExprFilterParams:
        parse_safe_expression(self.expr)
        return self


class CustomExprFilter(CleanerPlugin):
    name = "custom_expr_filter"

    def __init__(
        self,
        *,
        expr: str,
        action: Literal["keep_if_true", "drop_if_true"] = "keep_if_true",
        timeout_s: float = 0.05,
    ) -> None:
        self.action = action
        self._evaluator = SafeExpressionEvaluator(expr, timeout_s=timeout_s)
        self._timeouts = 0

    def process(self, doc: Document) -> Document | None:
        return self.process_with_reason(doc)[0]

    def process_with_reason(self, doc: Document) -> tuple[Document | None, str | None]:
        try:
            matched = self._evaluator.evaluate(doc)
        except TimeoutError:
            self._timeouts += 1
            return None, "expr_regex_timeout"
        if self.action == "keep_if_true" and not matched:
            return None, "expr_false"
        if self.action == "drop_if_true" and matched:
            return None, "expr_matched_drop"
        return doc, None

    def stats(self) -> dict[str, int]:
        return {"regex_timeouts": self._timeouts}
