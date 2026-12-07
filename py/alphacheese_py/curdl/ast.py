"""Immutable AST node definitions for `curdl` S-expressions."""

from __future__ import annotations

from dataclasses import dataclass

from alphacheese_py.curdl.errors import SourceSpan


@dataclass(frozen=True)
class SymbolNode:
    name: str
    span: SourceSpan


@dataclass(frozen=True)
class KeywordNode:
    """Keyword literal without leading `:` (e.g. `temp`, `schedule.rind-aging.temp`)."""

    name: str
    span: SourceSpan


@dataclass(frozen=True)
class StringNode:
    value: str
    span: SourceSpan


@dataclass(frozen=True)
class BoolNode:
    value: bool
    span: SourceSpan


@dataclass(frozen=True)
class NumberNode:
    value: float
    is_int: bool
    raw: str
    span: SourceSpan


@dataclass(frozen=True)
class QuantityNode:
    value: float
    unit: str
    raw: str
    span: SourceSpan


@dataclass(frozen=True)
class ListNode:
    items: tuple[ExprNode, ...]
    span: SourceSpan


@dataclass(frozen=True)
class VecNode:
    items: tuple[ExprNode, ...]
    span: SourceSpan


ExprNode = (
    SymbolNode
    | KeywordNode
    | StringNode
    | BoolNode
    | NumberNode
    | QuantityNode
    | ListNode
    | VecNode
)
