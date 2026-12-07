"""Source spans and diagnostic exception hierarchy for the `curdl` compiler."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class SourceSpan:
    """Exact UTF-8 byte-offset and 1-based line/column source location."""

    file: str
    line: int  # 1-based
    col: int  # 1-based Unicode character column on line
    start_byte: int  # 0-based UTF-8 byte offset inclusive
    end_byte: int  # 0-based UTF-8 byte offset exclusive


class CurdlError(Exception):
    """Base exception for all `curdl` compiler, unit, security, and validation errors."""

    def __init__(self, message: str, span: SourceSpan | None = None) -> None:
        self.message = message
        self.span = span
        super().__init__(self.format())

    def format(self) -> str:
        if self.span is None:
            return f"error: {self.message}"
        return f"{self.span.file}:{self.span.line}:{self.span.col}: error: {self.message}"


class CurdlSyntaxError(CurdlError):
    """Lexer or parser syntax error."""


class CurdlUnitError(CurdlError):
    """Unknown unit suffix, dimension mismatch, or invalid physical range."""


class CurdlCycleError(CurdlError):
    """Cyclic `(use ...)` import or recursive/mutually-recursive definition."""


class CurdlSecurityError(CurdlError):
    """Untrusted `(culture ...)` origin, allowlist mismatch, or unsafe strain metadata."""


class CurdlValidationError(CurdlError):
    """Missing/invalid guards, duplicate bindings, or invalid domain invariants."""


class CurdlEvalError(CurdlError):
    """Unbound symbol, wrong arity, unknown keyword, or invalid sweep selector."""
