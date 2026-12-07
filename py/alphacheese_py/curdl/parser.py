"""Span-aware S-expression parser for `curdl`."""

from __future__ import annotations

from alphacheese_py.curdl.ast import (
    BoolNode,
    ExprNode,
    KeywordNode,
    ListNode,
    NumberNode,
    QuantityNode,
    StringNode,
    SymbolNode,
    VecNode,
)
from alphacheese_py.curdl.errors import CurdlSyntaxError, SourceSpan
from alphacheese_py.curdl.lexer import Token, tokenize


def _merge_spans(start: SourceSpan, end: SourceSpan) -> SourceSpan:
    return SourceSpan(
        file=start.file,
        line=start.line,
        col=start.col,
        start_byte=start.start_byte,
        end_byte=end.end_byte,
    )


def parse_tokens(tokens: list[Token]) -> list[ExprNode]:
    """Parse a token stream into top-level `curdl` AST expressions."""
    stack: list[tuple[str, SourceSpan, list[ExprNode]]] = []
    roots: list[ExprNode] = []

    def _emit(node: ExprNode) -> None:
        if stack:
            stack[-1][2].append(node)
        else:
            roots.append(node)

    for tok in tokens:
        if tok.kind == "LPAREN":
            stack.append((")", tok.span, []))
        elif tok.kind == "LBRACK":
            stack.append(("]", tok.span, []))
        elif tok.kind in ("RPAREN", "RBRACK"):
            expected = ")" if tok.kind == "RPAREN" else "]"
            if not stack:
                raise CurdlSyntaxError(
                    f"Unexpected closing delimiter '{expected}'",
                    tok.span,
                )
            want_close, open_span, items = stack.pop()
            if expected != want_close:
                raise CurdlSyntaxError(
                    f"Mismatched delimiter: expected '{want_close}', got '{expected}'",
                    tok.span,
                )
            full_span = _merge_spans(open_span, tok.span)
            node: ExprNode = (
                ListNode(items=tuple(items), span=full_span)
                if want_close == ")"
                else VecNode(items=tuple(items), span=full_span)
            )
            _emit(node)
        elif tok.kind == "SYMBOL":
            _emit(SymbolNode(name=str(tok.value), span=tok.span))
        elif tok.kind == "KEYWORD":
            _emit(KeywordNode(name=str(tok.value), span=tok.span))
        elif tok.kind == "STRING":
            _emit(StringNode(value=str(tok.value), span=tok.span))
        elif tok.kind == "BOOL":
            _emit(BoolNode(value=bool(tok.value), span=tok.span))
        elif tok.kind == "NUMBER":
            _emit(
                NumberNode(
                    value=float(tok.value),  # type: ignore[arg-type]
                    is_int=tok.is_int,
                    raw=tok.raw,
                    span=tok.span,
                )
            )
        elif tok.kind == "QUANTITY":
            assert tok.unit is not None
            _emit(
                QuantityNode(
                    value=float(tok.value),  # type: ignore[arg-type]
                    unit=tok.unit,
                    raw=tok.raw,
                    span=tok.span,
                )
            )
        else:  # pragma: no cover - defensive
            raise CurdlSyntaxError(f"Unknown token kind {tok.kind!r}", tok.span)

    if stack:
        want_close, open_span, _ = stack[-1]
        opener = "(" if want_close == ")" else "["
        raise CurdlSyntaxError(
            f"Unclosed delimiter '{opener}' (expected '{want_close}' before EOF)",
            open_span,
        )

    return roots


def parse(source: str, file: str = "<input>") -> list[ExprNode]:
    """Lex and parse `source` into top-level AST expressions."""
    tokens = tokenize(source, file=file)
    return parse_tokens(tokens)
