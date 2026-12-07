"""Hand-written UTF-8-byte-accurate S-expression lexer for `curdl`."""

from __future__ import annotations

from dataclasses import dataclass

from alphacheese_py.curdl.errors import CurdlSyntaxError, SourceSpan

_WHITESPACE = frozenset({" ", "\t", "\r", "\n"})
_DELIMITERS = frozenset({"(", ")", "[", "]"})
_BOUNDARY = _WHITESPACE | _DELIMITERS | frozenset({";", '"'})

_KW_FIRST = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
)
_KW_CONT = _KW_FIRST | frozenset("./+-")

_UNIT_FIRST = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz%/")
_UNIT_CONT = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_/%^.-"
)

_SYM_FIRST = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_/?!*+<=>-"
)
_SYM_CONT = _SYM_FIRST | frozenset("0123456789.")

_STRING_ESCAPES = {
    '"': '"',
    "\\": "\\",
    "n": "\n",
    "t": "\t",
    "r": "\r",
}


@dataclass(frozen=True)
class Token:
    kind: str  # LPAREN, RPAREN, LBRACK, RBRACK, STRING, KEYWORD, BOOL, NUMBER, QUANTITY, SYMBOL
    value: object
    raw: str
    span: SourceSpan
    unit: str | None = None
    is_int: bool = False


class _Cursor:
    """Tracks character index, 1-based line/col, and 0-based UTF-8 byte offset."""

    def __init__(self, source: str, file: str) -> None:
        self.source = source
        self.file = file
        self.n = len(source)
        self.idx = 0
        self.line = 1
        self.col = 1
        self.byte_offset = 0

    def at_eof(self) -> bool:
        return self.idx >= self.n

    def peek(self, offset: int = 0) -> str:
        pos = self.idx + offset
        if pos >= self.n:
            return ""
        return self.source[pos]

    def advance(self) -> str:
        ch = self.source[self.idx]
        self.idx += 1
        self.byte_offset += len(ch.encode("utf-8"))
        if ch == "\n":
            self.line += 1
            self.col = 1
        else:
            self.col += 1
        return ch

    def mark(self) -> tuple[int, int, int, int]:
        return (self.idx, self.line, self.col, self.byte_offset)

    def span_from(self, start: tuple[int, int, int, int]) -> SourceSpan:
        _, s_line, s_col, s_byte = start
        return SourceSpan(
            file=self.file,
            line=s_line,
            col=s_col,
            start_byte=s_byte,
            end_byte=self.byte_offset,
        )


def _is_ascii_digit(ch: str) -> bool:
    return "0" <= ch <= "9"


def _lex_string(cur: _Cursor) -> Token:
    start = cur.mark()
    cur.advance()  # opening '"'
    chars: list[str] = []
    while not cur.at_eof():
        ch = cur.advance()
        if ch == '"':
            raw = cur.source[start[0] : cur.idx]
            return Token(
                kind="STRING",
                value="".join(chars),
                raw=raw,
                span=cur.span_from(start),
            )
        if ch == "\\":
            if cur.at_eof():
                break
            esc = cur.advance()
            mapped = _STRING_ESCAPES.get(esc)
            if mapped is None:
                # Point at the invalid escape or opening span
                raise CurdlSyntaxError(
                    f"Invalid escape sequence '\\{esc}' in string literal",
                    cur.span_from(start),
                )
            chars.append(mapped)
        else:
            chars.append(ch)
    # Unterminated string -> exact opening '"' span (length 1 byte)
    open_span = SourceSpan(
        file=cur.file,
        line=start[1],
        col=start[2],
        start_byte=start[3],
        end_byte=start[3] + 1,
    )
    raise CurdlSyntaxError("Unterminated string literal", open_span)


def _lex_keyword(cur: _Cursor) -> Token:
    start = cur.mark()
    cur.advance()  # ':'
    nxt = cur.peek()
    if nxt == "" or nxt not in _KW_FIRST:
        if nxt != "" and nxt not in _BOUNDARY:
            cur.advance()
        raise CurdlSyntaxError(
            "Invalid keyword literal (expected [A-Za-z0-9_] after ':')",
            cur.span_from(start),
        )
    name_chars: list[str] = []
    while not cur.at_eof() and cur.peek() in _KW_CONT:
        name_chars.append(cur.advance())
    raw = cur.source[start[0] : cur.idx]
    return Token(
        kind="KEYWORD",
        value="".join(name_chars),
        raw=raw,
        span=cur.span_from(start),
    )


def _lex_hash(cur: _Cursor) -> Token:
    start = cur.mark()
    cur.advance()  # '#'
    while not cur.at_eof() and cur.peek() in _SYM_CONT:
        cur.advance()
    raw = cur.source[start[0] : cur.idx]
    span = cur.span_from(start)
    if raw == "#t":
        return Token(kind="BOOL", value=True, raw=raw, span=span)
    if raw == "#f":
        return Token(kind="BOOL", value=False, raw=raw, span=span)
    raise CurdlSyntaxError(f"Invalid '#' literal: {raw!r}", span)


def _lex_number_or_quantity(cur: _Cursor) -> Token:
    start = cur.mark()
    if cur.peek() in ("+", "-"):
        cur.advance()

    while not cur.at_eof() and _is_ascii_digit(cur.peek()):
        cur.advance()

    has_dot = False
    if cur.peek() == ".":
        has_dot = True
        cur.advance()
        if not _is_ascii_digit(cur.peek()):
            raise CurdlSyntaxError(
                "Invalid numeric literal: trailing '.' without digits",
                cur.span_from(start),
            )
        while not cur.at_eof() and _is_ascii_digit(cur.peek()):
            cur.advance()

    has_exp = False
    if cur.peek() in ("e", "E"):
        look_1 = cur.peek(1)
        look_2 = cur.peek(2)
        if _is_ascii_digit(look_1) or (look_1 in ("+", "-") and _is_ascii_digit(look_2)):
            has_exp = True
            cur.advance()  # e/E
            if cur.peek() in ("+", "-"):
                cur.advance()
            while not cur.at_eof() and _is_ascii_digit(cur.peek()):
                cur.advance()

    num_raw = cur.source[start[0] : cur.idx]
    try:
        num_val = float(num_raw)
    except ValueError as exc:
        raise CurdlSyntaxError(
            f"Invalid numeric literal {num_raw!r}", cur.span_from(start)
        ) from exc

    # Optional attached unit suffix (zero whitespace)
    unit: str | None = None
    if not cur.at_eof() and cur.peek() not in _BOUNDARY:
        if cur.peek() in _UNIT_FIRST:
            unit_chars: list[str] = [cur.advance()]
            while not cur.at_eof() and cur.peek() in _UNIT_CONT:
                unit_chars.append(cur.advance())
            unit = "".join(unit_chars)

    raw = cur.source[start[0] : cur.idx]
    span = cur.span_from(start)
    if unit is None:
        return Token(
            kind="NUMBER",
            value=num_val,
            raw=raw,
            span=span,
            unit=None,
            is_int=(not has_dot and not has_exp),
        )
    return Token(
        kind="QUANTITY",
        value=num_val,
        raw=raw,
        span=span,
        unit=unit,
        is_int=False,
    )


def _lex_symbol(cur: _Cursor) -> Token:
    start = cur.mark()
    cur.advance()
    while not cur.at_eof() and cur.peek() in _SYM_CONT:
        cur.advance()
    raw = cur.source[start[0] : cur.idx]
    span = cur.span_from(start)
    if raw == "true":
        return Token(kind="BOOL", value=True, raw=raw, span=span)
    if raw == "false":
        return Token(kind="BOOL", value=False, raw=raw, span=span)
    return Token(kind="SYMBOL", value=raw, raw=raw, span=span)


def tokenize(source: str, file: str = "<input>") -> list[Token]:
    """Tokenize `source` into a list of span-annotated `Token`s."""
    cur = _Cursor(source, file)
    tokens: list[Token] = []

    while not cur.at_eof():
        ch = cur.peek()
        if ch in _WHITESPACE:
            cur.advance()
            continue
        if ch == ";":
            while not cur.at_eof() and cur.peek() != "\n":
                cur.advance()
            continue
        if ch == "(":
            start = cur.mark()
            cur.advance()
            tokens.append(Token(kind="LPAREN", value="(", raw="(", span=cur.span_from(start)))
            continue
        if ch == ")":
            start = cur.mark()
            cur.advance()
            tokens.append(Token(kind="RPAREN", value=")", raw=")", span=cur.span_from(start)))
            continue
        if ch == "[":
            start = cur.mark()
            cur.advance()
            tokens.append(Token(kind="LBRACK", value="[", raw="[", span=cur.span_from(start)))
            continue
        if ch == "]":
            start = cur.mark()
            cur.advance()
            tokens.append(Token(kind="RBRACK", value="]", raw="]", span=cur.span_from(start)))
            continue
        if ch == '"':
            tokens.append(_lex_string(cur))
            continue
        if ch == ":":
            tokens.append(_lex_keyword(cur))
            continue
        if ch == "#":
            tokens.append(_lex_hash(cur))
            continue
        if _is_ascii_digit(ch) or (ch in ("+", "-") and _is_ascii_digit(cur.peek(1))):
            tokens.append(_lex_number_or_quantity(cur))
            continue
        if ch in _SYM_FIRST:
            tokens.append(_lex_symbol(cur))
            continue

        start = cur.mark()
        bad = cur.advance()
        raise CurdlSyntaxError(f"Unexpected character {bad!r}", cur.span_from(start))

    return tokens
