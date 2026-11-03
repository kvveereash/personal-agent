"""Arithmetic worked out by code (G0.5a): exact, the same every time, with the working shown and no model call.

A request that is plainly arithmetic ("what is 15% of 240?", "calculate 12 * (3 + 4)", a bare "2^10") is answered
here. The text is read with ast.parse and only numbers, + - * / // % ** and brackets are allowed; nothing is ever run
with eval(), exec() or compile(). Each number is an exact Fraction made from the digits the person typed, so
0.1 + 0.2 is 0.3. Anything that is not clearly arithmetic gets None and keeps its usual route (the model, the to-do
parser...). Word problems ("3 items at 4.50 plus tax") are not handled here (G0.5b).
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from decimal import Decimal, localcontext
from fractions import Fraction

MAX_CHARS = 200  # of the expression
MAX_REQUEST_CHARS = 1000  # a longer message is never read as a calculation
MAX_NODES = 60  # numbers and operators
MAX_BRACKETS = 20  # levels of brackets
MAX_DEPTH = 32  # levels of the parsed expression
MAX_EXPONENT = 1000  # size of a power's exponent, and of a number's e-notation exponent
MAX_BITS = 3322  # size of any numerator or denominator, on the way and at the end: about 1,000 digits
MAX_STEPS = 12  # working lines shown
SIGNIFICANT = 12  # digits shown for a value that is not a whole number
MAX_FRACTION_CHARS = 21  # "(exactly 1/3)" only when the fraction is this short

DONE_BY_CODE = "Worked out by code, not by the model."
CHECKED_BY_CODE = "Nothing was guessed: this was checked by code, not by the model."
NOT_ARITHMETIC = ("Couldn't read this as arithmetic: only numbers, + - × ÷ ^ %, and brackets can be worked out "
                  "here.")
UNREADABLE = ("Couldn't read this as arithmetic: check that every operator has a number on each side and every "
              "bracket is closed.")
TOO_LARGE = "That number is too large to work out here (it would have more than about 1,000 digits)."


class CalcError(ValueError):
    """Why an expression can't be worked out, in words for the person (never a traceback)."""


@dataclass(frozen=True)
class Calculation:
    expression: str  # as read, e.g. "12 × (3 + 4)"
    value: Fraction  # exact
    steps: tuple[str, ...]  # "3 + 4 = 7", "12 × 7 = 84"
    note: str = ""  # how something was read, e.g. a percentage
    headline: str = ""  # the first line of the reply


# --- reading the text ------------------------------------------------------------------------------------

_NUMBER = r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
_LITERAL = re.compile(_NUMBER)
_TOKEN = re.compile(rf"\s+|{_NUMBER}|\*\*|//|[-+*/%()]|\bof\b|,", re.IGNORECASE)
_SYMBOLS = str.maketrans({"×": "*", "·": "*", "⋅": "*", "∗": "*", "÷": "/", "−": "-"})
_PERCENT_WORD = re.compile(r"\s*\bper\s?cent\b", re.IGNORECASE)
_TIMES_X = re.compile(r"(?<=[\d.)])\s*[xX]\s*(?=[\d.(])")  # 12x(3+4), 3 x 4
_GROUPED = re.compile(r"(?<![\d.,])\d{1,3}(?:,\d{3})+(?![\d,])")  # 1,234,567 (not 1,5 or 12,34)
_HEX = re.compile(r"\b0[xX][0-9a-fA-F]")
_LEADING_ZERO = re.compile(r"(?<![\d.eE])0\d")
_DOUBLED = re.compile(r"(\*\*|//|[-+*/%])\s*\+")  # 2 ++ 3, 2 * +3: Python reads them, people mistype them
_OPERATOR = re.compile(r"[\d.)%]\s*(?:\*\*|//|[-+*/%])\s*(?:[-+]\s*)?[\d.(]|%\s*of\b", re.IGNORECASE)


def _symbols(text: str) -> str:
    """× ÷ − · and "per cent" as the ASCII the parser reads; "12x7" as 12 * 7. Everything else unchanged."""
    text = _PERCENT_WORD.sub("%", text.translate(_SYMBOLS))
    return _TIMES_X.sub("*", text).replace("^", "**")


def _unknown(text: str) -> str:
    """What is left of the text once every number, operator, bracket, "of" and comma is taken out."""
    return _TOKEN.sub("", text).strip()


@dataclass(frozen=True)
class _Source:
    text: str  # ASCII, for ast.parse: a percent sign is a space here, "of" is "* "
    percents: frozenset[int]  # where each number read as a percentage starts
    ofs: frozenset[int]  # where each "of" was


def _read(expression: str) -> _Source:
    if _HEX.search(expression):  # before "x" is read as times
        raise CalcError("That looks like a hexadecimal number (0x...). Only decimal numbers are worked out here.")
    text = _symbols(" ".join(expression.split()))
    text = _GROUPED.sub(lambda m: m.group().replace(",", ""), text)
    if "," in text:
        raise CalcError("A comma between digits is ambiguous here: 1,5 could be 1.5 written with a decimal comma, "
                        "or two numbers. Write decimals with a point (1.5) and use commas only for thousands "
                        "(1,234).")
    if not text.isascii() or _unknown(text):
        raise CalcError(NOT_ARITHMETIC)
    chars, percents, ofs = list(text), set(), set()
    for sign in re.finditer("%", text):
        at = sign.start()
        after = text[at + 1:].lstrip()
        spaced = at > 0 and text[at - 1] == " "
        if after[:1] and not after[:2].lower() == "of" and (after[0] in "0123456789.(" or spaced and after[0] in "+-"):
            continue  # between two numbers: the remainder (modulo), as in 10 % 3
        number = re.search(rf"{_NUMBER}\s*$", text[:at])
        if number is None:
            raise CalcError("A percent sign must follow a number here, as in 15%.")
        percents.add(number.start())
        chars[at] = " "
    for word in re.finditer(r"\bof\b", text, re.IGNORECASE):
        if not re.search(r"%\s*$", text[:word.start()]):
            raise CalcError("\"of\" is read only after a percentage here, as in 15% of 240.")
        ofs.add(word.start())
        chars[word.start():word.end()] = ["*", " "]
    return _Source("".join(chars), frozenset(percents), frozenset(ofs))


_ALLOWED = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
            ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub)


def parse_tree(source: str) -> ast.Expression:
    """The expression's syntax tree, refused unless every node is a number, + - * / // % **, or a sign: no names,
    calls, attributes, subscripts, strings, booleans or complex numbers. Read with ast.parse, never run."""
    if len(source) > 2 * MAX_CHARS:  # the text after _read, which can be longer ("^" is "**")
        raise CalcError(f"Too long to calculate here (over {MAX_CHARS} characters).")
    depth = 0
    for char in source:
        depth += (char == "(") - (char == ")")
        if depth > MAX_BRACKETS:
            raise CalcError(f"Too many nested brackets to calculate here (more than {MAX_BRACKETS} levels).")
    try:
        tree = ast.parse(source, mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise CalcError(UNREADABLE) from None
    nodes, levels = 0, [(tree.body, 1)]
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise CalcError(NOT_ARITHMETIC)
        if isinstance(node, ast.Constant) and type(node.value) not in (int, float):  # bool, complex, str...
            raise CalcError(NOT_ARITHMETIC)
        nodes += isinstance(node, (ast.BinOp, ast.UnaryOp, ast.Constant))
    if nodes > MAX_NODES:
        raise CalcError(f"Too long to calculate here (more than {MAX_NODES} numbers and operators).")
    while levels:
        node, level = levels.pop()
        if level > MAX_DEPTH:
            raise CalcError(f"Too deeply nested to calculate here (more than {MAX_DEPTH} levels).")
        levels.extend((child, level + 1) for child in ast.iter_child_nodes(node)
                      if isinstance(child, (ast.BinOp, ast.UnaryOp, ast.Constant)))
    return tree


# --- numbers as people read them -------------------------------------------------------------------------

def _decimal(value: Fraction) -> tuple[str, bool]:
    """The value in digits, and whether those digits are exact: whole numbers in full with separators, others to
    SIGNIFICANT significant digits."""
    if value.denominator == 1:
        return f"{value.numerator:,}", True
    with localcontext() as context:
        context.prec = SIGNIFICANT
        digits = Decimal(value.numerator) / Decimal(value.denominator)
    exact = Fraction(digits) == value
    sign, digits = ("-" if digits < 0 else ""), abs(digits).normalize()
    if -7 < digits.adjusted() < 15:
        whole, _, part = format(digits, "f").partition(".")
        return f"{sign}{int(whole):,}" + (f".{part}" if part else ""), exact
    mantissa, _, exponent = f"{digits:.{SIGNIFICANT - 1}e}".partition("e")
    mantissa = mantissa.rstrip("0").rstrip(".")
    return f"{sign}{mantissa} × 10^{int(exponent)}", exact


def _short(value: Fraction) -> str:
    return _decimal(value)[0]


def _about(value: Fraction) -> str:
    """The value as an answer: exact digits, digits with the exact fraction, or digits marked as rounded."""
    digits, exact = _decimal(value)
    if exact:
        if value.denominator == 1 and abs(value.numerator) >= 10 ** 30:
            return f"{digits} (about {_sci(value)})"
        return digits
    fraction = f"{value.numerator}/{value.denominator}"
    if len(fraction) <= MAX_FRACTION_CHARS:
        return f"{digits} (exactly {fraction})"
    return f"{digits} (rounded to {SIGNIFICANT} significant digits)"


def _sci(value: Fraction) -> str:
    sign, number = ("-" if value < 0 else ""), abs(value.numerator)
    exponent = len(str(number)) - 1
    mantissa = f"{Decimal(number).scaleb(-exponent):.3f}".rstrip("0").rstrip(".")
    return f"{sign}{mantissa} × 10^{exponent}"


def _percentage(value: Fraction) -> tuple[str, str]:
    """A percentage as an answer ("25%"), and what to add at the end of the sentence when it is rounded."""
    digits, exact = _decimal(value)
    return f"{digits}%", "" if exact else f" (rounded to {SIGNIFICANT} significant digits)"


def _relation(value: Fraction) -> str:
    """"=" before an answer that is exact or comes with its exact fraction, else "≈"."""
    exact = _decimal(value)[1] or len(f"{value.numerator}/{value.denominator}") <= MAX_FRACTION_CHARS
    return "=" if exact else "≈"


def _equals(value: Fraction) -> str:
    """"=" or "≈" before a value in a working line."""
    return "=" if _decimal(value)[1] else "≈"


def _check_size(value: Fraction) -> Fraction:
    if value.numerator.bit_length() > MAX_BITS or value.denominator.bit_length() > MAX_BITS:
        raise CalcError(TOO_LARGE)
    return value


# --- working it out --------------------------------------------------------------------------------------

_SYMBOL = {ast.Add: "+", ast.Sub: "-", ast.Mult: "×", ast.Div: "÷", ast.FloorDiv: "//", ast.Mod: "mod",
           ast.Pow: "^"}
_RANK = {ast.Add: 1, ast.Sub: 1, ast.Mult: 2, ast.Div: 2, ast.FloorDiv: 2, ast.Mod: 2, ast.Pow: 4}


def _rank(node: ast.AST) -> int:
    if isinstance(node, ast.BinOp):
        return _RANK[type(node.op)]
    return 3 if isinstance(node, ast.UnaryOp) else 5


class _Evaluator:
    def __init__(self, source: _Source):
        self.source = source
        self.steps: list[str] = []
        self.notes: list[str] = []

    def _note(self, text: str) -> None:
        if text not in self.notes:
            self.notes.append(text)

    def _percent(self, node: ast.AST) -> bool:
        return isinstance(node, ast.Constant) and node.col_offset in self.source.percents

    def _of(self, node: ast.BinOp) -> bool:
        return any(node.left.end_col_offset <= at < node.right.col_offset for at in self.source.ofs)

    def show(self, node: ast.AST) -> str:
        """The expression as read, with brackets wherever the order of working could be misread."""
        if isinstance(node, ast.Constant):
            text = ast.get_source_segment(self.source.text, node).strip()
            if text.isdigit():
                text = f"{int(text):,}"
            return text + ("%" if self._percent(node) else "")
        if isinstance(node, ast.UnaryOp):
            inner = self.show(node.operand)
            if _rank(node.operand) < 5:
                inner = f"({inner})"
            return ("-" if isinstance(node.op, ast.USub) else "+") + inner
        rank, left, right = _rank(node), self.show(node.left), self.show(node.right)
        if _rank(node.left) < rank or rank == 4 and _rank(node.left) <= rank:
            left = f"({left})"
        if _rank(node.right) <= rank:
            right = f"({right})"
        if isinstance(node.op, ast.Pow):
            return f"{left}^{right}"
        if isinstance(node.op, ast.Mult) and self._percent(node.left) and self._of(node):
            return f"{left} of {right}"
        return f"{left} {_SYMBOL[type(node.op)]} {right}"

    def value(self, node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return self.value(node.body)
        if isinstance(node, ast.Constant):
            return self._number(node)
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.operand, ast.UnaryOp):
                raise CalcError("Couldn't read this as arithmetic: two signs in a row.")
            operand = self.value(node.operand)
            if isinstance(node.op, ast.UAdd):
                return operand
            result = -operand
            if not isinstance(node.operand, ast.Constant):
                self.steps.append(f"-({self.show(node.operand)}) {_equals(result)} {_short(result)}")
            return result
        return self._binary(node)

    def _number(self, node: ast.Constant) -> Fraction:
        text = ast.get_source_segment(self.source.text, node).strip()
        if not _LITERAL.fullmatch(text):
            raise CalcError(NOT_ARITHMETIC)
        mantissa, _, exponent = text.lower().partition("e")
        if exponent and abs(int(exponent)) > MAX_EXPONENT:
            raise CalcError(TOO_LARGE)
        value = _check_size(Fraction(text))  # exact, from the digits typed: never from a float
        if self._percent(node):
            value /= 100
        return value

    def _operand(self, node: ast.AST, value: Fraction) -> str:
        """How an operand appears in a working line: a typed number as typed, a worked-out one as its value."""
        if isinstance(node, ast.Constant) or isinstance(node, ast.UnaryOp) and isinstance(node.operand, ast.Constant):
            return self.show(node)
        return _short(value)

    def _binary(self, node: ast.BinOp) -> Fraction:
        left, right = self.value(node.left), self.value(node.right)
        a, b, op = self._operand(node.left, left), self._operand(node.right, right), type(node.op)
        if op in (ast.Add, ast.Sub) and self._percent(node.right):  # the calculator convention: 240 + 15% is 276
            part = _check_size(left * right)
            result = _check_size(left + part if op is ast.Add else left - part)
            word = "plus" if op is ast.Add else "minus"
            self.steps.append(f"{b} of {a} {_equals(part)} {_short(part)}")
            self.steps.append(f"{a} {_SYMBOL[op]} {_short(part)} {_equals(result)} {_short(result)}")
            self._note(f"{a} {_SYMBOL[op]} {b} is read as {a} {word} {b} of {a}, the way a calculator does. "
                       f"For {a} {_SYMBOL[op]} {_short(right)}, type that instead.")
            return result
        if op is ast.Pow:
            result = self._power(node, left, right)
        elif op in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise CalcError(f"Can't divide by zero: {self.show(node)} has 0 below the line.")
        else:
            result = {ast.Add: lambda: left + right, ast.Sub: lambda: left - right, ast.Mult: lambda: left * right,
                      ast.Div: lambda: left / right, ast.FloorDiv: lambda: Fraction(left // right),
                      ast.Mod: lambda: left % right}[op]()
        _check_size(result)
        if op is ast.Mult and self._percent(node.left):
            self.steps.append(f"{a} of {b} {_equals(result)} {_short(result)}")
        else:
            shown = f"{a}^{b}" if op is ast.Pow else f"{a} {_SYMBOL[op]} {b}"
            self.steps.append(f"{shown} {_equals(result)} {_short(result)}")
        if op is ast.Mod:
            self._note("% between two numbers is read as the remainder (modulo): 10 % 3 is 1.")
        if op is ast.FloorDiv:
            self._note("// is whole-number division, rounded down: 7 // 2 is 3.")
        for side in (node.left, node.right):
            if self._percent(side) and op is not ast.Mult:
                self._note(f"A percentage on its own is read as a fraction of 100: {self.show(side)} = "
                           f"{_short(self._number(side))}.")
        return result

    def _power(self, node: ast.BinOp, base: Fraction, exponent: Fraction) -> Fraction:
        if exponent.denominator != 1:
            raise CalcError(f"A power needs a whole-number exponent here: {self.show(node)}.")
        if abs(exponent) > MAX_EXPONENT:
            raise CalcError(f"That number is too large to work out here: the exponent in {self.show(node)} is "
                            f"above {MAX_EXPONENT:,}.")
        size = max(base.numerator.bit_length(), base.denominator.bit_length())
        if abs(exponent.numerator) * max(size - 1, 0) > MAX_BITS:  # checked before it is worked out
            raise CalcError(TOO_LARGE)
        if base == 0 and exponent < 0:
            raise CalcError(f"Can't divide by zero: {self.show(node)} means 1 divided by a power of 0.")
        return base ** exponent.numerator


def _evaluate(expression: str) -> tuple[_Evaluator, ast.Expression, Fraction]:
    text = " ".join(str(expression or "").split())
    if len(text) > MAX_CHARS:
        raise CalcError(f"Too long to calculate here (over {MAX_CHARS} characters).")
    source = _read(text)
    if _LEADING_ZERO.search(source.text):
        raise CalcError("Couldn't read this as arithmetic: a number can't start with 0 here (write 7, not 07).")
    doubled = _DOUBLED.search(source.text)
    if doubled:
        raise CalcError(f"Couldn't read this as arithmetic: two operators in a row ({doubled.group(1)} +).")
    tree = parse_tree(source.text)
    evaluator = _Evaluator(source)
    return evaluator, tree, evaluator.value(tree)


# --- percentage phrases ----------------------------------------------------------------------------------

_NUM = r"[-+]?(?:\d[\d,]*(?:\.\d+)?|\.\d+)"
_PCT_WORD = r"(?:percent|per cent|percentage|%)"
_WHAT_PERCENT = re.compile(rf"what\s+{_PCT_WORD}\s+of\s+({_NUM})\s+is\s+({_NUM})", re.IGNORECASE)
_IS_WHAT_PERCENT = re.compile(rf"({_NUM})\s+is\s+what\s+{_PCT_WORD}\s+of\s+({_NUM})", re.IGNORECASE)
_CHANGE = re.compile(rf"(?:the\s+)?percent(?:age)?\s+(?:change|increase|decrease|difference)\s+from\s+({_NUM})\s+"
                     rf"to\s+({_NUM})", re.IGNORECASE)
_ADJUST = re.compile(rf"(increase|raise|decrease|reduce|lower)\s+({_NUM})\s+by\s+({_NUM})\s*(?:%|per\s?cent)",
                     re.IGNORECASE)


def _phrase(text: str) -> Calculation | None:
    """The percentage questions with a fixed shape, worked out by the same code as any expression."""
    if (match := _WHAT_PERCENT.fullmatch(text)) or (match := _IS_WHAT_PERCENT.fullmatch(text)):
        whole, part = match.groups() if match.re is _WHAT_PERCENT else match.groups()[::-1]
        evaluator, tree, value = _evaluate(f"{part} / ({whole}) * 100")
        percent, rounded = _percentage(value)
        return Calculation(f"{_plain(part)} as a percentage of {_plain(whole)}", value, tuple(evaluator.steps),
                           headline=f"{_plain(part)} is {percent} of {_plain(whole)}{rounded}")
    if match := _CHANGE.fullmatch(text):
        start, end = match.groups()
        if _evaluate(start)[2] <= 0:
            raise CalcError("A percentage change can be worked out only from a number above 0: from 0 or a "
                            "negative number it has no clear meaning.")
        evaluator, tree, value = _evaluate(f"({end} - ({start})) / ({start}) * 100")
        percent, rounded = _percentage(abs(value))
        change = ("no change" if value == 0 else
                  f"a {percent} {'increase' if value > 0 else 'decrease'}{rounded}")
        return Calculation(f"percentage change from {_plain(start)} to {_plain(end)}", value,
                           tuple(evaluator.steps), headline=f"From {_plain(start)} to {_plain(end)} is {change}")
    if match := _ADJUST.fullmatch(text):
        verb, number, percent = match.groups()
        sign = "+" if verb.lower() in ("increase", "raise") else "-"
        evaluator, tree, value = _evaluate(f"{number} {sign} {percent}%")
        done = "increased" if sign == "+" else "decreased"
        return Calculation(f"{_plain(number)} {done} by {_plain(percent)}%", value, tuple(evaluator.steps),
                           headline=f"{_plain(number)} {done} by {_plain(percent)}% = {_about(value)}")
    return None


def _plain(number: str) -> str:
    return number.lstrip("+")


# --- the public API --------------------------------------------------------------------------------------

def calculate(expression: str) -> Calculation:
    """Work out one expression or percentage question exactly. Raises CalcError with words for the person."""
    text = _trim(" ".join(str(expression or "").split()))
    if len(text) > MAX_CHARS:
        raise CalcError(f"Too long to calculate here (over {MAX_CHARS} characters).")
    phrase = _phrase(text)
    if phrase is not None:
        return phrase
    evaluator, tree, value = _evaluate(text)
    shown = evaluator.show(tree.body)
    return Calculation(shown, value, tuple(evaluator.steps), " ".join(evaluator.notes),
                       f"{shown} {_relation(value)} {_about(value)}")


_POLITE = r"(?:(?:please|pls|ok|okay|hey)[,\s]+)?(?:(?:can|could|would|will)\s+you\s+(?:please\s+)?)?"
_STRONG = re.compile(rf"{_POLITE}(?:calculate|compute|evaluate|work\s+out)\b[:\s]*(?P<rest>.*)", re.IGNORECASE)
_WEAK = re.compile(rf"{_POLITE}(?:what\s+is|what['’]s|whats|how\s+much\s+is)\b[:\s]*(?P<rest>.*)", re.IGNORECASE)
_DATE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}\b")
_VERSION = re.compile(r"\d+\.\d+\.\d+")
_PHONE = re.compile(r"^\+\d[\d\s-]{6,}|\(\d{2,5}\)\s*\d")
_DASHED = re.compile(r"\d-\d")  # 3-2, 10-12, 98765-43210: a score, a range or a phone number, unless spaced
_SPACED = re.compile(r"[\d.]\s+[\d.]")  # numbers with only spaces between them: a phone number or a list
_OTHER_OPERATOR = re.compile(r"\*\*|//|[+*/%]")


def _trim(text: str) -> str:
    """Without the trailing "please", "?", "=" or "!" (and "." after a word or bracket)."""
    text = re.sub(r"[\s,]*\bplease\b[\s?.!]*$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"[\s?!=]+$", "", text)
    return re.sub(r"(?<=[)%a-zA-Z])\.$", "", text).strip()


def _ambiguous(text: str) -> bool:
    """Whether a bare expression might be something else: a date, a time, a phone number, a version, a score or a
    range. Checked before anything is parsed; "calculate ..." is explicit and skips this."""
    raw = text.translate(_SYMBOLS).strip()
    if any(p.search(raw) for p in (_DATE, _VERSION, _PHONE, _HEX, _SPACED)) or ":" in raw:
        return True
    unsigned = _symbols(raw).lstrip("+- ")  # a leading sign is not the dash of a score
    return bool(_DASHED.search(unsigned)) and not _OTHER_OPERATOR.search(unsigned)


def _arithmetic(text: str) -> bool:
    """Only numbers, operators, brackets, "%", "of" and thousands commas, with a digit and an operator or "%"."""
    symbols = _symbols(text)
    return (bool(symbols) and symbols.isascii() and not _unknown(symbols) and any(c.isdigit() for c in symbols)
            and bool(_OPERATOR.search(symbols) or "%" in symbols))


def parse_calculation(request: str) -> str | None:
    """The arithmetic in a request that is plainly a calculation, or None (it keeps its usual route).

    "calculate / compute / evaluate / work out ..." is explicit: any arithmetic after it is worked out (or refused
    in words). "what is ...", "how much is ..." and a bare expression are worked out only when they cannot be
    something else: they need an operator, and dates, times, phone numbers, versions, scores and ranges are left
    alone. Any other words ("what is 2 + 2 in binary?", "add 2 + 2 to my to-dos") mean it is not a calculation."""
    text = " ".join(str(request or "").split())
    if not text or len(text) > MAX_REQUEST_CHARS:
        return None
    strong = _STRONG.fullmatch(text)
    weak = None if strong else _WEAK.fullmatch(text)
    rest = _trim((strong or weak).group("rest") if strong or weak else text)
    if not rest:
        return None
    if any(pattern.fullmatch(rest) for pattern in (_WHAT_PERCENT, _IS_WHAT_PERCENT, _CHANGE, _ADJUST)):
        return rest
    if not _arithmetic(rest):
        return None
    if strong:
        return rest
    if _ambiguous(rest):
        return None
    if not weak and not _OPERATOR.search(_symbols(rest)):  # a bare "15%" or "-5" is not a question
        return None
    return rest


def reply_text(calculation: Calculation) -> str:
    """The answer, how anything was read, the working (when there is more than one step), and who worked it out."""
    lines = [f"**{calculation.headline}**"]
    if calculation.note:
        lines += ["", calculation.note]
    steps = calculation.steps
    if len(steps) > 1:
        lines += ["", "Working:"]
        if len(steps) > MAX_STEPS:
            lines.append(f"({len(steps)} steps; showing the last {MAX_STEPS})")
            steps = steps[-MAX_STEPS:]
        lines += [f"- {step}" for step in steps]
    return "\n".join(lines + ["", DONE_BY_CODE])


def calculation_reply(request: str) -> str | None:
    """What the chat answers for a calculation, worked out or refused in words; None when it is not one."""
    expression = parse_calculation(request)
    if expression is None:
        return None
    try:
        return reply_text(calculate(expression))
    except CalcError as exc:
        return f"{exc}\n\n{CHECKED_BY_CODE}"
