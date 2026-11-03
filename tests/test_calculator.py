"""G0.5a: calculator.py on its own. Exact arithmetic from the digits typed, the working shown, percentages read
the calculator way (and said so), limits that stop any input from hanging the app, plain-word errors, and an
evaluator that only ever reads the expression with ast.parse: no eval(), exec() or compile(), and no node outside
numbers, + - * / // % ** and signs (docs/g0.5-calculator-plan.md). Offline."""
import ast
import inspect
import random
import time
from fractions import Fraction

import pytest

import personal_agent.calculator as calculator
from personal_agent.calculator import (
    CHECKED_BY_CODE,
    DONE_BY_CODE,
    MAX_CHARS,
    MAX_STEPS,
    CalcError,
    calculate,
    calculation_reply,
    parse_calculation,
    parse_tree,
)


def value(expression):
    return calculate(expression).value


def error(expression):
    with pytest.raises(CalcError) as caught:
        calculate(expression)
    return str(caught.value)


# --- operations ---

@pytest.mark.parametrize("expression,expected", [
    ("2 + 3", 5), ("2 - 3", -1), ("6 * 7", 42), ("7 / 2", Fraction(7, 2)), ("7 // 2", 3), ("-7 // 2", -4),
    ("7 % 3", 1), ("2 ** 10", 1024), ("2^10", 1024), ("-5", -5), ("+5", 5), ("2 * -3", -6), ("2 - -3", 5),
    ("2 + 3 * 4", 14), ("(2 + 3) * 4", 20), ("10 - 4 - 3", 3), ("100 / 10 / 5", 2), ("2 ** 3 ** 2", 512),
    ("(2 ** 3) ** 2", 64), ("-2 ** 2", -4), ("(-2) ** 2", 4), ("2 ** -2", Fraction(1, 4)), ("((1 + 2) * (3 + 4))", 21),
])
def test_operations_precedence_and_associativity(expression, expected):
    assert value(expression) == expected


@pytest.mark.parametrize("expression,expected", [
    ("12x(3+4)", 84), ("12 × (3 + 4)", 84), ("12·7", 84), ("84 ÷ 12", 7), ("3 − 1", 2), ("2^10", 1024),
    ("3 x 4", 12), ("1,234 + 1", 1235), ("1,234,567 * 1", 1234567), ("1,234.5 * 2", 2469), ("1e3 + 1", 1001),
    ("2.5e-1 * 4", 1), (".5 + .5", 1), ("15 percent of 240", 36), ("12 * 7 =", 84), ("12 * 7?", 84),
])
def test_readable_input_is_normalised(expression, expected):
    assert value(expression) == expected


def test_the_expression_is_echoed_as_it_was_read():
    assert calculate("12x(3+4)").expression == "12 × (3 + 4)"
    assert calculate("84÷12").expression == "84 ÷ 12"
    assert calculate("2^10").expression == "2^10"
    assert calculate("-2 ** 2").expression == "-(2^2)"  # Python's order, made visible
    assert calculate("(-2) ** 2").expression == "(-2)^2"
    assert calculate("2 ** 3 ** 2").expression == "2^(3^2)"
    assert calculate("10 - (4 - 3)").expression == "10 - (4 - 3)"
    assert calculate("1234567 + 1").expression == "1,234,567 + 1"


# --- exactness: Fractions from the digits typed, never from a float ---

def test_decimals_are_exact():
    assert value("0.1 + 0.2") == Fraction(3, 10)
    assert calculate("0.1 + 0.2").headline == "0.1 + 0.2 = 0.3"
    assert value("1/3 * 3") == 1
    assert value("1e-30 * 1e30") == 1


def test_each_number_is_read_from_its_own_text_not_from_a_float():
    assert value("9007199254740993 + 0") == 9007199254740993  # a float would make it ...992
    typed = "0.1000000000000000055511151231257827"
    assert value(f"{typed} * 1") == Fraction(typed) != Fraction(0.1)
    assert value("0.1 * 3") == Fraction(3, 10) and value("0.1 * 3") != Fraction(0.1) * 3
    assert "get_source_segment" in inspect.getsource(calculator._Evaluator._number)
    assert "Fraction(text)" in inspect.getsource(calculator._Evaluator._number)


def test_big_whole_numbers_within_the_limit_are_exact():
    assert value("2 ** 1000") == 2 ** 1000
    assert value("12345678901234567890 * 98765432109876543210") == 12345678901234567890 * 98765432109876543210


# --- percentages: explicit, tested semantics, and the reading shown ---

def test_percent_of():
    c = calculate("15% of 240")
    assert c.value == 36 and c.headline == "15% of 240 = 36" and c.note == ""


def test_adding_a_percentage_is_the_calculator_convention_and_says_so():
    c = calculate("240 + 15%")
    assert c.value == 276 and c.headline == "240 + 15% = 276"
    assert c.steps == ("15% of 240 = 36", "240 + 36 = 276")
    assert c.note == ("240 + 15% is read as 240 plus 15% of 240, the way a calculator does. "
                      "For 240 + 0.15, type that instead.")
    c = calculate("240 - 15%")
    assert c.value == 204 and c.steps == ("15% of 240 = 36", "240 - 36 = 204")
    assert c.note.startswith("240 - 15% is read as 240 minus 15% of 240")


def test_multiplying_by_a_percentage_and_a_percentage_alone():
    assert value("240 × 15%") == 36 and calculate("240 × 15%").headline == "240 × 15% = 36"
    assert value("15% * 240") == 36
    c = calculate("15%")
    assert c.value == Fraction(15, 100) and c.headline == "15% = 0.15"


def test_a_percentage_elsewhere_is_a_fraction_of_100_and_says_so():
    c = calculate("200 / 10%")
    assert c.value == 2000 and "A percentage on its own is read as a fraction of 100: 10% = 0.1." in c.note
    assert value("10% + 5") == Fraction(51, 10)


def test_percent_between_two_numbers_is_the_remainder_and_says_so():
    for text in ("10 % 3", "10%3"):
        c = calculate(text)
        assert c.value == 1 and c.expression == "10 mod 3" and "remainder (modulo)" in c.note


@pytest.mark.parametrize("text,expected_value,headline", [
    ("what percent of 120 is 30", 25, "30 is 25% of 120"),
    ("30 is what percent of 120", 25, "30 is 25% of 120"),
    ("what percentage of 1,200 is 300", 25, "300 is 25% of 1,200"),
    ("percentage change from 80 to 100", 25, "From 80 to 100 is a 25% increase"),
    ("percentage change from 100 to 80", -20, "From 100 to 80 is a 20% decrease"),
    ("percent change from 50 to 50", 0, "From 50 to 50 is no change"),
    ("increase 80 by 25%", 100, "80 increased by 25% = 100"),
    ("decrease 80 by 25%", 60, "80 decreased by 25% = 60"),
    ("reduce 80 by 25 percent", 60, "80 decreased by 25% = 60"),
])
def test_percentage_questions(text, expected_value, headline):
    c = calculate(text)
    assert c.value == expected_value and c.headline == headline


def test_percentage_question_working_and_rounding():
    assert calculate("what percent of 120 is 30").steps == ("30 ÷ 120 = 0.25", "0.25 × 100 = 25")
    assert calculate("what percent of 30 is 10").headline == ("10 is 33.3333333333% of 30 "
                                                              "(rounded to 12 significant digits)")
    assert "from 0" in error("percentage change from 0 to 5")
    assert "Can't divide by zero" in error("what percent of 0 is 5")


# --- formatting ---

@pytest.mark.parametrize("expression,headline", [
    ("1 / 3", "1 ÷ 3 = 0.333333333333 (exactly 1/3)"),
    ("2 / 3", "2 ÷ 3 = 0.666666666667 (exactly 2/3)"),
    ("2 / 4", "2 ÷ 4 = 0.5"),
    ("1000000 * 1234", "1,000,000 × 1,234 = 1,234,000,000"),
    ("-5 + 2", "-5 + 2 = -3"),
    ("0 * -1", "0 × -1 = 0"),
    ("1 / 1024", "1 ÷ 1,024 = 0.0009765625"),
    ("1 / 10 ** 20", "1 ÷ 10^20 = 1 × 10^-20"),
    ("10 ** 40 / 3", "10^40 ÷ 3 ≈ 3.33333333333 × 10^39 (rounded to 12 significant digits)"),
])
def test_number_formatting(expression, headline):
    assert calculate(expression).headline == headline


def test_a_long_repeating_fraction_says_it_is_rounded():
    c = calculate("1 / 7 ** 25")
    assert c.headline.startswith("1 ÷ 7^25 ≈ 7.45673998584 × 10^-22") and c.headline.endswith("(rounded to 12 significant digits)")


def test_a_very_large_whole_number_is_shown_in_full_with_its_size():
    headline = calculate("2 ** 200").headline
    assert f"{2 ** 200:,}" in headline and "(about 1.607 × 10^60)" in headline


def test_no_negative_zero():
    assert calculate("-0 * 5").headline.endswith("= 0") and value("-0 * 5") == 0
    assert calculate("0 / -3").headline == "0 ÷ -3 = 0"


# --- the working ---

def test_working_lines_in_order_of_evaluation():
    c = calculate("12 × (3 + 4)")
    assert c.steps == ("3 + 4 = 7", "12 × 7 = 84")
    assert calculate("-2 ** 2").steps == ("2^2 = 4", "-(2^2) = -4")
    assert calculate("1 / 3 * 3").steps == ("1 ÷ 3 ≈ 0.333333333333", "0.333333333333 × 3 = 1")


def test_the_reply_shows_answer_working_and_who_worked_it_out():
    text = calculation_reply("calculate 12 * (3 + 4)")
    assert text == "\n".join(["**12 × (3 + 4) = 84**", "", "Working:", "- 3 + 4 = 7", "- 12 × 7 = 84", "",
                              DONE_BY_CODE])
    assert calculation_reply("2 + 2") == f"**2 + 2 = 4**\n\n{DONE_BY_CODE}"  # one step: the answer says it all


def test_the_working_is_capped():
    expression = " + ".join(str(n) for n in range(1, 15))
    text = calculation_reply(expression)
    assert f"(13 steps; showing the last {MAX_STEPS})" in text and "- 1 + 2 = 3" not in text
    assert "- 91 + 14 = 105" in text and text.count("\n- ") == MAX_STEPS


# --- errors in plain words ---

@pytest.mark.parametrize("expression", ["10 / 0", "5 % 0", "5 // 0", "1 / (2 - 2)", "0 ** -1"])
def test_division_by_zero(expression):
    assert error(expression).startswith("Can't divide by zero")


def test_division_by_zero_names_the_division():
    assert error("5 / (2 - 2)") == "Can't divide by zero: 5 ÷ (2 - 2) has 0 below the line."


@pytest.mark.parametrize("expression,start", [
    ("2 ** 0.5", "A power needs a whole-number exponent here: 2^0.5."),
    ("(-8) ** (1/3)", "A power needs a whole-number exponent here"),
    ("2 ++ 3", "Couldn't read this as arithmetic: two operators in a row"),
    ("2 * +3", "Couldn't read this as arithmetic: two operators in a row"),
    ("2 * * 3", "Couldn't read this as arithmetic"),
    ("(2 + 3", "Couldn't read this as arithmetic"),
    ("2 3", "Couldn't read this as arithmetic"),
    ("1.2.3", "Couldn't read this as arithmetic"),
    ("007 + 1", "Couldn't read this as arithmetic: a number can't start with 0"),
    ("- -3", "Couldn't read this as arithmetic: two signs in a row."),
    ("1,5 + 1", "A comma between digits is ambiguous here"),
    ("12,34 + 1", "A comma between digits is ambiguous here"),
    ("0x10 + 1", "That looks like a hexadecimal number"),
    ("(2 + 3)%", "A percent sign must follow a number here"),
    ("5 of 3", "\"of\" is read only after a percentage here"),
])
def test_unreadable_input_is_refused_in_words(expression, start):
    assert error(expression).startswith(start)


def test_errors_never_show_python_internals():
    for expression in ("10 / 0", "2 ** 0.5", "(2 + 3", "9 ** 9 ** 9", "x + 1", "__import__('os')", "1,5 + 1"):
        message = error(expression)
        for word in ("Traceback", "Error", "ast.", "Fraction", "SyntaxError", "ZeroDivision", "line 1"):
            assert word not in message, (expression, word)


def test_a_refusal_in_the_chat_says_nothing_was_guessed():
    assert calculation_reply("10 / 0") == ("Can't divide by zero: 10 ÷ 0 has 0 below the line.\n\n"
                                           f"{CHECKED_BY_CODE}")


# --- limits ---

def test_length_limit():
    expression = "1 + " * 50 + "1"
    assert len(expression) > MAX_CHARS and error(expression) == f"Too long to calculate here (over {MAX_CHARS} characters)."


def test_numbers_and_operators_limit():
    assert error("1+" * 60 + "1") == "Too long to calculate here (more than 60 numbers and operators)."


def test_bracket_depth_limit():
    assert error("(" * 21 + "1" + ")" * 21).startswith("Too many nested brackets")
    assert value("(" * 20 + "1" + ")" * 20) == 1


def test_ast_depth_limit():
    assert error("-" * 40 + "1").startswith("Too deeply nested to calculate here")


@pytest.mark.parametrize("expression", ["9 ** 9 ** 9", "10 ** 100000", "2 ** 1001 ** 2", "(10**500) ** 1000"])
def test_huge_powers_are_refused_before_they_are_computed(expression):
    started = time.monotonic()
    assert "too large" in error(expression)
    assert time.monotonic() - started < 0.1


@pytest.mark.parametrize("expression", ["99999 ** 999", "10 ** 1001", "(10 ** 600) * (10 ** 600)", "1e5000 + 1",
                                        "1 / 10 ** 600 / 10 ** 600", "2 ** -1001 ** 1"])
def test_numerators_and_denominators_have_a_size_limit(expression):
    started = time.monotonic()
    assert "too large" in error(expression)
    assert time.monotonic() - started < 0.1


def test_the_size_limit_is_about_a_thousand_digits():
    assert value("10 ** 1000") == 10 ** 1000  # 1,001 digits, 3,322 bits: just inside
    assert "too large" in error("10 ** 1001")


# --- safety: the AST whitelist, hostile input, no eval/exec/compile ---

@pytest.mark.parametrize("source", [
    "__import__('os')", "__import__('os').system('echo hi')", "os.system", "x + 1", "True + 1", "False",
    "None", "...", "1j + 2", "'a' * 3", "b'a'", "(lambda: 1)()", "[1][0]", "[1, 2]", "(1, 2)", "{1: 2}", "{1}",
    "1 if 2 else 3", "1 < 2", "1 and 2", "not 1", "~1", "1 @ 2", "1 << 2", "1 & 2", "1 | 2", "1 ^ 2",
    "f'{1}'", "[i for i in (1,)]", "(i for i in (1,))", "abs(-1)", "int('5')", "(1).real", "1 .__class__",
    "yield 1", "await x", "a := 1", "1; 2", "import os", "*a", "print(1)", "globals()", "().__class__",
])
def test_the_whitelist_refuses_every_other_node(source):
    with pytest.raises(CalcError) as caught:
        parse_tree(source)
    assert str(caught.value).startswith("Couldn't read this as arithmetic")


@pytest.mark.parametrize("source", ["1 + 2", "-(3 ** 2) // 4 % 5", "1.5 * 2e3 / 7"])
def test_the_whitelist_keeps_plain_arithmetic(source):
    tree = parse_tree(source)
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Add, ast.Sub, ast.Mult, ast.Div,
               ast.FloorDiv, ast.Mod, ast.Pow, ast.UAdd, ast.USub)
    assert all(isinstance(node, allowed) for node in ast.walk(tree))


@pytest.mark.parametrize("text", [
    "__import__('os')", "os.system('ls')", "x + 1", "True + 1", "1j + 2", "'a' * 3", "(lambda: 1)()", "[1][0]",
    "abs(-1)", "2 ** 2; 3", "1 if 1 else 2", "eval('1')", "exec('1')", "compile('1','','eval')", "1 & 1",
    "1 << 1", "~1", "1 @ 1", "a.b", "{}", "1_000 + 1", "0b101 + 1", "0o17 + 1", "10:30 + 1", "$5 + 1",
])
def test_hostile_text_is_refused_before_parsing(text):
    with pytest.raises(CalcError):
        calculate(text)


def test_hostile_text_after_a_lead_phrase_is_not_intercepted():
    for text in ("calculate __import__('os')", "calculate True + 1", "what is x + 1", "compute abs(-1)",
                 "evaluate (lambda: 1)()", "calculate 1j + 2", "work out 'a' * 3"):
        assert parse_calculation(text) is None and calculation_reply(text) is None


def test_the_module_never_runs_text_as_code():
    tree = ast.parse(inspect.getsource(calculator))
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name):
                assert func.id not in {"eval", "exec", "compile", "__import__", "getattr", "globals", "locals"}
            if isinstance(func, ast.Attribute) and func.attr in {"eval", "exec", "compile"}:
                assert func.attr == "compile" and isinstance(func.value, ast.Name) and func.value.id == "re"
        assert not (isinstance(node, (ast.Import, ast.ImportFrom)) and
                    any(alias.name in {"builtins", "os", "subprocess", "importlib"} for alias in node.names))


def test_random_input_raises_nothing_but_calc_error():
    pieces = ["1", "2", "9", "0", "00", ".", "5.5", "e", "1e9", "+", "-", "*", "/", "//", "%", "**", "^", "x", "×",
              "÷", "−", "(", ")", " ", ",", "of", "15%", "999", "0.1", "=", "?", "a", "_", "j"]
    rng = random.Random(20261103)
    started = time.monotonic()
    for _ in range(3000):
        text = "".join(rng.choice(pieces) for _ in range(rng.randint(1, 14)))
        try:
            result = calculate(text)
        except CalcError:
            continue
        assert isinstance(result.value, Fraction) and result.headline
        assert parse_calculation(text) is None or isinstance(parse_calculation(text), str)
    assert time.monotonic() - started < 30
