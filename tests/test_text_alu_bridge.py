from fractions import Fraction

import pytest

from qmini.neuro_symbolic.text_alu_bridge import (
    ALUError,
    ALUOperation,
    ExactALU,
    ExactRegisterFile,
    NumberParseError,
    RegisterCapacityError,
    TextALUNumberBridge,
)


def test_extracts_shop_count_and_unit_price_into_exact_registers():
    prompt = "Ek dukaan me 78493 boxes hain aur har box 91284 ka hai."
    bound = TextALUNumberBridge().bind(prompt)

    assert [number.register for number in bound.numbers] == ["R0", "R1"]
    assert [number.value for number in bound.numbers] == [
        Fraction(78493), Fraction(91284)
    ]
    assert "boxes" in bound.numbers[0].right_context
    assert "box" in bound.numbers[1].left_context
    assert bound.get("r0") == 78493
    assert bound.get("R1") == 91284

    result = ExactALU().execute(ALUOperation.MUL, bound.get("R0"), bound.get("R1"))
    assert result.exact is True
    assert result.value == 7165155012
    assert result.formatted == "7165155012"


def test_extracts_negative_decimal_and_scientific_notation_exactly():
    prompt = "Temperature is -12.75 C; correction is −0.25 and scale is 6.02e-3."
    values = TextALUNumberBridge().extract(prompt)

    assert [item.kind for item in values] == ["decimal", "decimal", "scientific"]
    assert [item.value for item in values] == [
        Fraction(-51, 4), Fraction(-1, 4), Fraction(301, 50000)
    ]


def test_supports_western_and_indian_digit_grouping():
    values = TextALUNumberBridge().extract(
        "US style 1,234,567; Indian style 12,34,567; decimal 1,234.50."
    )
    assert [item.value for item in values] == [
        Fraction(1234567), Fraction(1234567), Fraction(2469, 2)
    ]


def test_binary_minus_is_not_misread_as_negative_second_operand():
    values = TextALUNumberBridge().extract("Compute 10 - 20.")
    assert [item.value for item in values] == [Fraction(10), Fraction(20)]
    assert ExactALU().execute("SUB", values[0].value, values[1].value).value == -10


def test_decimal_and_scientific_math_remain_exact_as_rationals():
    bridge = TextALUNumberBridge()
    values = bridge.extract("Add 0.1 and 2e-1.")
    result = ExactALU().execute("ADD", values[0].value, values[1].value)
    assert result.exact is True
    assert result.value == Fraction(3, 10)
    assert result.formatted == "0.3"


def test_alu_handles_fifteen_digit_multi_step_integer_math_exactly():
    alu = ExactALU()
    left = 999_999_999_999_999
    right = 999_999_999_999_998

    product = alu.execute("MUL", left, right)
    total = alu.execute("ADD", product.value, 123456789012345)

    assert product.exact is True
    assert product.value == left * right
    assert total.value == left * right + 123456789012345
    assert len(total.formatted) == 30


@pytest.mark.parametrize(
    ("operation", "left", "right", "expected"),
    [
        ("ADD", 7, 5, 12),
        ("SUB", 7, 5, 2),
        ("MUL", 7, 5, 35),
        ("DIV", 7, 5, Fraction(7, 5)),
        ("MOD", 17, 5, 2),
        ("POW", 3, 4, 81),
        ("EQ", 7, 7, True),
        ("LT", 5, 7, True),
        ("GT", 9, 7, True),
    ],
)
def test_exact_alu_binary_operations(operation, left, right, expected):
    result = ExactALU().execute(operation, left, right)
    assert result.value == expected
    assert result.exact is True


def test_sqrt_returns_exact_result_for_perfect_square_and_marks_irrational_approximation():
    alu = ExactALU(sqrt_precision=40)
    perfect = alu.execute("SQRT", Fraction(81, 100))
    irrational = alu.execute("SQRT", 2)

    assert perfect.value == Fraction(9, 10)
    assert perfect.exact is True
    assert irrational.exact is False
    assert irrational.note is not None
    assert irrational.formatted.startswith("1.41421356237309504880")


@pytest.mark.parametrize(
    ("operation", "left", "right"),
    [
        ("DIV", 10, 0),
        ("MOD", 10, 0),
        ("POW", 0, -1),
        ("POW", 2, Fraction(1, 2)),
        ("UNKNOWN", 2, 3),
    ],
)
def test_alu_rejects_undefined_or_unsupported_operations(operation, left, right):
    with pytest.raises(ALUError):
        ExactALU().execute(operation, left, right)


def test_alu_rejects_extreme_power_before_materializing_large_integer():
    with pytest.raises(ALUError, match="safety limit"):
        ExactALU(max_result_bits=128).execute("POW", 10**20, 100)


def test_rejects_more_than_32_numeric_literals_without_silent_truncation():
    prompt = " ".join(str(index) for index in range(33))
    with pytest.raises(RegisterCapacityError, match="more than 32"):
        TextALUNumberBridge().bind(prompt)


def test_rejects_oversized_prompt_digits_and_scientific_exponents():
    with pytest.raises(NumberParseError, match="more than 100 digits"):
        TextALUNumberBridge().extract("1" * 101)
    with pytest.raises(NumberParseError, match="outside ±100"):
        TextALUNumberBridge().extract("1e101")
    with pytest.raises(NumberParseError, match="character safety limit"):
        TextALUNumberBridge(max_prompt_chars=10).extract("x" * 11)


def test_no_number_extraction_does_not_invent_registers():
    bound = TextALUNumberBridge().bind("No numeric literal is present.")
    assert bound.numbers == ()
    assert bound.registers == {}
    with pytest.raises(KeyError, match="empty or does not exist"):
        bound.get("R0")


def test_explicit_operation_is_required_and_parser_only_extracts_lexical_candidates():
    prompt = "There are 4 boxes and each box costs 9."
    bound = TextALUNumberBridge().bind(prompt)

    # The extraction API reports R0/R1 and local context, but never silently
    # decides whether the user wants sum, difference, multiplication or division.
    assert len(bound.numbers) == 2
    assert bound.numbers[0].right_context
    assert bound.numbers[1].left_context
    assert ExactALU().execute("MUL", bound.get("R0"), bound.get("R1")).value == 36


def test_exact_formatter_uses_finite_decimal_when_available_and_fraction_otherwise():
    alu = ExactALU()
    finite = alu.execute("DIV", 1, 40)
    repeating = alu.execute("DIV", 1, 3)

    assert finite.formatted == "0.025"
    assert repeating.formatted == "1/3"


def test_r0_r31_register_file_binds_numbers_and_writes_exact_alu_results():
    prompt = "A shop has 78493 boxes and each one costs 91284 rupees."
    registers = ExactRegisterFile.from_prompt(prompt)
    alu = ExactALU()

    result = registers.execute(alu, "MUL", "R0", "R1", dst="R2")
    assert result.value == 7165155012
    assert registers.read("R2") == Fraction(7165155012)
    assert registers.as_dict() == {
        "R0": "78493",
        "R1": "91284",
        "R2": "7165155012",
    }


def test_register_file_rejects_invalid_names_empty_reads_and_out_of_range_writes():
    registers = ExactRegisterFile(capacity=4)
    with pytest.raises(KeyError, match="empty"):
        registers.read("R0")
    with pytest.raises(KeyError, match="Invalid register"):
        registers.write("REG0", 1)
    with pytest.raises(KeyError, match="outside"):
        registers.write("R4", 1)
    with pytest.raises(TypeError, match="int, Decimal, Fraction or bool"):
        registers.write("R1", 1.25)


def test_register_file_requires_numeric_registers_for_alu_operands():
    registers = ExactRegisterFile()
    registers.write("R0", 2)
    registers.write("R1", 2)
    registers.execute(ExactALU(), "EQ", "R0", "R1", dst="R2")
    with pytest.raises(ALUError, match="Boolean comparison results"):
        registers.execute(ExactALU(), "ADD", "R2", "R0")


def test_parser_rejects_ambiguous_decimal_comma_instead_of_splitting_operands():
    with pytest.raises(NumberParseError, match="Comma-decimal notation is ambiguous"):
        TextALUNumberBridge().extract("The amount is 1,23 rupees.")


def test_extraction_preserves_sentence_punctuation_and_context_window_boundaries():
    prompt = "Boxes: 78493. Each unit costs 91284."
    numbers = TextALUNumberBridge(context_chars=12).extract(prompt)
    assert [item.value for item in numbers] == [Fraction(78493), Fraction(91284)]
    assert numbers[0].left_context == "Boxes: "
    assert numbers[0].right_context.startswith(". Each unit")
    assert numbers[1].left_context.endswith("costs ")
    assert numbers[1].right_context == "."
