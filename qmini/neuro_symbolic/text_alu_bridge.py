from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, localcontext
from enum import Enum
from fractions import Fraction
from typing import TypeAlias


ExactValue: TypeAlias = Fraction | Decimal | bool

MAX_PROMPT_CHARS = 32_768
MAX_REGISTER_COUNT = 32
MAX_LITERAL_DIGITS = 100
MAX_ABS_EXPONENT = 100
MAX_POWER_EXPONENT = 10_000
MAX_RESULT_BITS = 65_536
DEFAULT_CONTEXT_CHARS = 48
DEFAULT_SQRT_PRECISION = 34

# The two grouping alternatives support both Western grouping (1,234,567)
# and Indian grouping (12,34,567). A comma is treated as a grouping separator
# only when every group has a valid width; malformed forms are not consumed as
# one number and remain visible as separate lexical fragments.
_AMBIGUOUS_COMMA_DECIMAL_PATTERN = re.compile(
    r"(?<![\w.,])[+\-−]?\d{1,3},\d{1,2}(?!\d|,\d)"
)

_NUMBER_PATTERN = re.compile(
    r"(?<![\w.])"
    r"(?P<sign>[+\-−]?)"
    r"(?P<mantissa>"
    r"(?:"
    # Western thousands groups: 1,234,567
    r"(?:\d{1,3}(?:,\d{3})+)"
    # Indian thousands groups: 12,34,567
    r"|(?:\d{1,2}(?:,\d{2})+,\d{3})"
    # Ungrouped integer, optionally followed by a dot-decimal fraction.
    r"|(?:\d+)"
    r")"
    r"(?:\.\d+)?"
    r"|\.\d+"
    r")"
    r"(?P<exponent>[eE][+\-]?\d+)?"
    # Permit sentence punctuation, but never accept a partial number when
    # more word, decimal or grouped-digit characters follow.
    r"(?![\w]|\.\d|,\d)"
)


class NumberParseError(ValueError):
    """A numeric literal is ambiguous, malformed, or outside parser limits."""


class RegisterCapacityError(NumberParseError):
    """The prompt contains more numeric literals than the fixed register file."""


class ALUError(ValueError):
    """An arithmetic instruction is invalid or cannot be evaluated safely."""


class ALUOperation(str, Enum):
    ADD = "ADD"
    SUB = "SUB"
    MUL = "MUL"
    DIV = "DIV"
    MOD = "MOD"
    POW = "POW"
    SQRT = "SQRT"
    EQ = "EQ"
    LT = "LT"
    GT = "GT"


@dataclass(frozen=True)
class ParsedNumber:
    """One exact numeric literal and its local text context."""

    register: str
    lexeme: str
    normalized: str
    value: Fraction
    kind: str
    start: int
    end: int
    left_context: str
    right_context: str


@dataclass(frozen=True)
class BoundNumberPrompt:
    """A prompt's number occurrences mapped sequentially to R0..R31.

    This object contains lexical bindings only. It does not infer which
    register represents a count, unit price, total, date, or other semantic role.
    """

    prompt: str
    numbers: tuple[ParsedNumber, ...]
    registers: dict[str, Fraction]

    def get(self, register: str) -> Fraction:
        key = register.upper()
        try:
            return self.registers[key]
        except KeyError as exc:
            raise KeyError(f"Register {key!r} is empty or does not exist.") from exc


@dataclass(frozen=True)
class ALUResult:
    operation: ALUOperation
    value: ExactValue
    exact: bool
    formatted: str
    note: str | None = None


def _significant_previous_char(text: str, position: int) -> str | None:
    prefix = text[:position].rstrip()
    return prefix[-1] if prefix else None


def _normalize_literal(match: re.Match[str], source: str) -> tuple[str, str]:
    sign = match.group("sign") or ""
    mantissa = match.group("mantissa")
    exponent = match.group("exponent") or ""

    # In "10 - 20", the minus is a binary operator, not part of the second
    # literal. In "price is -20" or "(-20)", it is a unary sign. When the
    # preceding non-space character is a digit, retain the second literal as
    # positive and leave operation interpretation to an explicit planner.
    previous = _significant_previous_char(source, match.start())
    if sign in {"-", "−"} and previous is not None and previous.isdigit():
        sign = ""
    elif sign == "+" and previous is not None and previous.isdigit():
        sign = ""

    normalized = sign.replace("−", "-") + mantissa.replace(",", "") + exponent
    digit_count = sum(char.isdigit() for char in normalized)
    if digit_count > MAX_LITERAL_DIGITS:
        raise NumberParseError(
            f"Numeric literal at character {match.start()} has more than "
            f"{MAX_LITERAL_DIGITS} digits."
        )

    if exponent:
        try:
            exponent_value = int(exponent[1:])
        except ValueError as exc:
            raise NumberParseError("Invalid scientific-notation exponent.") from exc
        if abs(exponent_value) > MAX_ABS_EXPONENT:
            raise NumberParseError(
                f"Scientific-notation exponent is outside ±{MAX_ABS_EXPONENT}."
            )

    return normalized, sign


def _fraction_from_literal(normalized: str) -> Fraction:
    try:
        decimal_value = Decimal(normalized)
    except InvalidOperation as exc:
        raise NumberParseError(f"Invalid numeric literal: {normalized!r}") from exc
    if not decimal_value.is_finite():
        raise NumberParseError("NaN and infinity are not accepted as prompt literals.")
    try:
        return Fraction(decimal_value)
    except (ValueError, OverflowError, ZeroDivisionError) as exc:
        raise NumberParseError(f"Could not convert literal {normalized!r} exactly.") from exc


def _literal_kind(normalized: str) -> str:
    if "e" in normalized.casefold():
        return "scientific"
    if "." in normalized:
        return "decimal"
    return "integer"


class ExactRegisterFile:
    """A fixed-size R0..R31 exact-value scratchpad."""

    def __init__(self, capacity: int = MAX_REGISTER_COUNT) -> None:
        if isinstance(capacity, bool) or not isinstance(capacity, int):
            raise TypeError("capacity must be an integer.")
        if not 1 <= capacity <= MAX_REGISTER_COUNT:
            raise ValueError(f"capacity must be between 1 and {MAX_REGISTER_COUNT}.")
        self.capacity = capacity
        self._values: list[ExactValue | None] = [None] * capacity

    @classmethod
    def from_prompt(
        cls,
        prompt: str,
        bridge: "TextALUNumberBridge | None" = None,
    ) -> "ExactRegisterFile":
        parser = bridge or TextALUNumberBridge()
        bound = parser.bind(prompt)
        registers = cls(capacity=parser.max_registers)
        for item in bound.numbers:
            registers.write(item.register, item.value)
        return registers

    def _index(self, register: str) -> int:
        if not isinstance(register, str):
            raise TypeError("Register name must be a string such as 'R0'.")
        match = re.fullmatch(r"R(0|[1-9][0-9]*)", register.strip().upper())
        if match is None:
            raise KeyError(f"Invalid register name {register!r}; expected R0..R{self.capacity - 1}.")
        index = int(match.group(1))
        if index >= self.capacity:
            raise KeyError(f"Register {register!r} is outside R0..R{self.capacity - 1}.")
        return index

    def read(self, register: str) -> ExactValue:
        index = self._index(register)
        value = self._values[index]
        if value is None:
            raise KeyError(f"Register R{index} is empty.")
        return value

    def write(self, register: str, value: int | Decimal | Fraction | bool) -> None:
        index = self._index(register)
        if isinstance(value, bool):
            stored: ExactValue = value
        elif isinstance(value, int):
            stored = Fraction(value, 1)
        elif isinstance(value, Decimal):
            if not value.is_finite():
                raise ALUError("Cannot store a non-finite Decimal.")
            stored = Fraction(value)
        elif isinstance(value, Fraction):
            stored = value
        else:
            raise TypeError("Register values must be int, Decimal, Fraction or bool.")
        self._values[index] = stored

    def execute(
        self,
        alu: "ExactALU",
        operation: ALUOperation | str,
        src1: str,
        src2: str | None = None,
        dst: str | None = None,
    ) -> ALUResult:
        left = self.read(src1)
        right = self.read(src2) if src2 is not None else None
        if isinstance(left, bool) or isinstance(right, bool):
            raise ALUError("Boolean comparison results cannot be used as numeric operands.")
        result = alu.execute(operation, left, right)
        if dst is not None:
            self.write(dst, result.value)
        return result

    def as_dict(self, *, include_empty: bool = False) -> dict[str, str | None]:
        result: dict[str, str | None] = {}
        for index, value in enumerate(self._values):
            if value is None and not include_empty:
                continue
            result[f"R{index}"] = None if value is None else format_exact_value(value)
        return result


class TextALUNumberBridge:
    """Extract numeric text and bind exact values to a bounded register file.

    The bridge is deliberately deterministic and conservative:
    - integers, dot-decimals, scientific notation, negative literals, Western
      thousands grouping and Indian thousands grouping are supported;
    - values are represented as exact fractions, not float64;
    - each occurrence receives the next available R0..R31 register;
    - nearby text is retained for a later semantic role binder;
    - arithmetic operations are never guessed from the prompt text.

    A separate, verified operation plan must specify which registers to use and
    which operation to execute. This prevents number order from being mistaken
    for semantic understanding.
    """

    def __init__(
        self,
        *,
        max_registers: int = MAX_REGISTER_COUNT,
        context_chars: int = DEFAULT_CONTEXT_CHARS,
        max_prompt_chars: int = MAX_PROMPT_CHARS,
    ) -> None:
        if isinstance(max_registers, bool) or not isinstance(max_registers, int):
            raise TypeError("max_registers must be an integer.")
        if not 1 <= max_registers <= MAX_REGISTER_COUNT:
            raise ValueError(f"max_registers must be between 1 and {MAX_REGISTER_COUNT}.")
        if isinstance(context_chars, bool) or not isinstance(context_chars, int):
            raise TypeError("context_chars must be an integer.")
        if context_chars < 0:
            raise ValueError("context_chars must be non-negative.")
        if isinstance(max_prompt_chars, bool) or not isinstance(max_prompt_chars, int):
            raise TypeError("max_prompt_chars must be an integer.")
        if max_prompt_chars < 1:
            raise ValueError("max_prompt_chars must be positive.")
        self.max_registers = max_registers
        self.context_chars = context_chars
        self.max_prompt_chars = max_prompt_chars

    def extract(self, prompt: str) -> tuple[ParsedNumber, ...]:
        if not isinstance(prompt, str):
            raise TypeError("prompt must be a string.")
        if len(prompt) > self.max_prompt_chars:
            raise NumberParseError(
                f"Prompt exceeds the {self.max_prompt_chars}-character safety limit."
            )

        ambiguous_comma = _AMBIGUOUS_COMMA_DECIMAL_PATTERN.search(prompt)
        if ambiguous_comma is not None:
            raise NumberParseError(
                "Comma-decimal notation is ambiguous. Use a dot decimal (for example "
                "'1.23') or a valid grouped integer (for example '1,234')."
            )

        occurrences: list[ParsedNumber] = []
        for match in _NUMBER_PATTERN.finditer(prompt):
            if len(occurrences) >= self.max_registers:
                raise RegisterCapacityError(
                    f"Prompt contains more than {self.max_registers} numeric literals; "
                    "no values were silently dropped."
                )
            normalized, _sign = _normalize_literal(match, prompt)
            value = _fraction_from_literal(normalized)
            index = len(occurrences)
            left_start = max(0, match.start() - self.context_chars)
            right_end = min(len(prompt), match.end() + self.context_chars)
            occurrences.append(
                ParsedNumber(
                    register=f"R{index}",
                    lexeme=match.group(0),
                    normalized=normalized,
                    value=value,
                    kind=_literal_kind(normalized),
                    start=match.start(),
                    end=match.end(),
                    left_context=prompt[left_start:match.start()],
                    right_context=prompt[match.end():right_end],
                )
            )
        return tuple(occurrences)

    def bind(self, prompt: str) -> BoundNumberPrompt:
        numbers = self.extract(prompt)
        registers = {number.register: number.value for number in numbers}
        return BoundNumberPrompt(
            prompt=prompt,
            numbers=numbers,
            registers=registers,
        )

    def bind_register_file(self, prompt: str) -> ExactRegisterFile:
        return ExactRegisterFile.from_prompt(prompt, bridge=self)


def _as_fraction(value: int | Decimal | Fraction) -> Fraction:
    if isinstance(value, bool):
        raise TypeError("Boolean values are not valid numeric ALU operands.")
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value, 1)
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ALUError("ALU operands must be finite.")
        return Fraction(value)
    raise TypeError("ALU operands must be int, Decimal, or Fraction values.")


def _terminating_fraction_decimal(value: Fraction) -> str | None:
    denominator = value.denominator
    twos = 0
    fives = 0
    while denominator % 2 == 0:
        denominator //= 2
        twos += 1
    while denominator % 5 == 0:
        denominator //= 5
        fives += 1
    if denominator != 1:
        return None

    scale = max(twos, fives)
    scaled_numerator = (
        value.numerator
        * (2 ** (scale - twos))
        * (5 ** (scale - fives))
    )
    if scale == 0:
        return str(scaled_numerator)

    sign = "-" if scaled_numerator < 0 else ""
    digits = str(abs(scaled_numerator)).rjust(scale + 1, "0")
    integer_part = digits[:-scale]
    fractional_part = digits[-scale:].rstrip("0")
    if not fractional_part:
        return sign + integer_part
    return sign + integer_part + "." + fractional_part


def format_exact_value(value: ExactValue) -> str:
    """Format exact terminating rationals as decimals; never round repeating ones."""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, Fraction):
        decimal = _terminating_fraction_decimal(value)
        if decimal is not None:
            return decimal
        return f"{value.numerator}/{value.denominator}"
    if isinstance(value, Decimal):
        if not value.is_finite():
            raise ALUError("Cannot format a non-finite Decimal result.")
        return format(value, "f")
    raise TypeError(f"Unsupported exact value type: {type(value).__name__}")


class ExactALU:
    """A small deterministic arithmetic engine using exact integer/rational math."""

    def __init__(
        self,
        *,
        sqrt_precision: int = DEFAULT_SQRT_PRECISION,
        max_power_exponent: int = MAX_POWER_EXPONENT,
        max_result_bits: int = MAX_RESULT_BITS,
    ) -> None:
        if isinstance(sqrt_precision, bool) or not isinstance(sqrt_precision, int):
            raise TypeError("sqrt_precision must be an integer.")
        if sqrt_precision < 2:
            raise ValueError("sqrt_precision must be at least 2.")
        if isinstance(max_power_exponent, bool) or not isinstance(max_power_exponent, int):
            raise TypeError("max_power_exponent must be an integer.")
        if max_power_exponent < 1:
            raise ValueError("max_power_exponent must be positive.")
        if isinstance(max_result_bits, bool) or not isinstance(max_result_bits, int):
            raise TypeError("max_result_bits must be an integer.")
        if max_result_bits < 64:
            raise ValueError("max_result_bits must be at least 64.")
        self.sqrt_precision = sqrt_precision
        self.max_power_exponent = max_power_exponent
        self.max_result_bits = max_result_bits

    def execute(
        self,
        operation: ALUOperation | str,
        left: int | Decimal | Fraction,
        right: int | Decimal | Fraction | None = None,
    ) -> ALUResult:
        try:
            op = operation if isinstance(operation, ALUOperation) else ALUOperation(str(operation).upper())
        except ValueError as exc:
            raise ALUError(f"Unsupported ALU operation: {operation!r}") from exc

        a = _as_fraction(left)
        if op is ALUOperation.SQRT:
            if right is not None:
                raise ALUError("SQRT accepts exactly one operand.")
            if a < 0:
                raise ALUError("SQRT is undefined for negative real operands.")
            numerator_root = math.isqrt(a.numerator)
            denominator_root = math.isqrt(a.denominator)
            if numerator_root * numerator_root == a.numerator and denominator_root * denominator_root == a.denominator:
                value: ExactValue = Fraction(numerator_root, denominator_root)
                return ALUResult(op, value, True, format_exact_value(value))
            with localcontext() as context:
                context.prec = self.sqrt_precision
                decimal_input = Decimal(a.numerator) / Decimal(a.denominator)
                approximate = decimal_input.sqrt()
            return ALUResult(
                op,
                approximate,
                False,
                format_exact_value(approximate),
                note=f"Non-terminating square root rounded to {self.sqrt_precision} significant digits.",
            )

        if right is None:
            raise ALUError(f"{op.value} requires two operands.")
        b = _as_fraction(right)

        if op is ALUOperation.ADD:
            value = a + b
        elif op is ALUOperation.SUB:
            value = a - b
        elif op is ALUOperation.MUL:
            value = a * b
        elif op is ALUOperation.DIV:
            if b == 0:
                raise ALUError("Division by zero is not allowed.")
            value = a / b
        elif op is ALUOperation.MOD:
            if b == 0:
                raise ALUError("Modulo by zero is not allowed.")
            value = a % b
        elif op is ALUOperation.POW:
            if b.denominator != 1:
                raise ALUError("POW requires an integer exponent for exact real arithmetic.")
            exponent = b.numerator
            if abs(exponent) > self.max_power_exponent:
                raise ALUError(
                    f"Exponent magnitude exceeds the configured limit {self.max_power_exponent}."
                )
            if a == 0 and exponent < 0:
                raise ALUError("Zero cannot be raised to a negative exponent.")
            estimated_bits = max(a.numerator.bit_length(), a.denominator.bit_length(), 1) * abs(exponent)
            if estimated_bits > self.max_result_bits:
                raise ALUError(
                    f"Power result would exceed the {self.max_result_bits}-bit safety limit."
                )
            value = a ** exponent
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > self.max_result_bits:
                raise ALUError(
                    f"Power result exceeds the {self.max_result_bits}-bit safety limit."
                )
        elif op is ALUOperation.EQ:
            value = a == b
        elif op is ALUOperation.LT:
            value = a < b
        elif op is ALUOperation.GT:
            value = a > b
        else:
            raise ALUError(f"Operation {op.value} is not implemented.")

        return ALUResult(op, value, True, format_exact_value(value))


__all__ = [
    "ALUError",
    "ALUOperation",
    "ALUResult",
    "BoundNumberPrompt",
    "ExactALU",
    "ExactRegisterFile",
    "NumberParseError",
    "ParsedNumber",
    "RegisterCapacityError",
    "TextALUNumberBridge",
    "format_exact_value",
]
