# Exact Text-to-ALU Bridge (Research Module)

**Status:** Standalone deterministic utility in an isolated feature branch. It is not yet connected to the language-model controller or generation pipeline.

## What is implemented

- Extracts integer, dot-decimal and scientific-notation literals from English/Hindi/Assamese text where the numerals are written using decimal digits.
- Supports Western thousands grouping (for example `1,234,567`) and Indian grouping (for example `12,34,567`).
- Preserves each literal's original text, normalized value, character offsets and short left/right text context.
- Binds the first 32 occurrences in textual order to fixed registers `R0..R31`.
- Uses exact Python integer/rational arithmetic for integer and decimal inputs. Decimal strings are converted to exact fractions; this avoids float64 rounding in multi-step arithmetic.
- Provides ADD, SUB, MUL, DIV, MOD, integer POW, SQRT, EQ, LT and GT.
- Formats terminating rational values as exact decimals (e.g. 3/10 → 0.3); repeating rational values stay exact fractions (e.g. 1/3).
- Uses an explicit approximation marker for irrational square roots; the caller can distinguish exact from approximate results.
- Applies prompt length, numeric literal, exponent, register-count and power-result bounds to avoid accidental unbounded work.

## Deliberate limits

1. Number extraction is not semantic understanding. The bridge does **not** decide that two values mean “box count” and “unit price” solely from their order.
2. The bridge does **not** infer arithmetic operations from arbitrary prose. A controller or verified operation-plan head must explicitly choose the operation and source registers.
3. The surrounding text is retained as lexical context, not converted into embeddings and not used as a semantic guarantee.
4. Dot-decimal notation is accepted. Ambiguous comma-decimal forms such as `1,23` are rejected; commas are accepted only as valid Western/Indian grouping.
5. Dates, phone numbers, identifiers, currency units, percentages, measurements and locale-specific numeric spellings may require a typed semantic parser before execution.
6. `SQRT` is exact for perfect rational squares; otherwise it returns a Decimal approximation with `ALUResult.exact == False`.
7. The register file stores exact values, not float64. This is intentional: float64 cannot represent every integer above 2^53, and multiplication can exceed that range even when both operands are 15-digit values.

## Example API flow

```python
from qmini.neuro_symbolic import ExactALU, TextALUNumberBridge

prompt = "A shop has 78493 boxes and each box costs 91284 rupees."
bridge = TextALUNumberBridge()
registers = bridge.bind_register_file(prompt)

result = registers.execute(
    ExactALU(),
    operation="MUL",
    src1="R0",
    src2="R1",
    dst="R2",
)

assert result.exact
assert result.formatted == "7165155012"
```

The caller, not the extractor, supplies the operation. This prevents a numeric string's position from being confused with its role.

## Integration gates

Before wiring into a model:
- define a typed operation-plan schema with source register, destination register, operation and provenance;
- test number-role binding separately from digit extraction;
- require verifier checks before any external/user-facing ALU result is emitted;
- add checkpoint/state serialization for register contents and instruction history;
- connect controller routing behind a disabled-by-default ablation flag;
- test malformed prompts, locale ambiguity, overflow/resource caps and exact replay determinism.
