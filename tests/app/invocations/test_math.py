import pytest

from invokeai.app.invocations.math import DivideInvocation, IntegerMathInvocation


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [
        (7, 2, 3),
        (-7, 2, -3),
        (7, -2, -3),
        (-7, -2, 3),
        # Above 2**53 a float quotient can no longer represent every integer.
        (2**53 + 1, 1, 2**53 + 1),
        (-(2**53 + 1), 1, -(2**53 + 1)),
    ],
)
def test_integer_division_is_exact_and_truncates_toward_zero(a: int, b: int, expected: int) -> None:
    assert DivideInvocation(a=a, b=b).invoke(None).value == expected  # type: ignore[arg-type]
    assert IntegerMathInvocation(operation="DIV", a=a, b=b).invoke(None).value == expected  # type: ignore[arg-type]
