from __future__ import annotations

from typing import ClassVar

from quadint.quad import QuadInt, QuadraticRing

_ZI: QuadraticRing = QuadraticRing(-1)  # Gaussian integers


class complexint(QuadInt):
    """
    Represents a complex number with integer real and imaginary parts.

    Properties:
        real (int): The real component.
        imag (int): The imaginary component.
    """

    __slots__ = ()

    SYMBOL: ClassVar[str] = "j"
    DEFAULT_RING: ClassVar[QuadraticRing | None] = _ZI

    def _make(self, a: int, b: int):
        # The native constructor, for the most common results (see QuadInt._make)
        if type(self) is complexint:
            return complexint(a, b, self.ring, True)  # ruff: ignore[boolean-positional-value-in-call]

        return super()._make(a, b)

    @property
    def real(self) -> int:
        """Alias for complexint"""
        return self.a

    @property
    def imag(self) -> int:
        """Alias for complexint"""
        return self.b
