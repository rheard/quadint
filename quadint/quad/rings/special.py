from __future__ import annotations

from math import gcd as igcd
from typing import TYPE_CHECKING, ClassVar

from sympy.polys.domains import ZZ

from quadint.quad.rings.base import (
    QuadraticRing,
    _NeighborhoodSearch,
    _round_div,
    _split_uv,
)

if TYPE_CHECKING:
    from quadint.quad.int import QuadInt


class DualRing(QuadraticRing):
    """
    Handle overrides for D=0, dual integer solutions

    While the general algorith in RealNormEuclidRing will find a solution for D=0,
        it does not take into account that the ε part is not part of the norm,
        so is not relevant in the division algorithm.

    This class will solve division for the real part while trying to minimize the ε part.
    """

    SUPPORTS_DIVISION: ClassVar[bool] = True

    @classmethod
    def accept_override(cls, D: int, den: int, default_den: int) -> bool:  # ruff: ignore[unused-class-method-parameter]
        """Should this class be used for the given values?"""
        return D == 0

    def divmod(self, x: QuadInt, y: QuadInt) -> tuple[QuadInt, QuadInt]:
        """Division with D=0"""
        self._check_ring(x, y)
        # In dual numbers, (c + dε) is invertible iff c != 0.
        n = y.a
        num = x

        if n == 0:
            # A multiple of ε only has multiples with no real part, so there is no remainder to make small
            raise ZeroDivisionError("division by a multiple of ε, which is a zero divisor (exact_div still works)")

        A0 = _round_div(num.a, n)  # so x % y only depends on x's class mod y (see _round_div)

        c, d = y.a, y.b

        def B0_for_A(A: int) -> int:
            return _round_div(x.b - A * d, c)

        # Lexicographic "small remainder": minimize real remainder first, then ε remainder.
        def score_for_AB(A: int, B: int) -> tuple[int, ...]:
            r0 = x.a - A * c
            r1 = x.b - A * d - B * c
            return r0 * r0, r1 * r1

        # The best of A0 +/- 1, each with B0_for_A(A) +/- 1
        best_a, best_b = _NeighborhoodSearch(
            A0=A0,
            B0_for_A=B0_for_A,
            score_for_AB=score_for_AB,
            den=self.den,
        ).expand_to(1)

        q = x._make(best_a, best_b)
        r = x - q * y
        return q, r

    def exact_div(self, x: QuadInt, y: QuadInt) -> QuadInt | None:
        """
        Exact division, where a multiple of ε (a zero divisor, since ε**2 == 0) can divide too.

        (e + f*ε) * (q0 + q1*ε) == e*q0 + (e*q1 + f*q0)*ε, so when e != 0 there is at most one quotient, which the
            general formula finds. But f*ε only has the multiples f*q0*ε: it divides x when x has no real part and
            f divides x's ε part, and then q1 could be anything, so this picks 0, which makes q the plain integer x/y
            (like 6ε / 2ε == 3).

        Returns:
            QuadInt | None: A quotient q with x == q*y, or None if there is none.
        """
        self._check_ring(x, y)
        if y.a or not y.b:
            return super().exact_div(x, y)  # which also raises ZeroDivisionError for y == 0

        q, r = divmod(x.b, y.b)
        return x._make(q, 0) if x.a == 0 and r == 0 else None


class SplitRing(QuadraticRing):
    """
    Handle overrides for D=1, split integer solutions

    This class performs division in the split (u, v) coordinates (where multiplication
        is component-wise), choosing a quotient that reduces both components and yields a
        more stable, integer-like remainder.

    This structural shortcut is only possible with D=1 (because Z[sqrt(1)]... well, splits.)
    """

    SUPPORTS_DIVISION: ClassVar[bool] = True

    @classmethod
    def accept_override(cls, D: int, den: int, default_den: int) -> bool:  # ruff: ignore[unused-class-method-parameter]
        """Should this class be used for the given values?"""
        return D == 1

    def divmod(self, x: QuadInt, y: QuadInt) -> tuple[QuadInt, QuadInt]:
        """Division with D=1"""
        self._check_ring(x, y)
        u1, v1 = _split_uv(x)
        u2, v2 = _split_uv(y)

        # Division by zero divisor (u2==0 or v2==0) is not well-defined.
        if u2 == 0 or v2 == 0:
            raise ZeroDivisionError("division by zero divisor in split-complex integers (a=±b)")

        # Rounded so that x % y only depends on x's class mod y (see _round_div)
        qu0 = _round_div(u1, u2)
        qv0 = _round_div(v1, v2)

        def B0_for_A(A: int) -> int:  # ruff: ignore[unused-function-parameter]
            return qv0

        def score_for_AB(A: int, B: int) -> tuple[int, ...]:
            # remainder in (u,v)
            ru = u1 - A * u2
            rv = v1 - B * v2
            return (ru * ru + rv * rv,)

        # We only need qu ≡ qv (mod 2) when self.den is odd (in practice: self.den==1),
        # because we later divide (qu±qv)*self.den by 2.
        parity_den = 2 if self.den == 1 else 1

        # The best of qu0 +/- 1 and qv0 +/- 1 (those with qu ≡ qv (mod 2), when den=1)
        best_qu, best_qv = _NeighborhoodSearch(
            A0=qu0,
            B0_for_A=B0_for_A,
            score_for_AB=score_for_AB,
            den=parity_den,
        ).expand_to(1)

        # Convert back: a = den*(qu+qv)/2, b = den*(qu-qv)/2
        q = self._uv_to_ab(best_qu, best_qv)

        r = x - q * y
        return q, r

    def _uv_to_ab(self, u: int, v: int) -> QuadInt:
        """Convert split coordinates (u, v) back to stored numerator coordinates (a, b)."""
        # _split_uv: u = (a+b)/den, v = (a-b)/den
        # Inverse: a = den*(u+v)/2, b = den*(u-v)/2
        s = u + v
        t = u - v
        return self((s * self.den) // 2, (t * self.den) // 2)

    def exact_div(self, x: QuadInt, y: QuadInt) -> QuadInt | None:
        """
        Exact division in split coordinates, where it is componentwise (handles zero-norm divisors).

        A zero divisor y (u2 == 0 or v2 == 0) still divides x when x is 0 in that component too,
            but then that component of the quotient could be anything, so this picks one.

        Returns:
            QuadInt | None: A quotient q with x == q*y, or None if there is none.

        Raises:
            ZeroDivisionError: If y is 0.
        """
        self._check_ring(x, y)
        u1, v1 = _split_uv(x)
        u2, v2 = _split_uv(y)

        if u2 == 0 and v2 == 0:
            raise ZeroDivisionError("division by zero")

        if u2 == 0 or v2 == 0:
            # Taking the free component equal to the other one keeps the den=1 parity rule (u == v mod 2),
            #   and makes q the plain integer x/y whenever there is one, e.g. (3 + 3j) / (1 + j) == 3.
            n, d, x_zero = (v1, v2, u1) if u2 == 0 else (u1, u2, v1)
            q, r = divmod(n, d)
            return self._uv_to_ab(q, q) if x_zero == 0 and r == 0 else None

        qu, ru = divmod(u1, u2)
        qv, rv = divmod(v1, v2)
        if ru != 0 or rv != 0:
            return None

        # Parity check for den=1
        if self.den == 1 and ((qu ^ qv) & 1):
            return None

        return self._uv_to_ab(qu, qv)

    def _split_gcd(self, u1: int, v1: int, u2: int, v2: int) -> tuple[int, int] | None:
        """
        GCD in split coordinates, or None if there is none, which only happens with den=1.

        In Z*Z (den=2) it is (gu, gv), the componentwise gcd. With den=1, d divides x when x's componentwise quotient
            by d has both parts odd or both even. Odd factors keep parities, so beyond Z*Z only the powers of 2
            matter: if those in d's parts are 2**s and 2**t, and in x's 2**s2 and 2**t2, d divides x only if
            s == s2 exactly when t == t2. Let gu and gv have 2**ku and 2**kv, and x be an input with s2 == ku. A
            common divisor with s == ku has t == t2 >= kv, so t == kv, and the same goes with u and v swapped. So
            every common divisor has (s, t) == (ku, kv), or s < ku and t < kv, and divides (gu, gv), which is the
            gcd when it divides both inputs.

            When it does not, neither does anything with (ku, kv), so as a divisor's parts are both odd or both even,
            the common divisors are those with s == t == 0, or 0 < s < ku and 0 < t < kv. The greatest would need
            powers of 2 that are the same as or both larger than every other's, so there is one only when there is
            one (s, t) of the second kind at most: none when min(ku, kv) == 1, and only (1, 1) when ku == kv == 2.
            Both are at least 1 there, since an input with an odd u has an odd v, so gu and gv are both odd or both
            even, and odd ones divide both inputs.

        Returns:
            tuple[int, int] | None: The gcd's split coordinates, neither negative, or None if there is no gcd.
        """
        gu = igcd(u1, u2)
        gv = igcd(v1, v2)
        # With den=1, (0, gv) is the gcd when both u are 0: those inputs have even v, and a common divisor with a
        #   u that is not 0 has even quotients of both v, and so of gv (and the same goes with u and v swapped)
        if self.den != 1 or not gu or not gv:
            return gu, gv

        if not (((u1 // gu) ^ (v1 // gv)) & 1 or ((u2 // gu) ^ (v2 // gv)) & 1):
            return gu, gv

        ku = (gu & -gu).bit_length() - 1
        kv = (gv & -gv).bit_length() - 1
        if min(ku, kv) == 1:
            return gu >> ku, gv >> kv
        if ku == kv == 2:
            return gu >> 1, gv >> 1
        return None

    def gcd(self, a: QuadInt, b: QuadInt) -> QuadInt:
        """
        GCD in split coordinates, where multiplication is componentwise.

        With den=2 this ring is Z*Z, where every two elements have a gcd. With den=1 it is the (u, v) with
            u == v (mod 2), and some have none: 6 + 2j and 8 are (8, 4) and (8, 8), and 3 + j and 2, which are (4, 2)
            and (2, 2), both divide both, but no common divisor is a multiple of both.

        Returns:
            QuadInt: The gcd's canonical associate, like QuadraticRing.gcd's.

        Raises:
            ValueError: If den=1 and a and b have no greatest common divisor.
        """
        self._check_ring(a, b)
        u1, v1 = _split_uv(a)
        u2, v2 = _split_uv(b)

        g = self._split_gcd(u1, v1, u2, v2)
        if g is None:
            raise ValueError(
                f"{a} and {b} have no greatest common divisor in {self!r}: "
                "none of their common divisors is a multiple of all the others",
            )

        gu, gv = g
        return self._uv_to_ab(gu, gv)._canonical_associate()

    def xgcd(self, a: QuadInt, b: QuadInt) -> tuple[QuadInt, QuadInt, QuadInt]:
        """Extended GCD in split coordinates (den=2 only; den=1 ring is not a PID)."""
        self._check_ring(a, b)
        if self.den == 1:
            raise NotImplementedError(
                "xgcd not supported for D=1 den=1 (ring has zero divisors and is not a PID); use gcd() instead",
            )

        u1, v1 = _split_uv(a)
        u2, v2 = _split_uv(b)

        su, tu, gu = ZZ.gcdex(u1, u2)
        sv, tv, gv = ZZ.gcdex(v1, v2)

        # For den=2, no parity constraint on (u, v) — the ring IS Z*Z.
        return self._canonicalize_bezout_result(
            self._uv_to_ab(int(gu), int(gv)),
            self._uv_to_ab(int(su), int(sv)),
            self._uv_to_ab(int(tu), int(tv)),
        )
