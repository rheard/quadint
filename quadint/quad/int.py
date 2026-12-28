from __future__ import annotations

import sys

from math import gcd, isqrt
from typing import TYPE_CHECKING, ClassVar, Final, Iterator  # ruff: ignore[deprecated-import]

from sympy import factorint, isprime

if TYPE_CHECKING:
    from quadint.quad.rings import Factorization, QuadraticRing

# CPython hashes a complex as hash(real) + sys.hash_info.imag * hash(imag), wrapped to a signed machine word
_HASH_IMAG: int = sys.hash_info.imag
_HASH_WORD: int = 1 << sys.hash_info.width


def _compact_key(w_: QuadInt) -> tuple[int, int, int, int, int, int]:
    """
    Order the associates of a real quadratic integer, most compact first.

    For w = (a + b*sqrt(D)) / den, the sum of its two embeddings' sizes is
        |a + b*sqrt(D)|/den + |a - b*sqrt(D)|/den == 2*max(|a|, |b|*sqrt(D))/den, compared here through its square.
        Along the associates w*unit**k that sum is convex in k, so walking downhill from anywhere finds the smallest.
        Ties go to a positive a, and then a positive b.

    Returns:
        tuple: The sort key.
    """
    abs_a = abs(w_.a)
    abs_b = abs(w_.b)
    return max(w_.a * w_.a, w_.ring.D * w_.b * w_.b), max(abs_a, abs_b), abs_a, abs_b, -w_.a, -w_.b


class QuadInt:
    """
    Element of a specific QuadraticRing.

    Stored as numerators a,b for (a + b*sqrt(D)) / den.
    """

    __slots__ = ("ring", "a", "b")

    # The hash comes from these, and values are shared (a cached fundamental unit or principal generator, the
    #   elements of a factorization), so they can't change after __init__. Compiled, mypyc gives Final attributes no
    #   setter, so assigning one raises AttributeError. Run from source, only a type checker catches it.
    ring: Final[QuadraticRing]
    a: Final[int]
    b: Final[int]

    SYMBOL: ClassVar[str] = "*sqrt({D})"
    DEFAULT_RING: ClassVar[QuadraticRing | None] = None

    # (a, b)^T = M * (x, y)^T
    BASIS_TO_INTERNAL: ClassVar[tuple[tuple[int, int], tuple[int, int]]] = ((1, 0), (0, 1))
    # (x, y)^T = (N * (a, b)^T) / INTERNAL_TO_BASIS_DEN
    INTERNAL_TO_BASIS: ClassVar[tuple[tuple[int, int], tuple[int, int]]] = ((1, 0), (0, 1))
    INTERNAL_TO_BASIS_DEN: ClassVar[int] = 1

    # skip_basis isn't keyword-only, so that _make can pass it positionally (see there)
    def __init__(self, a: int = 0, b: int = 0, ring: QuadraticRing | None = None, skip_basis: bool = False):  # ruff: ignore[boolean-annotated-positional-parameter, boolean-positional-parameter-default]
        """Init and validate the integer works for this ring"""
        ring = ring or self.DEFAULT_RING
        if ring is None:
            raise ValueError("A ring must be specified in some form to use a quadratic integer!")

        self.ring = ring
        if not skip_basis:
            a, b = self._basis_to_internal(int(a), int(b))
        else:
            a, b = int(a), int(b)

        self.a, self.b = a, b

        den = self.ring.den
        if den == 2 and ((self.a ^ self.b) & 1):
            raise ValueError("For den=2, a and b must have the same parity")

    def __init_subclass__(cls, *args: tuple, **kwargs: dict):
        """Register a subclass with the ring if it is defined"""
        super().__init_subclass__(*args, **kwargs)
        ring = getattr(cls, "DEFAULT_RING", None)
        if ring is not None:
            ring.DEFAULT_KLASS = cls

    def _make(self, a: int, b: int):
        """Construct a new value of *this* conceptual type from internal numerators a,b."""
        # Every arithmetic result is built here. self.__class__ is only known at runtime, so compiled, calling it is an
        #   ordinary Python call that boxes a and b, but naming the class lets mypyc call its native constructor. So an
        #   exact QuadInt gets that (complexint overrides this to do the same), and other subclasses the general call.
        if type(self) is QuadInt:
            return QuadInt(a, b, self.ring, True)  # ruff: ignore[boolean-positional-value-in-call]

        # Matching skip_basis up by name would cost about a fifth of a + b, compiled or not, so it goes positionally
        return self.__class__(a, b, self.ring, True)  # ruff: ignore[boolean-positional-value-in-call]

    @property
    def zero(self) -> QuadInt:
        """Additive identity (0)."""
        return self._make(0, 0)

    @property
    def one(self) -> QuadInt:
        """Multiplicative identity (1)."""
        return self._make(self.ring.den, 0)

    @property
    def units(self) -> tuple[QuadInt, ...]:
        """
        Return the torsion units (roots of unity) in this order.

        Notes:
            This intentionally returns a finite subgroup only. In real quadratic rings
            (D >= 0), the full unit group is infinite; here we expose just the torsion
            part (typically `{±1}` except for D=1) because it is what factorization normalization needs.
            (_canonical_associate also walks through powers of the fundamental unit.)
        """
        one = self.one

        if self.ring.D == -1 and self.ring.den == 1:
            i = self._make(0, 1)
            return one, -one, i, -i

        if self.ring.D == 1:
            j_ = self._make(0, self.ring.den)
            return one, -one, j_, -j_

        if self.ring.D == -3 and self.ring.den == 2:
            w = self._make(-1, 1)
            return one, -one, w, -w, w * w, -(w * w)

        return one, -one

    def _canonical_associate(self) -> QuadInt:
        """
        Return the canonical representative among this element's associates, for stable gcd and generator output.

        It always has a positive leading coefficient: a > 0, or a == 0 and b > 0. So plain integers come out positive,
            and every unit comes out as 1. Beyond that:

        * Z[i] and Z[w] have more units, and there it is the associate in the first quadrant (a > 0 and b >= 0),
            or for Z[w] the first sextant: 0 <= arg < 60 degrees, which is 0 <= b < a (and 0 <= y < x for x + y*w).
        * Split-complex integers multiply componentwise in u = (a + b)/den and v = (a - b)/den, with units (+/-1, +/-1),
            so there it is the associate with u, v >= 0, which is |b| <= a.
        * Real rings have infinitely many units (every power of the fundamental unit), and there this first walks
            through them to the most compact associate (see _compact_key).

        Returns:
            QuadInt: The canonical associate.
        """
        D = self.ring.D
        if D > 1 and self and isqrt(D) ** 2 != D:
            # The size max(a**2, D*b**2) is strictly convex along self*unit**k (see _compact_key), so walk downhill.
            #   At most one neighbor can tie with the smallest size, and _compact_key settles that tie and the sign.
            unit = self.ring.fundamental_unit()
            best = tied = self
            size = max(self.a * self.a, D * self.b * self.b)
            for step in (unit, ~unit):
                while True:
                    nxt = best * step
                    nxt_size = max(nxt.a * nxt.a, D * nxt.b * nxt.b)
                    if nxt_size < size:
                        best = tied = nxt
                        size = nxt_size
                        continue

                    if nxt_size == size:
                        tied = nxt

                    break

            return min((best, -best, tied, -tied), key=_compact_key)

        # Otherwise exactly one torsion-unit multiple of a nonzero element is in the region described above. Multiplying
        #   by a unit only moves the numerators around, so this moves them until they land there.
        if not self:
            return self  # zero, whose only associate is itself

        a, b = self.a, self.b
        if D == -1 and self.ring.den == 1:
            while not (a > 0 and b >= 0):
                a, b = -b, a  # times i, a quarter turn
        elif D == -3 and self.ring.den == 2:
            while not 0 <= b < a:
                a, b = (a - 3 * b) // 2, (a + b) // 2  # times (1 + sqrt(-3))/2, a sixth of a turn
        else:
            if D == 1 and abs(b) > abs(a):
                a, b = b, a  # times j, in the split-complex integers
            if a < 0 or (a == 0 and b < 0):
                a, b = -a, -b  # times -1

        return self._make(a, b)

    def _from_obj(self, n: complex | int | float | QuadInt):
        """Make a QuadInt on the current ring from a given object"""
        if isinstance(n, (int, float)):
            a = int(n)
            b = 0
        elif isinstance(n, complex):
            if self.ring.D != -1 or self.ring.den != 1:
                raise TypeError("Cannot mix QuadInt from different rings")

            a = int(n.real)
            b = int(n.imag)
        elif isinstance(n, QuadInt):
            if n.ring is not self.ring:
                raise TypeError("Cannot mix QuadInt from different rings")

            return n
        else:
            return NotImplemented

        # The only time b is not 0 is if self.den is 1 anyway... No need to multiply
        return self._make(a * self.ring.den, b)

    def assert_same_ring(self, other: QuadInt) -> None:
        """Raise an error if other is not in the same ring as self"""
        if self.ring is not other.ring:
            raise TypeError("Cannot mix QuadInt from different rings")

    def _coerce(self, x: complex | int | float | QuadInt, method: str) -> QuadInt:
        """Return x as an element of this ring, or raise TypeError naming `method` (operators return NotImplemented)."""
        if isinstance(x, (int, float, complex)):
            x = self._from_obj(x)

        if not isinstance(x, QuadInt):
            raise TypeError(f"unsupported type for {method}: {type(x).__name__!r}")

        self.assert_same_ring(x)
        return x

    def conjugate(self) -> QuadInt:
        """(a + b√D)/den -> (a - b√D)/den."""
        return self._make(self.a, -self.b)

    # region Basis vector operations
    @classmethod
    def _internal_to_basis(cls, a: int, b: int) -> tuple[int, int]:
        """Convert from internal a and b coords to basis coords"""
        (n00, n01), (n10, n11) = cls.INTERNAL_TO_BASIS
        den = cls.INTERNAL_TO_BASIS_DEN
        x_num = n00 * a + n01 * b
        y_num = n10 * a + n11 * b

        qX, rX = divmod(x_num, den)
        qY, rY = divmod(y_num, den)
        if rX or rY:
            raise ArithmeticError("Internal coordinates do not map cleanly to declared basis")

        return qX, qY

    @classmethod
    def _basis_to_internal(cls, x: int, y: int) -> tuple[int, int]:
        """Convert from basis coords to internal a and b coords"""
        (m00, m01), (m10, m11) = cls.BASIS_TO_INTERNAL
        return m00 * x + m01 * y, m10 * x + m11 * y

    @property
    def basis(self) -> tuple[int, int]:
        """The number in the basis vector"""
        return self._internal_to_basis(self.a, self.b)

    @property
    def basis_a(self) -> int:
        """a in the basis vector"""  # ruff: ignore[docstring-starts-with-lowercase-letter]
        (n00, n01), _ = self.INTERNAL_TO_BASIS
        den = self.INTERNAL_TO_BASIS_DEN
        x_num = n00 * self.a + n01 * self.b

        return x_num // den

    @property
    def basis_b(self) -> int:
        """b in the basis vector"""  # ruff: ignore[docstring-starts-with-lowercase-letter]
        _, (n10, n11) = self.INTERNAL_TO_BASIS
        den = self.INTERNAL_TO_BASIS_DEN
        y_num = n10 * self.a + n11 * self.b

        return y_num // den

    # endregion

    def __add__(self, other: complex | int | float | QuadInt):
        if isinstance(other, (int, float)):
            # Without making an element of other: n is (n*den)/den, with a float truncated the way _from_obj does
            return self._make(self.a + int(other) * self.ring.den, self.b)

        if isinstance(other, complex):
            other = self._from_obj(other)

        if isinstance(other, QuadInt):
            self.assert_same_ring(other)
            return self._make(self.a + other.a, self.b + other.b)

        return NotImplemented

    def __radd__(self, other: int | float | complex):
        return self.__add__(other)

    def __sub__(self, other: complex | int | float | QuadInt):
        if isinstance(other, (int, float)):
            return self._make(self.a - int(other) * self.ring.den, self.b)

        if isinstance(other, complex):
            other = self._from_obj(other)

        if isinstance(other, QuadInt):
            self.assert_same_ring(other)
            return self._make(self.a - other.a, self.b - other.b)

        return NotImplemented

    def __rsub__(self, other: int | float | complex):
        return self.__neg__().__add__(other)

    def __neg__(self):
        return self._make(-self.a, -self.b)

    def __pos__(self):
        return self._make(self.a, self.b)

    def __invert__(self):
        norm = abs(self)
        if norm == 1:
            return self.conjugate()
        if norm == -1:
            return -self.conjugate()
        raise ValueError(f"{self} is not a unit")

    def __mul__(self, other: complex | int | float | QuadInt):
        if isinstance(other, (int, float)):
            n = int(other)
            return self._make(self.a * n, self.b * n)

        if isinstance(other, complex):
            other = self._from_obj(other)

        if isinstance(other, QuadInt):
            self.assert_same_ring(other)

            # Numerator algebra:
            # (a+b√D)(c+d√D) = (ac + bdD) + (ad+bc)√D
            # But values are /den. If both are (..)/den then product is (..)/den^2.
            # We keep representation /den by dividing numerator by den once:
            # (xy)/den^2 == (xy/den)/den  -> require xy divisible by den.
            den = self.ring.den

            a1, b1 = self.a, self.b
            a2, b2 = other.a, other.b

            a_out = a1 * a2 + b1 * b2 * self.ring.D
            b_out = a1 * b2 + a2 * b1

            if den != 1:
                a_out, rA = divmod(a_out, den)
                b_out, rB = divmod(b_out, den)
                if rA != 0 or rB != 0:
                    raise ArithmeticError("Non-integral product; check ring parameters / parity")

            return self._make(a_out, b_out)

        return NotImplemented

    def __rmul__(self, other: int | float | complex):
        return self.__mul__(other)

    # Not just `exp: float`, since mypyc would turn an int exponent into a double and lose every bit past 2**53
    def __pow__(self, exp: int | float, mod: complex | int | float | QuadInt | None = None):
        # The compiled build turns any other exponent away before getting here, so this has pure Python do the same,
        #   rather than take whatever int() takes, like '2'
        if not isinstance(exp, (int, float)):
            return NotImplemented

        if isinstance(mod, (int, float, complex)):
            mod = self._from_obj(mod)

        if mod is not None:
            if not isinstance(mod, QuadInt):
                return NotImplemented

            self.assert_same_ring(mod)

            if mod == 0:
                raise ZeroDivisionError("pow() 3rd argument cannot be 0")

        e = int(exp)
        ring = self.ring  # modular reductions go through ring._residue, which cannot fail where divmod gives up

        if e < 0:
            if mod is None:
                # x**-n is (x**-1)**n, which is only in the ring when x is a unit (then x**-1 is ~x). Anything else has
                #   x**-1 == conj(x) / N(x), a fraction, so it needs a modulus to work in instead, like Python's pow().
                if not self.is_unit:
                    raise ValueError("Negative powers of a non-unit need a modulus (its inverse isn't in the ring)")

                base = ~self
            else:
                # x^(-e) mod m == (x^{-1} mod m)^e mod m, where inv_mod has reduced x^{-1} mod m already
                base = self.inv_mod(mod)

            e = -e
        else:
            base = ring._residue(self, mod) if mod is not None else self

        # exponentiation by squaring, from the exponent's lowest set bit, so that no power multiplies by one
        if mod is None:
            if e < 2:
                return self.one if e == 0 else +base  # +base, so that x**1 is a new element, like every other power

            while not e & 1:
                base *= base
                e >>= 1

            result = base
            e >>= 1
            while e:
                base *= base
                if e & 1:
                    result *= base

                e >>= 1

            return result

        if e < 2:
            return ring._residue(self.one, mod) if e == 0 else base

        while not e & 1:
            base = ring._residue(base * base, mod)
            e >>= 1

        result = base
        e >>= 1
        while e:
            base = ring._residue(base * base, mod)
            if e & 1:
                result = ring._residue(result * base, mod)

            e >>= 1

        return result

    # region Euclidean-ish division (no Fraction; small neighborhood search in integer metric)
    def __divmod__(self, other: complex | int | float | QuadInt):
        """
        Euclidean division: the quotient q and remainder r with self == q*other + r, and r smaller than other.

        Smaller by the ring's Euclidean function: |N| in the norm-Euclidean rings (imaginary and real), a weighted |N|
            in Clark's D=69 and the Harper rings, and in the dual and split-complex integers, the size of their parts.
            The search for q starts from self / other with each part rounded (halves up), so r only depends on self
            modulo other (see _round_div).

        ring.supports_division() says which rings have it. The others raise NotImplementedError, as a Harper ring also
            can when no quotient reduces its weighted norm, and dividing by 0 (or a zero divisor of the dual or
            split-complex integers) raises ZeroDivisionError.

        Returns:
            tuple: The quotient and remainder of the division with other.
        """
        if isinstance(other, (int, float, complex)):
            other = self._from_obj(other)

        if not isinstance(other, QuadInt):
            return NotImplemented

        self.assert_same_ring(other)
        return self.ring.divmod(self, other)

    def __rdivmod__(self, other: int | float | complex):
        if isinstance(other, (int, float, complex)):
            new_other = self._from_obj(other)
            return new_other.__divmod__(self)

        return NotImplemented

    def __truediv__(self, other: complex | int | float | QuadInt):
        return self.__floordiv__(other)

    def __rtruediv__(self, other: int | float | complex):
        if isinstance(other, (int, float, complex)):
            new_other = self._from_obj(other)
            return new_other.__truediv__(self)

        return NotImplemented

    def __floordiv__(self, other: complex | int | float | QuadInt):
        # Not divmod(self, other), so an unsupported other gets its own __rfloordiv__ and a TypeError naming //
        qr = self.__divmod__(other)
        return qr if qr is NotImplemented else qr[0]

    def __rfloordiv__(self, other: int | float | complex):
        if isinstance(other, (int, float, complex)):
            new_other = self._from_obj(other)
            return new_other.__floordiv__(self)

        return NotImplemented

    def __mod__(self, other: complex | int | float | QuadInt):
        qr = self.__divmod__(other)
        return qr if qr is NotImplemented else qr[1]

    def __rmod__(self, other: int | float | complex):
        if isinstance(other, (int, float, complex)):
            new_other = self._from_obj(other)
            return new_other.__mod__(self)

        return NotImplemented

    def exact_div(self, divisor: complex | int | float | QuadInt) -> QuadInt | None:
        """Return q if y * q == self in this ring, else None."""
        return self.ring.exact_div(self, self._coerce(divisor, "exact_div"))

    def divides(self, x: complex | int | float | QuadInt) -> bool:
        """Return True iff self | x in this ring."""
        return self.ring.divides(self._coerce(x, "divides"), self)

    def xgcd(self, x: complex | int | float | QuadInt) -> tuple[QuadInt, QuadInt, QuadInt]:
        """Extended gcd (g, s, t) with s*self + t*x == g, in the principal ideal domains (see QuadraticRing.xgcd)."""
        return self.ring.xgcd(self, self._coerce(x, "xgcd"))

    def gcd(self, x: complex | int | float | QuadInt) -> QuadInt:
        """Greatest common divisor in the principal ideal domains (see QuadraticRing.xgcd)."""
        return self.ring.gcd(self, self._coerce(x, "gcd"))

    def inv_mod(self, mod: complex | int | float | QuadInt) -> QuadInt:
        """Return the modular inverse of self modulo mod (if it exists)."""
        return self.ring.inv_mod(self, self._coerce(mod, "inv_mod"))

    # endregion

    @property
    def is_unit(self) -> bool:
        """Is this a unit, an element with an inverse in its ring?"""
        return abs(abs(self)) == 1

    @property
    def is_irreducible(self) -> bool:
        """
        Is this irreducible in its quadratic order? That is, not 0 or a unit, and not a product of two non-units.

        For rings with explicit factorization support, this delegates to `factor_detail()`
            and checks whether the factorization contains exactly one irreducible factor.

        For rings without full factorization support, this still recognizes two
        standard norm-based certificates:

        * If `|N(self)|` is rational-prime, then `self` is irreducible.
        * If `|N(self)| == p**2` and the ring has no element of norm `p` or `-p`, then `self` is irreducible.

        Returns:
            bool: Is this quadratic integer irreducible?

        Raises:
            NotImplementedError: If irreducibility cannot be determined with the
                available ring algorithms.
        """
        if not self:
            return False

        abs_norm = abs(abs(self))
        if abs_norm == 1:
            return False

        if isprime(abs_norm):
            return True

        if self.ring.supports_factorization():
            factorization = self.factor_detail()
            total_factors = sum(factorization.primes.values())
            return total_factors == 1

        norm_factors = factorint(abs_norm)
        if len(norm_factors) == 1:
            p, exponent = next(iter(norm_factors.items()))
            if exponent == 2 and not self.ring.has_element_with_norm(p) and not self.ring.has_element_with_norm(-p):
                return True

        raise NotImplementedError("Irreducibility is not implemented for this ring")

    def __abs__(self) -> int:
        """
        N((a+b√D)/den) = (a^2 - D*b^2) / den^2

        Always an integer for valid ring elements.

        Returns:
            int: The norm for the ring.

        Raises:
            ArithmeticError: If there is a non-integral norm for the ring.
        """
        den = self.ring.den
        num = self.a * self.a - self.ring.D * self.b * self.b
        if den == 1:
            return num

        dd = den * den
        d, m = divmod(num, dd)
        if m != 0:
            raise ArithmeticError("Non-integral norm; check ring parameters / parity")
        return d

    @property
    def trace(self) -> int:
        """
        The trace, x + conj(x), which for (a+b√D)/den is 2*a/den.

        Always an integer for valid ring elements (with den=2, it is just a). Along with the norm abs(x), it gives the
            quadratic every element is a root of: x**2 - x.trace*x + abs(x) == 0.

        Returns:
            int: The trace.
        """
        return 2 * self.a // self.ring.den

    def factor(self) -> dict[QuadInt, int]:
        """Return a plain factor dict whose product is `self`."""
        return self.ring.factor(self)

    def factor_detail(self) -> Factorization:
        """Return structured `Factorization(unit, primes)` details."""
        return self.ring.factor_detail(self)

    def content(self) -> int:
        """Largest positive integer n such that x = n*y for some y in this ring."""
        # n divides x exactly when it divides both of x's coordinates in the integral basis 1, w (the ones ideals use,
        #   see _coords in ideal.py). With den == 1 those are a and b, and with den == 2 they are (a - b)/2 and b,
        #   since w = (1 + sqrt(D))/2 there. gcd(0, 0) == 0 covers x == 0.
        if self.ring.den == 1:
            return gcd(self.a, self.b)

        return gcd((self.a - self.b) // 2, self.b)

    def __index__(self) -> int:
        """Return an integer if this element is a plain integer (b == 0), else raise TypeError."""
        if self.b != 0:
            raise TypeError("cannot convert non-integer quadratic integer to int")
        return self.a // self.ring.den

    def __float__(self) -> float:
        """Return a float if this element is a plain integer (b == 0), else raise TypeError."""
        if self.b != 0:
            raise TypeError("cannot convert non-integer quadratic integer to float")
        return float(self.a // self.ring.den)

    def __complex__(self) -> complex:
        """Return a complex if this element is a Gaussian integer (D == -1, den == 1), else raise TypeError."""
        if self.ring.D != -1 or self.ring.den != 1:
            raise TypeError("cannot convert non-Gaussian quadratic integer to complex")
        return complex(self.a, self.b)

    def __bool__(self) -> bool:
        return self.a != 0 or self.b != 0

    def __iter__(self) -> Iterator[int]:
        return iter(self.basis)

    def __len__(self) -> int:
        return 2

    def __getitem__(self, idx: int) -> int:
        if idx == 0:
            return self.basis_a
        if idx == 1:
            return self.basis_b
        raise IndexError("Quadratic integer index out of range (valid: 0 or 1)")

    # No return type, like the operators: compiled, a NotImplemented returned as a declared bool would fail mypyc's
    #   conversion to bool and raise TypeError. A type this doesn't know gets NotImplemented, so that type's own
    #   __eq__ gets a turn, and a type built on quadint can equal a QuadInt on either side of ==.
    def __eq__(self, other: object):
        if isinstance(other, QuadInt):
            if self.ring is other.ring:
                return self.a == other.a and self.b == other.b

            # An integer equals the same int in every ring, and hashes like it, so it has to equal that integer in
            #   another ring too. Otherwise z == 1 == w with z != w, and a set of the three keeps one or two of them,
            #   depending on the order they go in. Other elements of different rings stay apart, as in arithmetic.
            return self.b == 0 and other.b == 0 and self.a * other.ring.den == other.a * self.ring.den

        # Python numbers compare exactly (unlike arithmetic, which truncates floats with int()), since anything equal
        #   has to hash the same too (see __hash__). Only the Gaussian integers reach past the real axis of complex.
        if isinstance(other, int):
            return self.b == 0 and self.a == other * self.ring.den

        if isinstance(other, (float, complex)):
            real, imag = other.real, other.imag
            if not (real.is_integer() and imag.is_integer()) or (imag and (self.ring.D != -1 or self.ring.den != 1)):
                return False

            return self.a == int(real) * self.ring.den and self.b == int(imag)

        return NotImplemented

    def __hash__(self) -> int:
        # Equal objects must hash the same, so hash like the Python numbers that __eq__ says these are equal to
        if self.b == 0:
            return hash(self.a // self.ring.den)

        if self.ring.D == -1 and self.ring.den == 1:
            # The complex hash, where -1 (reserved by CPython to signal an error) becomes -2
            h = (hash(self.a) + _HASH_IMAG * hash(self.b)) % _HASH_WORD
            if h >= _HASH_WORD // 2:
                h -= _HASH_WORD

            return -2 if h == -1 else h

        return hash((self.a, self.b, self.ring.D, self.ring.den))

    def __reduce__(self) -> tuple:
        # Rebuild through the constructor, from the basis coordinates it takes (mypyc would call it with no arguments)
        return self.__class__, (*self.basis, self.ring)

    def __repr__(self) -> str:
        den = self.ring.den

        parens = self.a != 0

        lead = "(" if parens else ""
        tail = ")" if parens else ""
        op = ("+" if parens else "") if self.b >= 0 else "-"
        a = self.a or ""
        b = abs(self.b)
        symbol = self.SYMBOL.format(D=self.ring.D)

        core = f"{lead}{a}{op}{b}{symbol}{tail}"
        return f"{core}/{den}" if den != 1 else core
