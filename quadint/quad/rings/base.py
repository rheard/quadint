from __future__ import annotations

import functools

from contextlib import suppress
from dataclasses import dataclass
from itertools import count
from math import isqrt, prod
from threading import RLock
from typing import TYPE_CHECKING, ClassVar, Final

from sympy import factorint, isprime
from sympy.solvers.diophantine.diophantine import diop_DN

from quadint.quad.ideal import ClassGroup, Ideal, _bezout_coefficients, _coords
from quadint.quad.int import QuadInt
from quadint.utils import _is_squarefree, _sqrt_mod_prime

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

# The d where QuadraticRing(-d) has class number one, which Baker, Heegner and Stark showed are the only ones. So these
#   are the imaginary PIDs, known without working out any class group.
_HEEGNER_D: set[int] = {1, 2, 3, 7, 11, 19, 43, 67, 163}


@dataclass(frozen=True, slots=True)
class Factorization:
    """x = unit * P1 * P2 * ... * Pk"""

    unit: QuadInt
    primes: dict[QuadInt, int]

    def __iter__(self) -> Iterator[QuadInt | dict[QuadInt, int]]:
        """Return unit and primes for tuple unpacking."""
        yield self.unit
        yield self.primes

    def __reduce__(self) -> tuple:
        # mypyc's default pickling would set the fields one at a time, which a frozen dataclass refuses
        return Factorization, (self.unit, self.primes)

    def prod(self) -> QuadInt:
        """Recreate the number using prod"""
        return prod((p**k for p, k in self.primes.items()), start=self.unit)


class PrimeIdealData:
    """
    A prime ideal over a rational prime, plus defining root data when available.

    If root is not None, then the ideal is represented as:

        P = (p, w - root)

    where w is the integral-basis generator:

        den == 1: w = sqrt(D)
        den == 2: w = (1 + sqrt(D)) / 2

    For odd unramified primes, root_p2 lazily lifts root from modulo p to modulo p**2.
    """

    __slots__ = ("ring", "p", "index", "ideal", "root")

    # The hash comes from all of these, and prime_ideals_data_over caches the records, so they can't change after
    #   __init__ (read-only compiled, as on QuadInt)
    ring: Final[QuadraticRing]
    p: Final[int]
    index: Final[int]
    ideal: Final[Ideal]
    root: Final[int | None]

    def __init__(
        self,
        *,
        ring: QuadraticRing,
        p: int,
        index: int,
        ideal: Ideal,
        root: int | None = None,
    ) -> None:
        """Create prime-ideal data."""
        self.ring = ring
        self.p = int(p)
        self.index = int(index)
        self.ideal = ideal
        self.root = None if root is None else int(root)

    @functools.cache
    def root_p2(self) -> int | None:
        """Return root lifted modulo p**2 when this prime ideal has such a lift."""
        if self.root is None:
            return None

        # Harper will only use odd, unramified split primes here.
        # For p == 2 or ramified primes, the simple Hensel lift is not valid/useful.
        if self.p == 2 or self.ring.discriminant() % self.p == 0:
            return None

        root = self.root
        p = self.p

        if self.ring.den == 1:
            # f(x) = x**2 - D
            f_root = root * root - self.ring.D
            f_prime_root = 2 * root
        else:
            # f(x) = x**2 - x + (1-D)//4
            c = (1 - self.ring.D) // 4
            f_root = root * root - root + c
            f_prime_root = 2 * root - 1

        # We want root_p2 = root + t*p, with f(root_p2) == 0 mod p**2.
        #
        # Since f(root + t*p) == f(root) + t*p*f'(root) mod p**2,
        # we need:
        #
        #     f(root)//p + t*f'(root) == 0 mod p
        error = f_root // p
        correction = -error * pow(f_prime_root % p, -1, p)
        return root + (correction % p) * p

    def residue_mod_p2(self, x: QuadInt) -> int:
        """Compute the residue mod self.root_p2"""
        root = self.root_p2()
        if root is None:
            raise ValueError("residue_mod_p2 requires an odd unramified split prime ideal")

        element = self.ring.from_obj(x)
        if element is NotImplemented:
            raise TypeError(f"Cannot coerce {type(x).__name__} into {self.ring!r}")

        if self.ring.den == 1:
            c0, c1 = element.a, element.b
        else:
            c0, c1 = (element.a - element.b) // 2, element.b

        mod = self.p * self.p
        return (c0 + c1 * root) % mod

    def __repr__(self) -> str:
        args = [
            f"ring={self.ring!r}",
            f"p={self.p!r}",
            f"index={self.index!r}",
            f"ideal={self.ideal!r}",
        ]

        if self.root is not None:
            args.append(f"root={self.root!r}")

        return f"PrimeIdealData({', '.join(args)})"

    def __eq__(self, other: object) -> bool:
        """Return True iff two prime-ideal records describe the same indexed prime ideal."""
        if not isinstance(other, PrimeIdealData):
            return False

        return (
            self.ring is other.ring
            and self.p == other.p
            and self.index == other.index
            and self.ideal == other.ideal
            and self.root == other.root
        )

    def __hash__(self) -> int:
        """Hash the immutable identity of this prime-ideal record."""
        return hash(
            (
                self.ring,
                self.p,
                self.index,
                self.ideal.hnf,
                self.root,
            ),
        )


def _check_den(den: int, D: int) -> int:
    """Validate and return the ring denominator for D."""
    den0 = int(den)
    if den0 not in (1, 2):
        raise ValueError(f"den must be 1 or 2, got {den0!r}")

    # (1 + sqrt(D))/2 squared is (D + 1 + 2*sqrt(D))/4, which is only back in the ring when D % 4 == 1.
    #   Nothing is lost: every quadratic order is Z[sqrt(D)] (den=1) or Z[(1 + sqrt(D))/2] with D % 4 == 1 (den=2).
    if den0 == 2 and D % 4 != 1:
        raise ValueError(f"den=2 needs D % 4 == 1, otherwise it is not closed under multiplication (got D={D})")

    return den0


def _round_div(n: int, d: int) -> int:
    """
    Return the integer nearest to n/d, where halves round up (toward +infinity): floor(n/d + 1/2).

    Unlike rounding halves away from zero, that commutes with adding an integer to n/d. Every division centers its
        quotient search on these, and anything else it uses to choose is relative to that center, so shifting x by a
        multiple of y shifts the quotient and leaves the very same remainder: x % y only depends on x's class mod y.

    Returns:
        int: The rounded quotient.
    """
    if d < 0:
        n, d = -n, -d

    return (n + d // 2) // d  # floor((n + d/2) / d), even for odd d, since n is an integer


def _nearest_quotient(x: QuadInt, y: QuadInt) -> QuadInt:
    """
    Return a ring element near x / y, with each coordinate rounded.

    This is only for shrinking things modulo y. Unlike divmod it makes no promise about the remainder's norm,
        so it never has to search (or fail). Halves always round up, so x - q*y only depends on x's class mod y.

    Returns:
        QuadInt: The rounded quotient.
    """
    ring = x.ring
    den = ring.den

    # x / y == x * conj(y) / N(y) == (num_a + num_b*sqrt(D)) / (den**2 * N(y)) with these numerators,
    #   so in this ring's (A + B*sqrt(D)) / den coordinates, A and B are the following ratios.
    num_a = x.a * y.a - x.b * y.b * ring.D
    num_b = y.a * x.b - x.a * y.b
    scale = den * abs(y)
    A = _round_div(num_a, scale)
    B = _round_div(num_b, scale)
    if den == 2 and ((A ^ B) & 1):
        B += 1  # any nearby lattice point is fine here

    return x._make(A, B)


def _split_uv(x: QuadInt) -> tuple[int, int]:
    """Return (u,v) for D=1 split-complex where u=(a+b)/den, v=(a-b)/den."""
    den = x.ring.den
    apb = x.a + x.b
    amb = x.a - x.b
    qp, rp = divmod(apb, den)
    qm, rm = divmod(amb, den)
    if rp or rm:
        # should be impossible if ring invariants hold
        raise ArithmeticError("Non-integral split-complex coordinates; check ring parameters/parity")
    return qp, qm


class _NeighborhoodSearch:
    """
    Incremental local lattice search around (A0, B0_for_A(A)).

    Expanding from radius r to R only evaluates the newly-added Chebyshev shells
    (r+1, r+2, ..., R), so repeated calls do not rescan the interior.
    """

    __slots__ = (
        "A0",
        "B0_for_A",
        "score_for_AB",
        "den",
        "_expanded_radius",
        "_best_score",
        "_best_a",
        "_best_b",
    )

    def __init__(
        self,
        *,
        A0: int,
        B0_for_A: Callable[[int], int],
        score_for_AB: Callable[[int, int], tuple[int, ...]],
        den: int,
    ) -> None:
        self.A0 = int(A0)
        self.B0_for_A = B0_for_A
        self.score_for_AB = score_for_AB
        self.den = int(den)

        # Highest radius already fully scanned. Start at -1 = nothing scanned yet.
        self._expanded_radius = -1

        self._best_score: tuple[int, ...] | None = None
        self._best_a = 0
        self._best_b = 0

    def consider(self, A: int, B: int) -> None:
        """Score one candidate (A, B), keeping it if it beats the best so far."""
        if self.den == 2 and ((A ^ B) & 1):
            return

        s = self.score_for_AB(A, B)
        if self._best_score is None or s < self._best_score:
            self._best_score = s
            self._best_a = A
            self._best_b = B

    def _scan_shell(self, radius: int) -> None:
        """Scan exactly the Chebyshev shell at the given radius (new points only)."""
        if radius < 0:
            return

        if radius == 0:
            A = self.A0
            B = self.B0_for_A(A)
            self.consider(A, B)
            return

        left = self.A0 - radius
        right = self.A0 + radius

        for A in range(left, right + 1):
            B0 = self.B0_for_A(A)

            if A in (left, right):
                # New vertical edges: full range
                for B in range(B0 - radius, B0 + radius + 1):
                    self.consider(A, B)
            else:
                # New top/bottom edge only
                self.consider(A, B0 - radius)
                self.consider(A, B0 + radius)

    def expand_to(self, radius: int) -> tuple[int, int]:
        """Expand the search incrementally up to `radius` and return current best (A,B)."""
        r = int(radius)
        if r < 0:
            raise ValueError("radius must be >= 0")

        if r > self._expanded_radius:
            for shell in range(self._expanded_radius + 1, r + 1):
                self._scan_shell(shell)
            self._expanded_radius = r

        return self._best_a, self._best_b

    @property
    def best_score(self) -> tuple[int, ...] | None:
        return self._best_score

    @property
    def best_ab(self) -> tuple[int, int]:
        return self._best_a, self._best_b


def _key(z: tuple, factors: dict[QuadInt, int]):
    """This is required (for now) as it appears that mypyc is having problems with sub-functions/lambdas"""
    return z[2] not in factors, z[1], abs(z[0].b), abs(z[0].a)


class QuadraticRing:
    """
    The quadratic integer ring (order) with basis (1, sqrt(D)) and fixed denominator den in {1,2}.

    Elements are represented as:
        (a + b*sqrt(D)) / den

    where a,b are integers stored as numerators.
    When den==2, integrality requires a ≡ b (mod 2).

    This object is *not* a type factory (no nested classes) — it just carries parameters.
    """

    __slots__ = ("D", "den", "DEFAULT_KLASS")

    SUPPORTS_DIVISION: ClassVar[bool] = False
    # Have xgcd skip Euclid, and take the gcd from a generator of the ideal (a, b). Only worth it where Euclid is slow.
    _XGCD_FROM_IDEAL: ClassVar[bool] = False
    _CACHE: ClassVar[dict[tuple[int, int], QuadraticRing]] = {}
    # The first QuadraticRing(D, den) for a key decides its class, which can take a while: HarperRing.accept_override
    #   builds a candidate ring and checks its class group. That runs under this lock, after a second look at _CACHE,
    #   so a concurrent first call waits for the ring instead of making one of its own. It is reentrant, since the
    #   checks make rings too.
    _LOCK: ClassVar[RLock] = RLock()
    # The candidate built for each key being decided (None until a check builds one), kept out of _CACHE so that no
    #   caller gets one that is then turned down. Only the thread holding _LOCK uses it.
    _DECIDING: ClassVar[dict[tuple[int, int], QuadraticRing | None]] = {}

    # The hash comes from these, and every QuadraticRing(D, den) is the same cached ring, so they can't change after
    #   __init__ (read-only compiled, as on QuadInt). __init__ runs again on each call that returns the cached ring, but
    #   assigns the same values.
    D: Final[int]
    den: Final[int]
    DEFAULT_KLASS: type[QuadInt]

    def __new__(cls, D: int, den: int | None = None):
        """
        Return the one ring for (D, den), of the class that QuadraticRing(D, den) chooses for it.

        Only QuadraticRing(D, den) chooses the class, by asking each subclass (see accept_override), and puts the ring
            in the cache. A subclass built directly, like HarperRing(D), gives that same ring when it is of the
            subclass, so that no ring of another class ever stands for (D, den).

        Raises:
            TypeError: If a subclass is built directly, and the ring for (D, den) is not of it.
        """
        D0 = int(D)
        default_den = 2 if (D0 % 4) == 1 else 1
        den0 = default_den if den is None else _check_den(den, D0)

        key = (D0, den0)
        inst = QuadraticRing._CACHE.get(key)
        if inst is not None and (cls is QuadraticRing or isinstance(inst, cls)):
            return inst

        with QuadraticRing._LOCK:
            if key in QuadraticRing._DECIDING:
                # A check (like HarperRing.accept_override, through _candidate) building a candidate gets the one of
                #   this class it built already, if any, so that a candidate the check accepts becomes the ring, with
                #   what it worked out. Only this thread can be deciding a key while it holds the lock.
                candidate = QuadraticRing._DECIDING[key]
                if candidate is None or type(candidate) is not cls:
                    candidate = super().__new__(cls)
                    candidate.DEFAULT_KLASS = QuadInt
                    QuadraticRing._DECIDING[key] = candidate

                return candidate

            inst = QuadraticRing._CACHE.get(key)  # made by another thread while this one waited
            if inst is None and cls is QuadraticRing:
                # choose subclass
                new_inst: QuadraticRing
                QuadraticRing._DECIDING[key] = None
                try:
                    for subcls in cls._subclasses():
                        if subcls.accept_override(D0, den0, default_den):
                            new_inst = subcls(D0, den0)  # the candidate its check built, if it built one
                            break
                    else:
                        new_inst = super().__new__(cls)
                finally:
                    del QuadraticRing._DECIDING[key]

                new_inst.DEFAULT_KLASS = QuadInt
                QuadraticRing._CACHE[key] = new_inst
                return new_inst

            if inst is None:
                inst = QuadraticRing(D0, den0)

        if not isinstance(inst, cls):
            raise TypeError(
                f"QuadraticRing({D0}, {den0}) is a {type(inst).__name__}, so there is no {cls.__name__} for it",
            )

        return inst

    def __init__(self, D: int, den: int | None = None) -> None:
        """Initialize the ring settings"""
        self.D = int(D)
        self.den = (2 if (self.D % 4) == 1 else 1) if den is None else _check_den(den, self.D)

    @classmethod
    def _candidate(cls, D: int, den: int) -> QuadraticRing:
        """
        Return a ring of this class for (D, den), for a class check (like HarperRing.accept_override) to look at.

        That is the ring for (D, den) when it is of this class. Otherwise it is a new candidate, which only a choice of
            class going on now can take, when the check accepts it (see __new__). A check called directly has no choice
            going on, so its candidate never goes into the cache.

        Returns:
            QuadraticRing: The ring for (D, den), or a candidate that is not it.
        """
        key = (D, den)
        with QuadraticRing._LOCK:
            deciding = key in QuadraticRing._DECIDING
            if not deciding:
                QuadraticRing._DECIDING[key] = None

            try:
                return cls(D, den)
            finally:
                if not deciding:
                    del QuadraticRing._DECIDING[key]

    @classmethod
    def _subclasses(cls):
        """Recursively yield all subclasses of cls (depth-first)."""
        for sub in cls.__subclasses__():
            yield from sub._subclasses()
            yield sub

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}(D={self.D}, den={self.den})"

    def __reduce__(self) -> tuple:
        # Elements only mix when their rings are the very same object, so pickling (and copy.deepcopy) rebuild a ring
        #   through __new__, which hands back the cached instance instead of making a copy
        return QuadraticRing, (self.D, self.den)

    def __call__(self, a: int = 0, b: int = 0) -> QuadInt:
        """Create element (a + b*sqrt(D))/den with numerator coefficients a,b."""
        cls = self.DEFAULT_KLASS
        return cls(int(a), int(b), self)

    def __contains__(self, x: object) -> bool:
        """Return True iff x is a QuadInt element of this ring (by parameters), or equal to one (see QuadInt.__eq__)."""
        if isinstance(x, int):
            return True

        if isinstance(x, float):
            return x.is_integer()

        if isinstance(x, complex):
            # Integral parts, and only the Gaussian integers reach past the real axis (the same rule as QuadInt.__eq__)
            real, imag = x.real, x.imag
            return real.is_integer() and imag.is_integer() and (not imag or (self.D == -1 and self.den == 1))

        if not isinstance(x, QuadInt):
            return False

        other = x.ring
        return (other.D == self.D and other.den == self.den) or x.b == 0  # another ring's integers equal this one's

    def __eq__(self, other: object) -> bool:
        # Type is checked here (and in hash) because it can cause problems with cached methods during setup
        #   when determining which quadratic ring class to use. Then when actually using the ring, the `self` variable
        #   is the old cached value we determined would not work.
        # Adding type here (and in hash) makes sure that we can still easily and simply cache those methods, while
        #   still making sure each QuadraticRing type's cache is separate from each other
        return type(self) is type(other) and self.D == other.D and self.den == other.den

    def __hash__(self) -> int:
        return hash((type(self), self.D, self.den))

    @property
    def zero(self) -> QuadInt:
        """Additive identity (0)."""
        cls = self.DEFAULT_KLASS
        return cls(0, 0, self)

    @property
    def one(self) -> QuadInt:
        """Multiplicative identity (1)."""
        cls = self.DEFAULT_KLASS
        return cls(self.den, 0, self)

    def from_obj(self, n: complex | int | float | QuadInt) -> QuadInt:
        """Embed integer (or float) n as (n*den + 0*sqrt(D))/den. Also supports complex if D==-1"""
        if isinstance(n, (int, float)):
            a = int(n)
            b = 0
        elif isinstance(n, complex):
            if self.D != -1 or self.den != 1:
                raise TypeError("Cannot mix QuadInt from different rings")

            a = int(n.real)
            b = int(n.imag)
        elif isinstance(n, QuadInt):
            if n.ring is not self:
                raise TypeError("Cannot mix QuadInt from different rings")

            return n
        else:
            return NotImplemented

        # The only time b is not 0 is if self.den is 1 anyway... No need to multiply
        cls = self.DEFAULT_KLASS
        return cls(a * self.den, b, self)

    def _check_ring(self, x: QuadInt, y: QuadInt | None = None) -> None:
        """
        Raise TypeError unless x (and y) are elements of this ring.

        The element methods check this before they call a ring's, but the ring's methods are public too, and use their
            own D and den on whatever numerators they get, so elements of another ring would give wrong answers, or
            none at all (Euclid in gcd need never end).

        Raises:
            TypeError: If either is an element of another ring.
        """
        if x.ring is not self or (y is not None and y.ring is not self):
            raise TypeError("Cannot mix QuadInt from different rings")

    def from_ab(self, a: int, b: int) -> QuadInt:
        """Create an integer keeping in mind the denominator"""
        da = int(a) * self.den
        db = int(b) * self.den
        cls = self.DEFAULT_KLASS
        return cls(da, db, self)

    def ideal(
        self,
        *generators: complex | int | float | QuadInt,
        _hnf: tuple[int, int, int] | None = None,
    ) -> Ideal:
        """Return the integral ideal generated by the given elements."""
        return Ideal(self, *generators, _hnf=_hnf)

    def unit_ideal(self) -> Ideal:
        """Return the unit ideal of this ring."""
        return self.ideal(1)

    def zero_ideal(self) -> Ideal:
        """Return the zero ideal of this ring."""
        return self.ideal(0)

    @functools.cache
    def prime_ideals_data_over(self, p: int) -> tuple[PrimeIdealData, ...]:
        """Return prime ideals over p together with their defining root data."""
        return self._prime_ideals_data_over(p)

    def _prime_ideals_data_over(self, p: int) -> tuple[PrimeIdealData, ...]:
        """
        Return prime_ideals_data_over without its cache, for decompose_number, which would keep every prime it meets.

        Returns:
            tuple[PrimeIdealData, ...]: The prime ideals over p, in order of their roots.

        Raises:
            ValueError: If p is not prime.
        """
        p = int(p)
        if not isprime(p):
            raise ValueError(f"p must be prime, got {p!r}")

        roots = self._ideal_roots(p)

        # No roots means p is inert, so (p) itself is prime.
        if not roots:
            return (
                PrimeIdealData(
                    ring=self,
                    p=p,
                    index=1,
                    ideal=self.ideal(_hnf=(p, 0, p)),
                ),
            )

        # The integer combinations of p and w - root are already the whole ideal (p, w - root), since times w, w - root
        #   becomes a multiple of itself minus f(root), which p divides. In the basis (1, w), those two are (p, 0) and
        #   (-root, 1), which is the HNF, so there are no generators to reduce.
        out = []
        for index, root in enumerate(roots, start=1):
            out.append(
                PrimeIdealData(
                    ring=self,
                    p=p,
                    index=index,
                    ideal=self.ideal(_hnf=(p, -root % p, 1)),
                    root=root,
                ),
            )

        return tuple(out)

    def _ideal_roots(self, p: int) -> list[int]:
        """
        Return the roots mod the prime p of the polynomial f of w, which make the prime ideals (p, w - root) over p.

        w is the integral-basis generator: sqrt(D), a root of f(x) = x**2 - D, when den == 1, and (1 + sqrt(D))/2, a
            root of f(x) = x**2 - x + (1 - D)/4, when den == 2. Two roots mean p splits, and one means it ramifies.
            No roots means p is inert, so (p) itself is prime.

        Returns:
            list[int]: The roots, in increasing order.
        """
        if self.den == 1:
            s = _sqrt_mod_prime(self.D, p)
            roots = [] if s is None else [s, -s % p]  # the same root twice when s == 0, or when p == 2
        elif p == 2:
            c = (1 - self.D) // 4
            roots = [r for r in range(2) if (r * r - r + c) % 2 == 0]
        else:
            # The roots are (1 +/- s) / 2 for the square roots +/-s of D mod p
            s = _sqrt_mod_prime(self.D, p)
            inv2 = pow(2, -1, p)
            roots = [] if s is None else [(1 + s) * inv2 % p, (1 - s) * inv2 % p]

        return sorted(set(roots))

    def prime_ideals_over(self, p: int) -> tuple[Ideal, ...]:
        """Return the prime ideals lying over the rational prime p."""
        return tuple(data.ideal for data in self.prime_ideals_data_over(p))

    def elements_with_norm(self, n: int) -> Iterator[QuadInt]:
        """
        Yield quadratic integers in this order with norm `n`.

        Elements of this ring are stored as `(a + b*sqrt(D)) / den`, so this method solves the integer norm equation:
            a**2 - D*b**2 == den**2 * n

        For imaginary quadratic orders, the norm form is positive definite.
            The solution set is finite, so this iterator yields every solution and then stops.

        For real quadratic orders, a nonzero norm equation may have infinitely many solutions.
            In that case, this method first finds finitely many Pell seed solutions and then yields their unit orbits.
            If there are no seed solutions, the iterator stops immediately.

        Args:
            n: The signed norm to solve for.

        Yields:
            QuadInt: Elements of this order with norm `n`.

        Raises:
            NotImplementedError: If D is a perfect square, like the dual (D=0) and split-complex (D=1) integers.
        """
        n = int(n)

        # A square D splits the norm a**2 - D*b**2 into two linear factors, which is a different problem. Any other D
        #   works, squarefree or not: imaginary norms are positive definite, and diop_DN takes any nonsquare D > 0.
        if self.D >= 0 and isqrt(self.D) ** 2 == self.D:
            raise NotImplementedError(f"elements_with_norm requires a nonsquare D, got D={self.D}")

        target = n * self.den * self.den
        cls = self.DEFAULT_KLASS

        if target == 0:
            yield self.zero
            return

        if self.D < 0:
            if target < 0:
                return

            # diop_DN gives every solution with a, b >= 0, except that before sympy 1.14, its Cornacchia step missed
            #   the ones on an axis, where a == 0 or b == 0. Those are an isqrt away, so they are checked here too.
            found = {(int(a), int(b)) for a, b in diop_DN(self.D, target)}

            root = isqrt(target)
            if root * root == target:
                found.add((root, 0))

            b_squared, rem = divmod(target, -self.D)
            root = isqrt(b_squared)
            if rem == 0 and root * root == b_squared:
                found.add((0, root))

            # Every choice of signs, in order of b and then a
            signed = {(sign_a * a, sign_b * b) for a, b in found for sign_a in (1, -1) for sign_b in (1, -1)}
            for b, a in sorted((b, a) for a, b in signed):
                if self.den == 2 and ((a ^ b) & 1):
                    continue

                yield cls(a, b, self, skip_basis=True)

            return

        seen: set[tuple[int, int]] = set()

        seed_values: list[QuadInt] = []
        for a_raw, b_raw in diop_DN(self.D, target):
            a = int(a_raw)
            b = int(b_raw)

            if self.den == 2 and ((a ^ b) & 1):
                continue

            for candidate in (
                cls(a, b, self, skip_basis=True),
                cls(-a, -b, self, skip_basis=True),
                cls(a, -b, self, skip_basis=True),
                cls(-a, b, self, skip_basis=True),
            ):
                key = (candidate.a, candidate.b)
                if key in seen:
                    continue

                seen.add(key)
                seed_values.append(candidate)

        if not seed_values:
            return

        unit = self.fundamental_unit()
        if abs(unit) == -1:
            unit *= unit

        unit_inverse = unit.conjugate()

        yielded: set[tuple[int, int]] = set()

        for seed in seed_values:
            key = (seed.a, seed.b)
            if key not in yielded:
                yielded.add(key)
                yield seed

        positive_power = self.one
        negative_power = self.one

        for _ in count(1):
            positive_power *= unit
            negative_power *= unit_inverse

            for seed in seed_values:
                positive_candidate = seed * positive_power
                positive_key = (positive_candidate.a, positive_candidate.b)
                if positive_key not in yielded:
                    yielded.add(positive_key)
                    yield positive_candidate

                negative_candidate = seed * negative_power
                negative_key = (negative_candidate.a, negative_candidate.b)
                if negative_key not in yielded:
                    yielded.add(negative_key)
                    yield negative_candidate

    def has_element_with_norm(self, n: int) -> bool:
        """Return True iff this order has at least one element with norm `n`."""
        return next(self.elements_with_norm(n), None) is not None

    @property
    def class_group(self) -> ClassGroup:
        """Return the ideal class group of this quadratic order."""
        return ClassGroup(self)

    @property
    def class_number(self) -> int:
        """Return the class number of this quadratic order."""
        return self.class_group.order

    @functools.cache
    def fundamental_unit(self) -> QuadInt:
        """
        Return the smallest unit greater than 1 in this real quadratic order.

        This uses the continued fraction for the positive generator of the order:

            den == 1:  sqrt(D)
            den == 2:  w = (1 + sqrt(D)) / 2

        If p/q is a convergent to that generator, then the corresponding quadratic integer eventually has norm ±1.
            The first such unit found is the fundamental unit.

        Returns:
            QuadInt: The fundamental unit.

        Raises:
            NotImplementedError: If D is not a positive nonsquare, so this is not a real quadratic order.
            ArithmeticError: If a converging continued fraction is impossible to find.
        """
        D = self.D
        if D <= 0 or (sqrt_d := isqrt(D)) ** 2 == D:
            raise NotImplementedError("fundamental units require a nonsquare real quadratic order")

        if self.den == 1:
            # We are expanding sqrt(D), written as (P + sqrt(D)) / Q.
            P = 0
            Q = 1
        else:
            # We are expanding w = (1 + sqrt(D)) / 2.
            P = 1
            Q = 2

        cls = self.DEFAULT_KLASS

        def unit_candidate(p: int, q: int) -> QuadInt:
            """
            Convert a continued-fraction convergent p/q into a positive element.

            For den == 1, p/q approximates sqrt(D), so p + q*sqrt(D) is the natural positive candidate.

            For den == 2, p/q approximates w = (1 + sqrt(D)) / 2.
                The small element is p - q*w, so the positive conjugate is:

                p - q*w' = p - q*(1 - sqrt(D))/2
                         = (2*p - q + q*sqrt(D)) / 2

            Returns:
                QuadInt: The unit candidate.
            """
            if self.den == 1:
                return cls(p, q, self, skip_basis=True)

            return cls(2 * p - q, q, self, skip_basis=True)

        # Standard convergent recurrence:
        #     p_n = a_n*p_{n-1} + p_{n-2}
        #     q_n = a_n*q_{n-1} + q_{n-2}
        #
        # The starting values encode p[-2]/q[-2] = 0/1 and p[-1]/q[-1] = 1/0.
        prev_p, curr_p = 0, 1
        prev_q, curr_q = 1, 0

        while True:
            # Current continued-fraction term for (P + sqrt(D)) / Q.
            a = (sqrt_d + P) // Q

            next_p = a * curr_p + prev_p
            next_q = a * curr_q + prev_q

            candidate = unit_candidate(next_p, next_q)
            if candidate.is_unit:
                return candidate

            prev_p, curr_p = curr_p, next_p
            prev_q, curr_q = curr_q, next_q

            # Move to the next complete quotient:
            #     (P + sqrt(D)) / Q
            #
            # where:
            #     P_next = a*Q - P
            #     Q_next = (D - P_next**2) / Q
            next_P = a * Q - P
            next_Q_num = D - next_P * next_P

            if next_Q_num % Q:
                raise ArithmeticError("continued-fraction state became non-integral")

            next_Q = next_Q_num // Q
            if next_Q <= 0:
                raise ArithmeticError("continued-fraction search left the real quadratic cycle")

            P = next_P
            Q = next_Q

    def supports_division(self) -> bool:
        """
        Return whether this ring advertises Euclidean-style `divmod` support.

        Returns:
            bool: Whether this ring class sets `SUPPORTS_DIVISION`.
        """
        return self.SUPPORTS_DIVISION

    def supports_factorization(self) -> bool:
        """
        Return whether this ring can factor its elements into primes, which takes a PID (see _is_pid).

        Returns:
            bool: Whether factor and factor_detail work in this ring.
        """
        return self._is_pid()

    @functools.cache
    def _is_maximal(self) -> bool:
        """
        Return whether this is a quadratic field's maximal order, where every nonzero ideal is invertible.

        Those have a squarefree D, and den=2 exactly when D % 4 == 1. The dual and split integers are no field's.

        Returns:
            bool: Whether this ring is the maximal order of Q(sqrt(D)).
        """
        D = self.D
        return D not in (0, 1) and (D == -1 or _is_squarefree(D)) and self.den == (2 if D % 4 == 1 else 1)

    @functools.cache
    def _is_pid(self) -> bool:
        """
        Return whether this ring is a principal ideal domain, which gcd, xgcd, inv_mod, modular pow and factoring need.

        Those are the maximal orders with class number one, including every Euclidean ring. (No other order is a PID,
            since a PID is integrally closed.) The imaginary ones are known (see _HEEGNER_D), which matters since their
            class groups take time in proportion to |D|. A real ring takes ClassGroup.is_trivial, which stops at the
            first ideal without a generator, but goes through every prime up to the Minkowski bound when there is none,
            so the answer is cached.

        Returns:
            bool: Whether every ideal of this ring is principal.
        """
        if self.D < 0:
            return -self.D in _HEEGNER_D and self.den == (2 if self.D % 4 == 1 else 1)

        try:
            return self.class_group.is_trivial
        except NotImplementedError:
            return False  # no class group, so not a quadratic field's maximal order (like the dual and split integers)

    def phi(self, x: QuadInt) -> int:
        """Return the default Euclidean size `|N(x)|` used for division heuristics."""
        return abs(abs(x))

    def discriminant(self) -> int:
        """Return the discriminant of the order represented by this ring."""
        return self.D if self.den == 2 else 4 * self.D

    def divmod(self, x: QuadInt, y: QuadInt) -> tuple[QuadInt, QuadInt]:
        """An override for defining division algorithms in subclasses for different D values"""
        self._check_ring(x, y)
        raise NotImplementedError(f"{self!r} has no Euclidean division")

    def exact_div(self, x: QuadInt, y: QuadInt) -> QuadInt | None:
        """
        Return q if x == q*y exactly in this ring, else None.

        Uses the identity q = self*conj(divisor)/N(divisor) and then checks integrality
            in the order (including den=2 parity constraint).

        Returns:
            QuadInt: Solely the quotient if the remainder is 0, else None.

        Raises:
            ZeroDivisionError: If y is 0.
            NotImplementedError: If y is some other element of norm 0 (a zero divisor, like 2 - sqrt(4) when D == 4).
        """
        self._check_ring(x, y)
        if not y:
            raise ZeroDivisionError("division by zero")

        N = abs(y)  # signed norm
        if N == 0:
            # A nonzero zero divisor. Only a square D > 1 still gets here, since DualRing and SplitRing have their own
            #   exact_div.
            # TODO: Divisibility is still meaningful there, but needs a different solver.
            raise NotImplementedError

        # num = x * conj(y), in numerator coordinates (same convention as divmod code)
        num_a = x.a * y.a - x.b * y.b * self.D
        num_b = y.a * x.b - x.a * y.b

        # IMPORTANT: keep representation /den (same rule as __mul__ and divmod)
        if self.den != 1:
            num_a, rA = divmod(num_a, self.den)
            num_b, rB = divmod(num_b, self.den)

            if rA != 0 or rB != 0:
                return None

        # integrality test: coordinates divisible by |N|
        qa, ra = divmod(num_a, N)
        qb, rb = divmod(num_b, N)
        if ra != 0 or rb != 0:
            return None

        if self.den == 2 and ((qa ^ qb) & 1):
            return None

        return x._make(qa, qb)

    def divides(self, x: QuadInt, y: QuadInt) -> bool:
        """Return True iff y | x in this ring, i.e. x is a multiple of y (the argument order of exact_div(x, y))."""
        self._check_ring(x, y)
        if not y:
            return not x  # 0 is only a divisor of 0

        return self.exact_div(x, y) is not None

    def _canonicalize_bezout_result(self, g: QuadInt, s: QuadInt, t: QuadInt) -> tuple[QuadInt, QuadInt, QuadInt]:
        """
        Normalize a Bézout triple to the ring's canonical gcd representative.

        Given a triple (g, s, t) produced for some fixed inputs a and b
        with s*a + t*b == g, replace g by its canonical associate and
        multiply s and t by the same unit so that the Bézout
        identity remains exactly true.

        This is a post-processing helper for xgcd-style routines. It makes gcd
        output deterministic across associate choices while preserving the original
        linear relation.

        Args:
            g: A gcd candidate, defined only up to multiplication by a unit.
            s: Bézout coefficient for the first input.
            t: Bézout coefficient for the second input.

        Returns:
            tuple[QuadInt, QuadInt, QuadInt]: A triple (g_can, s_can, t_can)
            where g_can == g._canonical_associate() and the same Bézout identity
            still holds with the adjusted coefficients.

        Notes:
            - In real rings that unit can be any power of the fundamental unit, not just a torsion unit.
            - If g is already canonical, the input triple is returned unchanged.

        Raises:
            RuntimeError: If g's canonical associate somehow does not divide by g exactly.
        """
        g_can = g._canonical_associate()
        if g_can == g:
            return g, s, t

        u = self.exact_div(g_can, g)  # associates divide each other, and the quotient is the unit between them
        if u is None:
            raise RuntimeError("This should never happen but mypyc needs it.")

        return g_can, s * u, t * u

    def _shrink_bezout(
        self,
        a: QuadInt,
        b: QuadInt,
        g: QuadInt,
        s: QuadInt,
        t: QuadInt,
    ) -> tuple[QuadInt, QuadInt]:
        """
        Shrink Bezout coefficients s*a + t*b == g for a gcd g.

        The lattice solves behind the ideal-based paths in xgcd can leave s and t several times the size of the inputs.
            Any (s - k*b/g, t + k*a/g) satisfies the same identity, so taking k near s / (b/g) brings them back down
            to about the size Euclid would have produced.

        Returns:
            tuple[QuadInt, QuadInt]: The smaller (s, t).
        """
        a_g = self.exact_div(a, g)
        b_g = self.exact_div(b, g)
        if a_g is None or b_g is None:
            return s, t

        k = _nearest_quotient(s, b_g)
        return s - k * b_g, t + k * a_g

    def xgcd(self, a: QuadInt, b: QuadInt) -> tuple[QuadInt, QuadInt, QuadInt]:
        """
        Extended gcd in the principal ideal domains: the maximal orders with class number one (see _is_pid).

        Notes:
            - The Euclidean rings (the ones with divmod, apart from the dual and split-complex integers) are all PIDs,
              and so are D=-19, -43, -67 and -163, which have no divmod.
            - The gcd is only defined up to multiplication by a unit; this returns a stable
              associate using QuadInt._canonical_associate() and adjusts (s,t) by the same unit.
            - Euclid runs where there is a divmod, unless its quotients are slow searches (_XGCD_FROM_IDEAL), and
              a quotient search can also come up empty in real rings. Otherwise this finishes from a generator of
              the ideal (a, b) instead, which always exists in a PID.

        Returns:
            (g, s, t): such that s*a + t*b == g

        Raises:
            NotImplementedError: If this ring is not a PID, where (a, b) can be an ideal with no generator at all.
            ArithmeticError: If (a, b) turned out not to be principal after all, which would mean this ring is not
                really a PID.
        """
        self._check_ring(a, b)
        if not self._is_pid():
            raise NotImplementedError("xgcd needs a principal ideal domain, a maximal order with class number one")

        # The coefficients start from a's own one and zero, rather than the ring's, so that they keep a's type, like
        #   arithmetic does: an eisensteinint's are eisensteinints, where the ring's own elements are plain QuadInts
        one, zero = a.one, a.zero

        # region Handle trivial cases
        if not a:
            return self._canonicalize_bezout_result(b, zero, one)

        if not b:
            return self._canonicalize_bezout_result(a, one, zero)
        # endregion

        r0, r1 = a, b
        s0, s1 = one, zero
        t0, t1 = zero, one

        if self.supports_division() and not self._XGCD_FROM_IDEAL:
            # A quotient search can come up empty in real rings, where the norm is indefinite and a good quotient
            #   may be far away from x/y. Nothing is updated for the failed step, so this just finishes from the ideal.
            with suppress(NotImplementedError):
                while r1:
                    q, r = self.divmod(
                        r0,
                        r1,
                    )
                    r0, r1 = r1, r
                    s0, s1 = s1, s0 - q * s1
                    t0, t1 = t1, t0 - q * t1

        if r1:
            # Euclid was skipped or gave up. But this is a PID, so (r0, r1) == (a, b) == (g) for some g,
            #   and u*r0 + v*r1 == g carries straight over to a and b.
            #
            # This skips principal_generator()'s cache, which would otherwise keep every ideal that a gcd-heavy caller
            #   ever makes.
            g = self.ideal(r0, r1)._generator()
            bezout = None if g is None else _bezout_coefficients(self, r0, r1, g)
            if g is None or bezout is None:
                raise ArithmeticError(f"({r0}, {r1}) is not a principal ideal, so this ring is not a PID")

            u, v = bezout  # the ring's own elements, so these go on the right, as a product takes its left side's type
            s, t = self._shrink_bezout(a, b, g, s0 * u + s1 * v, t0 * u + t1 * v)
            return self._canonicalize_bezout_result(g, s, t)

        # r0 is a gcd up to a unit. Normalize it for stable output, and adjust (s,t).
        g, s, t = self._canonicalize_bezout_result(r0, s0, t0)
        if self.D > 1 and g != r0 and g != -r0:
            # In real rings that unit is usually a power of the fundamental unit, which can leave s and t far bigger
            #   than Euclid did, so bring them back down
            s, t = self._shrink_bezout(a, b, g, s, t)

        return g, s, t

    def gcd(self, a: QuadInt, b: QuadInt) -> QuadInt:
        """
        Greatest common divisor in the principal ideal domains (see xgcd).

        The result is only defined up to multiplication by a unit; this method returns the
        same stable representative as `xgcd()` (via `_canonical_associate()`), so callers
        get deterministic output. That representative has a positive leading coefficient, so gcd(6, 4) == 2
        and coprime inputs give 1 (and in Z[i] it is in the first quadrant).

        It takes xgcd's steps without the Bezout coefficients, which cost more than the gcd itself, most of all where
            they come from the ideal (a, b).

        Returns:
            g: A *canonical associate* such that g divides both `a` and `b`,
                and for any `d` dividing both `a` and `b`, `d` also divides `g`.

        Raises:
            NotImplementedError: If this ring is not a PID, like Z[sqrt(-5)] and the dual integers.
            ArithmeticError: If (a, b) turned out not to be principal after all, which would mean this ring is not
                really a PID.
        """
        self._check_ring(a, b)
        if not self._is_pid():
            raise NotImplementedError("gcd needs a principal ideal domain, a maximal order with class number one")

        if not a:
            return b._canonical_associate()

        if not b:
            return a._canonical_associate()

        # Euclid, where xgcd runs it. If a quotient search gives up, (a, b) is left at the last pair, which generates
        #   the same ideal, so this finishes from that ideal as xgcd does.
        if self.supports_division() and not self._XGCD_FROM_IDEAL:
            with suppress(NotImplementedError):
                while b:
                    a, b = b, self.divmod(a, b)[1]

                return a._canonical_associate()

        g = self.ideal(a, b)._generator()  # already the canonical associate, and uncached (see xgcd)
        if g is None:
            raise ArithmeticError(f"({a}, {b}) is not a principal ideal, so this ring is not a PID")

        return g

    def _residue(self, x: QuadInt, m: QuadInt) -> QuadInt:
        """
        Reduce x modulo m, for modular arithmetic (inv_mod, and pow with a modulus).

        This is the Euclidean remainder x % m whenever divmod finds one. But modular arithmetic only needs some element
            of x's class, so in a PID with no divmod, or when the quotient search gives up (some Harper-style divisions
            have no quotient that reduces phi at all), this rounds x / m instead, which cannot fail. Either way the
            result only depends on x's class mod m (see _round_div), so reducing it again leaves it as it is.

        Returns:
            QuadInt: An element congruent to x modulo m.
        """
        try:
            return self.divmod(x, m)[1]
        except NotImplementedError:
            if not self._is_pid():
                raise  # rings that are not PIDs keep refusing modular arithmetic, like they refuse gcd and inv_mod

            return x - _nearest_quotient(x, m) * m

    def inv_mod(self, a: QuadInt, m: QuadInt) -> QuadInt:
        """
        Modular inverse in the principal ideal domains (see xgcd).

        Returns:
            inv: such that (a * inv) % m == 1 % m

        Raises:
            ZeroDivisionError: if m == 0.
            ValueError: if a is not invertible modulo m (i.e. gcd(a, m) is not a unit).
        """
        self._check_ring(a, m)
        if not m:
            raise ZeroDivisionError("modulus cannot be 0")

        # xgcd gives s*a + t*m == g
        g, s, _t = self.xgcd(a, m)

        # Invertible mod m  <=>  gcd(a,m) is a unit.
        # In these quadratic integer rings, unit <=> |N(g)| == 1.
        if abs(abs(g)) != 1:
            raise ValueError(f"{a} is not invertible mod {m} (gcd={g})")

        return self._residue(s * ~g, m)

    def factor_detail(self, x: QuadInt) -> Factorization:
        """
        Factor x into primes, as x == unit * prod(p**k for p, k in primes.items()), in a PID (see _is_pid).

        In a PID every prime element generates a prime ideal, and the other way around, so the primes dividing x are
            generators of the prime ideals over the rational primes p of N(x): two when p splits, one when it ramifies,
            and (p) itself when it is inert. Dividing x by each of those generators as often as it goes leaves the unit.

        Each prime comes out as its canonical associate (see QuadInt._canonical_associate): the one with a positive
            leading coefficient, or in Z[i] the one in the first quadrant, and in Z[w] the first sextant. In a real
            ring, where every prime has infinitely many associates, it is the most compact one. The unit takes the rest.

        Returns:
            Factorization: The unit, and the primes with their exponents.

        Raises:
            NotImplementedError: If this ring is not a PID, where factoring into irreducibles need not be unique.
            ValueError: If x is zero.
            ArithmeticError: If a prime ideal turned out not to be principal, so this ring is not really a PID.
        """
        self._check_ring(x)
        if not self._is_pid():
            raise NotImplementedError("factoring needs a principal ideal domain, a maximal order with class number one")

        if not x:
            raise ValueError("0 does not have a finite factorization")

        rem = x
        primes: dict[QuadInt, int] = {}
        for p in sorted(factorint(abs(abs(x)))):
            # The prime ideals over p are (p, w - root) for its roots, or (p) itself if it has none (see _ideal_roots),
            #   whose HNFs are (p, -root % p, 1) and (p, 0, p). rem == c0 + c1*w is in (p, w - root) exactly when
            #   c0 + c1*root == 0 (mod p). When p splits, rem is usually in only one of the two, and checking that
            #   costs far less than finding a generator for the other one.
            roots = self._ideal_roots(p)
            if roots:
                c0, c1 = _coords(rem)
                hnfs = [(p, -root % p, 1) for root in roots if (c0 + c1 * root) % p == 0]
            else:
                hnfs = [(p, 0, p)]

            for hnf in hnfs:
                ideal = self.ideal(_hnf=hnf)
                generator = ideal._generator()
                if generator is None:
                    raise ArithmeticError(f"{ideal} is not a principal ideal, so this ring is not a PID")

                prime = x._make(generator.a, generator.b)
                k = 0
                q = self.exact_div(rem, prime)
                while q is not None:
                    rem, k = q, k + 1
                    q = self.exact_div(rem, prime)

                if k:
                    primes[prime] = k

        return Factorization(unit=rem, primes=primes)

    def factor(self, x: QuadInt) -> dict[QuadInt, int]:
        """
        Factor x and return a dict of factors whose product is exactly `x`.

        The unit part is folded into the first factor so users get a simple factor list
            (matching familiar integer-factorization APIs).

        Returns:
            dict: A simple dictionary containing the factorization similar to sympy's factorint.
        """
        factorization = self.factor_detail(x)
        unit = factorization.unit
        factors = factorization.primes

        if not factors:
            return {x: 1}

        # Pick any factor where factor * unit is already in factors,
        #   otherwise pick the minimum exponent...
        first_prime, first_k, first_prime_normed = min(
            ((x, y, x * unit) for x, y in factors.items()),
            key=functools.partial(_key, factors=factors),
        )

        if first_k == 1:
            del factors[first_prime]
        else:
            factors[first_prime] -= 1

        folded = first_prime_normed
        factors[folded] = factors.get(folded, 0) + 1
        return factors

    @classmethod
    def accept_override(cls, D: int, den: int, default_den: int) -> bool:  # ruff: ignore[unused-class-method-parameter]
        """Should this class be used for the given values?"""
        return True
