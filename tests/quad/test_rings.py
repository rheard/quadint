from __future__ import annotations

import os
import random
import sys
import threading
import warnings

from decimal import ROUND_HALF_EVEN, Decimal, localcontext
from fractions import Fraction
from itertools import islice
from math import floor, gcd, isqrt, prod
from pathlib import Path
from typing import TYPE_CHECKING

import pytest

from sympy import isprime

import quadint

from quadint import Ideal, QuadInt, complexint, dualint, eisensteinint
from quadint.quad import Factorization, QuadraticRing
from quadint.quad.rings import Clark69Ring, HarperRing, RealNormEuclidRing
from quadint.quad.rings.base import _round_div  # ruff: ignore[import-private-name]
from quadint.quad.rings.harper import _POST_HARDCODED, _replace_prime_factor  # ruff: ignore[import-private-name]
from quadint.quad.rings.norm_euclid import _hyperbola_branch_centers  # ruff: ignore[import-private-name]
from tests.quad.test_int import QuadIntTests

if TYPE_CHECKING:
    from types import FrameType

ZN19 = QuadraticRing(-19)
ZN17 = QuadraticRing(-17)
ZN11 = QuadraticRing(-11)
ZN7 = QuadraticRing(-7)
ZN5 = QuadraticRing(-5)
ZN2 = QuadraticRing(-2)
Z1 = QuadraticRing(1)
Z2 = QuadraticRing(2)
Z5 = QuadraticRing(5)
Z15 = QuadraticRing(15)
Z69 = QuadraticRing(69)

ZI = QuadraticRing(-1)
ZE = QuadraticRing(-3)


def ideal_prod(ring: QuadraticRing, factors: tuple[Ideal, ...]) -> Ideal:
    """Return the product of a tuple of ideals."""
    return prod(factors, start=ring.unit_ideal())


def brute_norm_solutions(ring: QuadraticRing, n: int, max_b: int) -> set[QuadInt]:
    """Return every element (a + b*sqrt(D)) / den of the ring with norm n and |b| <= max_b, by brute force."""
    target = n * ring.den * ring.den
    out: set[QuadInt] = set()
    for b in range(-max_b, max_b + 1):
        a_squared = target + ring.D * b * b
        if a_squared < 0:
            continue

        a = isqrt(a_squared)
        if a * a != a_squared:
            continue

        for signed_a in {a, -a}:
            if ring.den == 1 or not (signed_a ^ b) & 1:
                out.add(ring(signed_a, b))

    return out


def norm_multiset(primes: dict[QuadInt, int]) -> list[int]:
    """Return sorted list of norms with multiplicity."""
    out: list[int] = []
    for p, k in primes.items():
        out.extend([abs(p)] * k)
    out.sort()
    return out


@pytest.mark.skipif(
    os.getenv("CI", "").lower() not in {"1", "true", "yes"},
    reason="Compiled-only test",
)
def test_compiled_tests():
    """Verify that we are running these tests with a compiled version of quadint"""
    path = Path(quadint.__file__)
    assert path.suffix.lower() != ".py"


class RingTests:
    """Support methods for testing QuadraticRing singleton behavior"""

    @staticmethod
    def assert_same_ring_obj(a: QuadraticRing, b: QuadraticRing):
        """Validate rings are literally the same object and have same parameters"""
        assert a.D == b.D
        assert a.den == b.den
        assert a is b

    @staticmethod
    def assert_diff_ring_obj(a: QuadraticRing, b: QuadraticRing):
        """Validate rings are different objects (identity differs)"""
        assert a is not b


class TestQuadraticRing(RingTests):
    """Tests for the QuadraticRing behavior"""

    @pytest.mark.parametrize(
        ("x", "ring", "expected"),
        [
            (3, Z2, True),
            (2.0, Z2, True),
            (2.5, Z2, False),
            (1 + 2j, ZI, True),
            (1.5j, ZI, False),
            (0.5 + 1j, ZI, False),
            (3 + 0j, Z2, True),  # it equals Z2's integer 3
            (1j, Z2, False),  # only the Gaussian integers reach past the real axis
            (float("nan"), ZI, False),
            (complex(float("inf"), 0), ZI, False),
        ],
        ids=repr,
    )
    def test_contains_python_numbers(self, x: complex, ring: QuadraticRing, expected: bool):  # ruff: ignore[boolean-annotated-positional-parameter]
        """A Python number should be in a ring exactly when some element of the ring equals it."""
        assert (x in ring) is expected

    @pytest.mark.parametrize("ring", [ZI, ZE, QuadraticRing(-3, 1), Z2, Z5, Z1, QuadraticRing(0)], ids=repr)
    def test_contains_other_rings_integers(self, ring: QuadraticRing):
        """Another ring's integers are in every ring, as they equal its integers, but its other elements are not."""
        for n in (0, 1, -3, 2**70):
            for x in (complexint(n), eisensteinint(n), Z5.from_obj(n), QuadraticRing(1, 1).from_obj(n)):
                assert x in ring

        assert complexint(1, 1) not in ZE
        assert eisensteinint(0, 1) not in ZI
        assert QuadraticRing(-3, 1)(0, 1) not in ZE  # sqrt(-3), like the elements of another ring it equals none of

    @pytest.mark.skipif(os.getenv("CI", "").lower() not in {"1", "true", "yes"}, reason="Compiled-only test")
    @pytest.mark.parametrize(
        "ring",
        [ZI, ZE, QuadraticRing(5, 1), QuadraticRing(14), QuadraticRing(0), QuadraticRing(1, 1)],
        ids=repr,
    )
    def test_parameters_are_read_only(self, ring: QuadraticRing):
        """Every QuadraticRing(D, den) is one cached ring hashed by D and den, so they can't change under its users."""
        for name in ("D", "den"):
            with pytest.raises(AttributeError, match="not writable"):
                setattr(ring, name, getattr(ring, name))

        assert QuadraticRing(ring.D, ring.den) is ring

    def test_same_instance_default_den(self):
        """QuadraticRing(D) should be a singleton per (D, default_den)"""
        q1 = QuadraticRing(-1)
        q2 = QuadraticRing(-1)
        self.assert_same_ring_obj(q1, q2)

    def test_same_instance_none_den(self):
        """QuadraticRing(D) and QuadraticRing(D, None) should be the same object"""
        q1 = QuadraticRing(5)
        q2 = QuadraticRing(5, None)
        self.assert_same_ring_obj(q1, q2)
        assert q1.den == 2  # 5 % 4 == 1 -> default den=2

    def test_same_instance_explicit_default_den(self):
        """QuadraticRing(D, den=<computed default>) should match QuadraticRing(D)"""
        # D=-3 -> default den=2
        q1 = QuadraticRing(-3)
        q2 = QuadraticRing(-3, 2)
        self.assert_same_ring_obj(q1, q2)

        # D=-1 -> default den=1
        q3 = QuadraticRing(-1)
        q4 = QuadraticRing(-1, 1)
        self.assert_same_ring_obj(q3, q4)

    def test_different_den(self):
        """QuadraticRing(D, den=...) must singleton by (D, den) key"""
        q_default = QuadraticRing(-3)  # default den=2
        q_other = QuadraticRing(-3, 1)  # non-maximal order (or at least non-default)
        self.assert_diff_ring_obj(q_default, q_other)

        assert q_default.D == q_other.D
        assert q_default.den != q_other.den

    def test_different_D(self):
        """Different D must produce different ring objects"""
        q1 = QuadraticRing(-1)
        q2 = QuadraticRing(-2)
        self.assert_diff_ring_obj(q1, q2)

    @pytest.mark.parametrize("den", [0, 3, -1])
    def test_invalid_den_rejected(self, den: int):
        """Only den=1 or den=2 are supported by QuadraticRing."""
        with pytest.raises(ValueError, match="den must be 1 or 2"):
            _ = QuadraticRing(5, den)

    @pytest.mark.parametrize("D", [-1, -2, 0, 2, 3, 14, -5, 8], ids=str)
    def test_den_two_needs_d_one_mod_four(self, D: int):
        """With D % 4 != 1, (1 + sqrt(D))/2 squared is not back in the ring, so den=2 would not be a ring at all."""
        with pytest.raises(ValueError, match=r"den=2 needs D % 4 == 1"):
            _ = QuadraticRing(D, 2)

    @pytest.mark.parametrize(
        ("D", "den"),
        [
            (5, 1),  # Z[sqrt(5)], conductor 2 in Q(sqrt(5))
            (-3, 1),  # Z[sqrt(-3)], conductor 2 in Q(sqrt(-3))
            (1, 1),  # the split-complex integers
            (-27, 2),  # Z[(1 + sqrt(-27))/2], conductor 3 in Q(sqrt(-3))
            (45, 2),  # Z[(1 + sqrt(45))/2], conductor 3 in Q(sqrt(5))
        ],
        ids=str,
    )
    def test_non_maximal_orders_still_allowed(self, D: int, den: int):
        """Every quadratic order is den=1, or den=2 with D % 4 == 1, so each of these is still a (closed) ring."""
        ring = QuadraticRing(D, den)
        assert ring.den == den

        if den == 1:
            w = ring(0, 1)  # sqrt(D)
            assert w * w == D
        else:
            w = ring(1, 1)  # (1 + sqrt(D))/2, a root of x**2 - x - (D - 1)/4
            assert w * w == w + (D - 1) // 4

    def test_repeated_calls_do_not_mutate_cached_instance(self):
        """Repeated construction should not corrupt cached fields"""
        q = QuadraticRing(1)  # default den=2
        assert q.D == 1
        assert q.den == 2

        # Repeat a bunch of times; should remain stable
        for _ in range(100):
            q2 = QuadraticRing(1, None)
            self.assert_same_ring_obj(q, q2)

    def test_registered_subclasses(self):
        """
        Validate that subclasses of QuadInt are registered with their default rings,
            and they use that type successfully.
        """
        assert isinstance(ZI(1, 2), complexint)
        assert ZI.DEFAULT_KLASS is complexint

        assert isinstance(ZI.one, complexint)

        # Now verify complexint isn't returned for another order of Q(i), here Z[2i]
        non_default_ZI = QuadraticRing(-4)
        assert non_default_ZI.DEFAULT_KLASS is not complexint

        a = non_default_ZI(2, 4)
        assert not isinstance(a, complexint)
        assert not isinstance(non_default_ZI.one, complexint)


def _from_sympy(frame: FrameType) -> bool:
    """Is this frame a sympy function? The ring checks call some, which lets a profile function see inside them."""
    return frame.f_globals.get("__name__", "").startswith("sympy")


class TestFirstConstruction:
    """
    Tests for the first QuadraticRing(D) of a key, which decides the ring's class.

    Each needs a ring no other test makes: 1000030 = 2 * 5 * 100003, 1000070 = 2 * 5 * 97 * 1031 and
        1000102 = 2 * 101 * 4951 are squarefree with class numbers 2, 4 and 2, so HarperRing builds a candidate for each
        and turns it down.
    """

    def test_candidate_is_not_published(self):
        """No caller should get HarperRing's candidate while it checks the candidate's class group."""
        D = 1_000_030
        assert (D, 1) not in QuadraticRing._CACHE, f"another test made QuadraticRing({D}) first"
        seen = []

        def profile(frame: FrameType, event: str, _arg: object) -> None:
            if event == "call" and _from_sympy(frame):
                seen.append(QuadraticRing._CACHE.get((D, 1)))

        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            ring = QuadraticRing(D)
        finally:
            sys.setprofile(previous)

        assert type(ring) is QuadraticRing
        assert seen  # the checks ran while profile watched
        assert all(cached is None for cached in seen)

    def test_concurrent_first_calls_get_one_ring(self):
        """A call made while another is still deciding the ring's class should get that ring, and not make another."""
        D = 1_000_070
        assert (D, 1) not in QuadraticRing._CACHE, f"another test made QuadraticRing({D}) first"
        holding, release = threading.Event(), threading.Event()
        rings: dict[str, QuadraticRing] = {}

        def hold_at_sympy(frame: FrameType, event: str, _arg: object) -> None:
            # The first sympy call comes while the ring's class is being decided
            if event == "call" and not holding.is_set() and _from_sympy(frame):
                holding.set()
                release.wait(10)

        def first() -> None:
            sys.setprofile(hold_at_sympy)  # only for this thread
            try:
                rings["first"] = QuadraticRing(D)
            finally:
                sys.setprofile(None)

        def second() -> None:
            rings["second"] = QuadraticRing(D)

        first_thread, second_thread = threading.Thread(target=first), threading.Thread(target=second)
        first_thread.start()
        try:
            assert holding.wait(10)
            second_thread.start()
            second_thread.join(0.5)  # unsynchronized, the second call makes a ring of its own in this time
        finally:
            release.set()

        first_thread.join(10)
        second_thread.join(10)
        assert rings["first"] is rings["second"] is QuadraticRing(D)

    def test_check_called_directly_leaves_no_ring(self):
        """A class check called directly, with no choice going on, checks a candidate that never becomes the ring."""
        D = 1_000_102
        assert (D, 1) not in QuadraticRing._CACHE, f"another test made QuadraticRing({D}) first"

        assert not HarperRing.accept_override(D, 1, 1)
        assert (D, 1) not in QuadraticRing._CACHE

        # Built directly, the subclass doesn't make a ring of its own either: QuadraticRing(D) chooses
        with pytest.raises(TypeError, match="no HarperRing"):
            HarperRing(D)

        assert type(QuadraticRing(D)) is QuadraticRing
        assert not QuadraticRing(D).supports_division()

    def test_subclass_built_directly(self):
        """A subclass built directly gives the ring QuadraticRing(D) chose, when it is of the subclass, or raises."""
        assert HarperRing(14) is QuadraticRing(14)
        assert RealNormEuclidRing(14) is QuadraticRing(14)  # a HarperRing is one too

        for D in (2, 69):  # a norm-Euclidean ring, and Clark's
            with pytest.raises(TypeError, match="no HarperRing"):
                HarperRing(D)


class TestRingCapabilities:
    """Tests for lightweight capability helpers on QuadraticRing."""

    @pytest.mark.parametrize(
        ("ring", "expected"),
        [
            (QuadraticRing(-1), True),
            (QuadraticRing(-7), True),
            (QuadraticRing(0), True),
            (QuadraticRing(1), True),
            (QuadraticRing(15), False),
            (QuadraticRing(16), False),
            (QuadraticRing(-17), False),
            (QuadraticRing(-19), False),
            (QuadraticRing(-3, 1), False),
        ],
        ids=str,
    )
    def test_supports_division(self, ring: QuadraticRing, *, expected: bool):
        """supports_division should mirror whether this ring has a divmod implementation."""
        assert ring.supports_division() is expected

    def test_supports_division_matches_runtime_behavior(self):
        """Unsupported rings should raise NotImplementedError from division operations."""
        supported = QuadraticRing(-1)
        unsupported = QuadraticRing(15)

        assert supported.supports_division() is True
        assert unsupported.supports_division() is False

        x = supported(5, 2)
        y = supported(3, -1)
        q, r = divmod(x, y)
        assert x == q * y + r

        with pytest.raises(NotImplementedError):
            _ = divmod(unsupported(5, 2), unsupported(3, -1))

    @pytest.mark.parametrize(
        ("ring", "expected"),
        [
            (QuadraticRing(-1), True),
            (QuadraticRing(-2), True),
            (QuadraticRing(-3), True),
            (QuadraticRing(-7), True),
            (QuadraticRing(-11), True),
            (QuadraticRing(-19), True),
            (QuadraticRing(2), True),
            (QuadraticRing(14), True),  # Harper
            (QuadraticRing(69), True),  # Clark
            (QuadraticRing(10), False),  # class number 2
            (QuadraticRing(5, 1), False),  # not maximal
            (QuadraticRing(-3, 1), False),
            (QuadraticRing(-17), False),
            (QuadraticRing(0), False),
            (QuadraticRing(1), False),
        ],
        ids=str,
    )
    def test_supports_factorization(self, ring: QuadraticRing, *, expected: bool):
        """supports_factorization should say whether the ring is a PID, the rings where factoring is unique."""
        assert ring.supports_factorization() is expected

    def test_supports_factorization_matches_runtime_behavior(self):
        """Unsupported rings should raise NotImplementedError from factorization operations."""
        supported = QuadraticRing(-1)
        unsupported = QuadraticRing(10)

        assert supported.supports_factorization() is True
        assert unsupported.supports_factorization() is False

        factors = supported(5, 2).factor_detail()
        assert isinstance(factors, Factorization)

        with pytest.raises(NotImplementedError):
            _ = unsupported(5, 2).factor_detail()

    def test_pid_matches_class_number(self):
        """
        _is_pid has to agree with the class number, which it no longer works out.

        Imaginary rings take the list of the nine with class number one instead, and real ones stop at the first ideal
            without a generator. Every other order, like the dual and split integers, is never a PID.
        """
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # HarperRing's, about each D that is not squarefree

            for D in range(-300, 300):
                for den in (1, 2):
                    if den == 2 and D % 4 != 1:
                        continue

                    ring = QuadraticRing(D, den)
                    is_pid = ring._is_pid()  # before the class number, so it can't just look at the classes
                    try:
                        expected = ring.class_number == 1
                    except NotImplementedError:
                        expected = False

                    assert is_pid is expected, f"Wrong for D={D}, den={den}"

    @pytest.mark.usefixtures("hang_guard")
    def test_pid_check_skips_class_groups(self):
        """
        Telling that a ring is not a PID doesn't take its class group, which here would take practically forever.

        An imaginary class group takes time in proportion to |D|, and this real one has a class number that genus theory
            makes a multiple of 128, but building these rings and giving up on gcd has to be instant.
        """
        for ring in (QuadraticRing(-(10**12 + 39)), QuadraticRing(2 * 3 * 5 * 7 * 11 * 13 * 17 * 19 * 23)):
            assert type(ring) is QuadraticRing
            assert ring.supports_factorization() is False
            with pytest.raises(NotImplementedError, match="principal ideal domain"):
                ring.one.gcd(ring.one * 2)


class TestIdentityChecksWithQuadInt(RingTests):
    """Tests that rely on QuadInt.assert_same_ring using identity"""

    def test_elements_from_separate_ring_construction_can_mix(self):
        """If ring is cached, elements built via separate QuadraticRing(D) calls must interoperate."""
        Q1 = QuadraticRing(-1)
        Q2 = QuadraticRing(-1)

        # If caching is broken, this would raise TypeError in assert_same_ring (identity mismatch)
        a = QuadInt(1, 2, Q1)
        b = QuadInt(3, 4, Q2)

        c = a + b
        assert isinstance(c, QuadInt)
        assert c.a == 4
        assert c.b == 6
        assert c.ring is Q1  # result keeps self.ring

    def test_elements_from_different_den_do_not_mix(self):
        """Identity checks should still protect against mixing different rings (even with same D)."""
        Q_default = QuadraticRing(-3)  # den=2
        Q_other = QuadraticRing(-3, 1)  # den=1

        a = QuadInt(2, 0, Q_default)  # ok parity for den=2
        b = QuadInt(1, 0, Q_other)

        with pytest.raises(TypeError):
            _ = a + b

    def test_ring_method_rejects_another_rings_elements(self):
        """Called directly, a ring's method checks its elements, as an element's method does before calling it."""
        x = dualint(1, 1)
        assert x.exact_div(x) == 1
        with pytest.raises(TypeError, match="different rings"):
            _ = QuadraticRing(-1).exact_div(x, x)  # Z[i]'s D on dual numerators gave 2

    @pytest.mark.parametrize(
        "ring",
        [
            QuadraticRing(-1),  # norm-Euclidean
            QuadraticRing(-19),  # a PID without division
            QuadraticRing(14),  # Harper
            QuadraticRing(69),  # Clark
            QuadraticRing(-5),  # no PID
            QuadraticRing(0),  # dual
            QuadraticRing(1, 1),  # split
            QuadraticRing(1),
            QuadraticRing(-3, 1),  # not maximal
        ],
        ids=repr,
    )
    def test_ring_methods_check_both_elements(self, ring: QuadraticRing):
        """Every ring method that takes elements raises TypeError for another ring's, before anything can go wrong."""
        other = QuadraticRing(-2)
        x, y = other(6, 2), other(2, 0)
        calls = [
            lambda: ring.divmod(x, y),
            lambda: ring.exact_div(x, y),
            lambda: ring.divides(x, y),
            lambda: ring.gcd(x, y),
            lambda: ring.xgcd(x, y),
            lambda: ring.inv_mod(x, y),
            lambda: ring.factor(x),
            lambda: ring.factor_detail(x),
            lambda: ring.exact_div(ring.one, y),
            lambda: ring.gcd(x, ring.one),
        ]
        for call in calls:
            with pytest.raises(TypeError, match="different rings"):
                call()


def _rand_elem(rng: random.Random, Q: QuadraticRing, bound: int) -> QuadInt:
    """Create a random ring element while respecting den=2 parity constraints."""
    a = rng.randint(-bound, bound)
    b = rng.randint(-bound, bound)

    if Q.den == 2 and ((a ^ b) & 1):
        b += 1

    return Q(a, b)


def _small_elements(Q: QuadraticRing, bound: int) -> list[QuadInt]:
    """Return all elements in a small numerator box for this ring."""
    elems = []
    for a in range(-bound, bound + 1):
        for b in range(-bound, bound + 1):
            if Q.den == 2 and ((a ^ b) & 1):
                continue

            elems.append(Q(a, b))

    return elems


class TestClark69EuclideanFunction:
    """Unit tests for the Euclidean function used by the D=69 division algorithm."""

    def test_phi69_basic_integer_values(self):
        """phi(0)=0, phi(1)=1, and the only tweak is 23 -> 26 (multiplicatively)."""
        assert Z69._phi_from_abs_norm(0) == 0
        assert Z69._phi_from_abs_norm(1) == 1
        assert Z69._phi_from_abs_norm(-1) == 1

        assert Z69._phi_from_abs_norm(23) == 26
        assert Z69._phi_from_abs_norm(-23) == 26

        assert Z69._phi_from_abs_norm(23 * 23) == 26 * 26
        assert Z69._phi_from_abs_norm(11) == 11
        assert Z69._phi_from_abs_norm(23 * 11) == 26 * 11

    def test_phi69_matches_known_prime_above_23(self):
        """
        In Z[(1+sqrt(69))/2], the elements (23 ± 3*sqrt(69))/2 have norm -23.
        So phi should map them to 26.
        """
        assert Z69.den == 2

        p = Z69(23, 3)
        assert abs(p) == -23
        assert Z69.phi(p) == 26

        p_conj = p.conjugate()
        assert abs(p_conj) == -23
        assert Z69.phi(p_conj) == 26

    def test_phi69_sign_and_conjugation_invariant(self):
        """Phi depends only on |N(x)|, so it's invariant under x -> -x and conjugation."""
        rng = random.Random(69_000)
        for _ in range(200):
            x = _rand_elem(rng, Z69, 10_000)
            assert Z69.phi(x) == Z69.phi(-x)
            assert Z69.phi(x) == Z69.phi(x.conjugate())

    def test_phi69_is_multiplicative(self):
        """Sanity: phi(xy) == phi(x)*phi(y) because |N| is multiplicative and v23 adds."""
        rng = random.Random(69_001)
        for _ in range(200):
            x = _rand_elem(rng, Z69, 2_000)
            y = _rand_elem(rng, Z69, 2_000)
            if not x or not y:
                continue
            assert Z69.phi(x * y) == Z69.phi(x) * Z69.phi(y)


class TestDivClark69:
    """Integration tests for the D=69 division algorithm."""

    def test_ring69_supports_division(self):
        """Once the D=69 ring override is installed, QuadraticRing(69) must support divmod."""
        assert Z69.den == 2
        assert Z69.supports_division() is True

    def test_divmod_zero_divisor_raises(self):
        """Division by 0 should raise."""
        x = Z69(10, 2)
        with pytest.raises(ZeroDivisionError):
            divmod(x, Z69.zero)

    def test_divmod_random_remainder_is_phi_reducing(self):
        """
        For a Euclidean function phi, divmod must satisfy x=qy+r and phi(r) < phi(y) (or r==0).
        Mirrors your existing norm-reduction randomized test, but uses phi69.
        """
        rng = random.Random(69_123)

        for bound in (50, 5000):
            for _ in range(40):
                x = _rand_elem(rng, Z69, bound)
                y = _rand_elem(rng, Z69, bound)

                while not y:
                    y = _rand_elem(rng, Z69, bound)

                # Skip torsion units; Euclidean condition would force remainder 0 anyway.
                if abs(abs(y)) == 1:
                    continue

                q, r = divmod(x, y)

                assert x == q * y + r, f"division identity failed: x={x}, y={y}, q={q}, r={r}"

                # Membership / parity sanity in den=2 ring.
                assert q.ring is Z69
                assert r.ring is Z69
                assert ((q.a ^ q.b) & 1) == 0
                assert ((r.a ^ r.b) & 1) == 0

                assert Z69.phi(r) < Z69.phi(y), f"phi did not reduce: x={x}, y={y}, q={q}, r={r}"

    def test_harper_ring_similar(self):
        """While the Harper ring is not required to produce identical results, some are (and logically should be)"""
        # QuadraticRing(69) is Clark's ring, so HarperRing(69) raises TypeError, but a class check's candidate is a
        #   genuine HarperRing for D=69 (that never becomes the ring for it), which finds its admissible pair itself.
        #   Fwiw, the admissible pair that would be hardcoded is: ((-5-1*sqrt(69))/2, (-5-3*sqrt(69))/2)
        H69 = HarperRing._candidate(69, 2)
        assert type(Z69) is Clark69Ring
        assert type(H69) is HarperRing

        a1 = Z69(69 * 2, 420)
        a2 = H69(69 * 2, 420)

        b1 = Z69(13, 37)
        b2 = H69(13, 37)

        q1, r1 = divmod(a1, b1)
        q2, r2 = divmod(a2, b2)

        # Note that because we're forcing different rings, equality breaks down because we rely on instance checks.
        #   As long as users just stick to using QuadraticRing(69) then this won't be a problem for them...
        assert q1.a == q2.a
        assert q1.b == q2.b
        assert r1.a == r2.a
        assert r1.b == r2.b

    def test_clark_regression_pair_phi_fix(self):
        """
        Regression inspired by the standard D=69 obstruction near primes over 23.

        Let
            y = (23 + 3*sqrt(69))/2   with |N(y)| = 23  and phi(y)=26,
            x = 18 + 2*sqrt(69).

        The naive q=1 step gives remainder r0 = x - y = (13 + sqrt(69))/2 with |N(r0)|=25,
        which is not norm-reducing (25 > 23), but is phi-reducing (25 < 26).
        """
        y = Z69(23, 3)
        x = Z69(36, 4)  # == 18 + 2*sqrt(69)

        # Verify the "naive" step math.
        r0 = x - y
        assert abs(abs(r0)) == 25
        assert abs(abs(y)) == 23
        assert Z69.phi(r0) == 25
        assert Z69.phi(y) == 26
        assert Z69.phi(r0) < Z69.phi(y)

        # And verify divmod actually produces a phi-reducing remainder.
        q, r = divmod(x, y)
        assert x == q * y + r
        assert Z69.phi(r) < Z69.phi(y)

    def test_euclid_loop_terminates_and_phi_strictly_decreases(self):
        """A tiny Euclidean-algorithm loop should strictly decrease phi and terminate quickly."""
        a = Z69(36, 4)  # 18 + 2*sqrt(69)
        b = Z69(23, 3)  # (23 + 3*sqrt(69))/2

        steps = 0
        while b:
            q, r = divmod(a, b)
            assert a == q * b + r
            assert Z69.phi(r) < Z69.phi(b)

            a, b = b, r
            steps += 1
            assert steps < 200, "Euclidean descent did not terminate (phi not strictly decreasing?)"

        # a is the last nonzero remainder: it must divide the original inputs.
        x0 = Z69(36, 4)
        assert (x0 % a) == 0


class TestRoundDiv:
    """Tests for _round_div, which centers the quotient search of every division."""

    def test_matches_fractions(self):
        """It is floor(n/d + 1/2) exactly, whatever the signs, so it moves by k when n/d does (n + k*d over d)."""
        for n in range(-60, 61):
            for d in (*range(-12, 0), *range(1, 13)):
                expected = floor(Fraction(n, d) + Fraction(1, 2))
                assert _round_div(n, d) == expected, (n, d)
                assert _round_div(n + 7 * d, d) == expected + 7, (n, d)


class TestHarperHelpers:
    """Tests for the standalone helper functions used by HarperRing."""

    @pytest.mark.parametrize(
        ("n", "p", "p_new", "expected"),
        [
            (0, 23, 26, 0),
            (1, 23, 26, 1),
            (-23, 23, 26, 26),
            (23**3 * 11, 23, 26, 26**3 * 11),
            (5 * 43 * 43, 43, 44, 5 * 44 * 44),
            (5 * 43 * 43, 5, 6, 6 * 43 * 43),
            (6, 5, 6, 6),
        ],
        ids=str,
    )
    def test_replace_prime_factor(self, n: int, p: int, p_new: int, expected: int):
        """Each factor p of |n| becomes p_new, like Clark's 23 -> 26 and Harper's p -> p + 1."""
        assert _replace_prime_factor(n, p, p_new) == expected

    @pytest.mark.parametrize(
        ("D", "den", "expected_disc"),
        [
            (14, None, 56),  # default den=1 -> disc = 4D
            (14, 1, 56),
            (23, None, 92),
            (23, 1, 92),
            (61, None, 61),  # default den=2 since 61 % 4 == 1
            (61, 2, 61),
            (61, 1, 244),  # explicit non-default order
            (69, None, 69),
            (69, 2, 69),
            (69, 1, 276),
        ],
        ids=str,
    )
    def test_disc_from_D_den(self, D: int, den: int | None, expected_disc: int):
        """Verify discriminant helper follows the den=1 vs den=2 convention."""
        assert QuadraticRing(D, den).discriminant() == expected_disc

    @pytest.mark.parametrize("bits", [8, 40, 1500], ids=str)
    def test_hyperbola_branch_centers_match_high_precision(self, bits: int):
        """The integer-only branch centers should match a high-precision Decimal computation, even past float range."""
        rng = random.Random(4_242 + bits)

        for D in (14, 23, 83, 94):
            for _ in range(200):
                num_b = rng.randint(-(2**bits), 2**bits)
                da = rng.randint(1, 2**bits) * rng.choice((-1, 1))  # da != 0, so no exact ties
                y_norm = rng.randint(1, 2**bits) * rng.choice((-1, 1))

                with localcontext() as ctx:
                    ctx.prec = bits + 100  # decimal digits, far more than the inputs need
                    t = Decimal(abs(da)) / Decimal(D).sqrt()
                    expected = sorted(
                        int(((num_b + s * t) / y_norm).to_integral_value(rounding=ROUND_HALF_EVEN)) for s in (-1, 1)
                    )

                assert sorted(_hyperbola_branch_centers(num_b, da, y_norm, D)) == expected


class TestHarperPariHelpers:
    """Tests for PARI-backed helpers used by HarperRing."""

    # Note: These methods don't actually use cypari anymore, we've dropped that requirement.
    #   But the tests are very useful to verify underlying machinery for rarely used real quadratic rings.

    @pytest.mark.parametrize(
        ("D", "den"),
        # Skip any principal generators
        [k for k, v in HarperRing._HARDCODED.items() if len(v) == 4],
        ids=str,
    )
    def test_find_admissible_witness_pair_known_cases(self, D: int, den: int):
        """Known Harper cases should yield an admissible prime pair via PARI search."""
        r = QuadraticRing(D, den)
        out = r._find_admissible_witness_primes()

        assert out is not None, f"expected admissible pair for D={D}, den={den}"
        assert isinstance(out, tuple)
        assert len(out) == 4
        assert all(isinstance(v, int) for v in out)

        p1, _, p2, _ = out
        assert HarperRing._HARDCODED[D, den] == out
        assert p1 > 1
        assert p2 > 1
        assert p1 != p2

    @pytest.mark.parametrize(
        ("D", "den"),
        # Only principal generators
        [k for k, v in HarperRing._HARDCODED.items() if len(v) == 2],
        ids=str,
    )
    def test_principal_generators_known_cases(self, D: int, den: int):
        """
        Stored generators should generate an admissible pair of prime ideals over the ring's witness primes.

        Not necessarily the very ideals the witness selects: D=71's generator over 5 generates the other ideal over 5,
            as it came from a search that took conjugates too, but every pairing over 5 and 23 is admissible there.
        """
        r = QuadraticRing(D, den)
        p1, _, p2, _ = r._find_admissible_witness_primes()
        stored = HarperRing._HARDCODED[D, den]
        assert all(isinstance(v, QuadInt) for v in stored)

        datas = []
        for pi in stored:
            (data,) = [d for d in r.prime_ideals_data_over(abs(abs(pi))) if d.ideal == r.ideal(pi)]
            datas.append(data)

        assert {data.p for data in datas} == {p1, p2}
        assert r._is_admissible_pair(datas[0], datas[1], r.fundamental_unit())

    def test_selected_ideal_gets_the_weight(self):
        """Each prime ideal over a split p has its own generator, so phi weights the selected one, not its conjugate."""
        ring = QuadraticRing(38)
        assert ring._find_admissible_witness_primes() == (11, 1, 13, 1)

        left, right = ring.prime_ideals_over(13)
        for i, ideal in enumerate((left, right), 1):
            assert ring.ideal(ring._principal_generator_from_witness_prime(13, i)) == ideal

        x = ring(5, -1)  # generates left, the selected ideal over 13
        assert ring.ideal(x) == left
        assert ring.phi(x) == 14
        assert ring.phi(x.conjugate()) == 13

    @pytest.mark.parametrize("D", [38, 101, 113, 137])  # 113 and 137 used to weight a pair that is not admissible
    def test_runtime_generators_generate_the_checked_pair(self, D: int):
        """The generators found at runtime should generate the prime ideals the admissible pair was checked with."""
        ring = QuadraticRing(D)
        assert isinstance(ring, HarperRing)
        assert (ring.D, ring.den) not in HarperRing._HARDCODED

        witness = ring._find_admissible_witness_primes()
        assert witness is not None
        p1, i1, p2, i2 = witness
        selected = {ring.prime_ideals_data_over(p1)[i1 - 1].ideal, ring.prime_ideals_data_over(p2)[i2 - 1].ideal}
        assert {ring.ideal(pi) for pi in ring._principal_generators_from_witness(witness)} == selected

    @pytest.mark.parametrize(("D", "den"), sorted(_POST_HARDCODED), ids=str)
    def test_post_hardcoded_generators_have_the_witness_norms(self, D: int, den: int):
        """Each recorded pair of generators should have two different prime norms, the ring's witness primes."""
        Q = QuadraticRing(D, den)
        norms = {abs(abs(Q(a, b))) for a, b in _POST_HARDCODED[D, den]}
        assert len(norms) == 2
        assert all(isprime(n) for n in norms)

        witness = HarperRing._HARDCODED[D, den]
        if len(witness) == 4 and D != 14:  # D=14 keeps Harper's own generators, which use other primes
            assert norms == {witness[0], witness[2]}


class TestPrimeIdealDataOver:
    """Tests for QuadraticRing.prime_ideals_data_over."""

    @staticmethod
    def _root_polynomial_value(ring: QuadraticRing, root: int) -> int:
        """Evaluate the integral-basis defining polynomial at root."""
        if ring.den == 1:
            return root * root - ring.D

        constant = (1 - ring.D) // 4
        return root * root - root + constant

    def test_matches_prime_ideals_over(self):
        """prime_ideals_over should be the ideal-only view of prime_ideals_data_over."""
        ring = QuadraticRing(-5)
        data = ring.prime_ideals_data_over(3)

        assert tuple(item.ideal for item in data) == ring.prime_ideals_over(3)
        assert all(item.ring is ring for item in data)
        assert all(item.p == 3 for item in data)

    def test_split_prime_data(self):
        """A split rational prime should record both roots and the corresponding prime ideals."""
        ring = QuadraticRing(-5)
        data = ring.prime_ideals_data_over(3)

        assert len(data) == 2
        assert tuple(item.index for item in data) == (1, 2)
        assert {item.root for item in data} == {1, 2}
        assert {item.ideal.hnf for item in data} == {(3, 1, 1), (3, 2, 1)}

        for item in data:
            assert item.root is not None
            assert (item.root * item.root - ring.D) % item.p == 0
            assert item.ideal.norm == item.p
            assert item.ideal.is_prime
            assert item.p in item.ideal

        assert ideal_prod(ring, tuple(item.ideal for item in data)) == ring.ideal(3)

    def test_inert_prime_data(self):
        """An inert rational prime should have no defining root and remain the ideal (p)."""
        data = ZI.prime_ideals_data_over(3)

        assert len(data) == 1

        item = data[0]
        assert item.ring is ZI
        assert item.p == 3
        assert item.index == 1
        assert item.root is None
        assert item.root_p2() is None
        assert item.ideal == ZI.ideal(3)
        assert item.ideal.norm == 9
        assert item.ideal.is_prime

    def test_ramified_prime_data(self):
        """A ramified rational prime should have one root and square to the principal ideal (p)."""
        data = ZI.prime_ideals_data_over(2)

        assert len(data) == 1

        item = data[0]
        assert item.root == 1
        assert (item.root * item.root - ZI.D) % item.p == 0
        assert item.root_p2() is None
        assert item.ideal.norm == 2
        assert item.ideal.is_prime
        assert item.ideal**2 == ZI.ideal(2)

    def test_den_two_prime_data(self):
        """Prime-ideal data should use the half-integral basis polynomial when den is 2."""
        ring = Z5
        data = ring.prime_ideals_data_over(11)

        assert ring.den == 2
        assert len(data) == 2
        assert {item.root for item in data} == {4, 8}

        for item in data:
            assert item.root is not None
            assert (item.root * item.root - item.root - 1) % item.p == 0
            assert item.ideal.norm == item.p
            assert item.ideal.is_prime
            assert item.p in item.ideal

        assert ideal_prod(ring, tuple(item.ideal for item in data)) == ring.ideal(11)

    def test_root_p2_den_one(self):
        """For odd unramified split primes, root_p2 should lift the root to a solution modulo p squared."""
        ring = QuadraticRing(14)
        data = ring.prime_ideals_data_over(5)

        assert len(data) == 2

        for item in data:
            assert item.root is not None
            assert item.root_p2() is not None
            assert item.root_p2() % item.p == item.root
            assert (item.root_p2() * item.root_p2() - ring.D) % (item.p * item.p) == 0

    def test_root_p2_den_two(self):
        """The p squared lift should also satisfy the den=2 defining polynomial modulo p squared."""
        ring = Z5
        data = ring.prime_ideals_data_over(11)

        assert ring.den == 2
        assert len(data) == 2

        for item in data:
            assert item.root is not None
            assert item.root_p2() is not None
            assert item.root_p2() % item.p == item.root
            assert (item.root_p2() * item.root_p2() - item.root_p2() - 1) % (item.p * item.p) == 0

    def test_root_p2_is_cached_on_data_object(self):
        """Repeated root_p2 access should reuse the stored lift on the PrimeIdealData object."""
        item = QuadraticRing(14).prime_ideals_data_over(5)[0]

        first = item.root_p2()
        second = item.root_p2()

        assert first is not None
        assert first is second

    @pytest.mark.parametrize("p", [-3, 0, 1, 4, 9], ids=str)
    def test_invalid(self, p: int):
        """Only rational primes should be accepted by prime_ideals_data_over."""
        with pytest.raises(ValueError, match="prime"):
            _ = ZI.prime_ideals_data_over(p)


class TestPrimeIdealsOver:
    """Tests for QuadraticRing.prime_ideals_over."""

    @pytest.mark.parametrize(
        ("ring", "p", "expected_norms"),
        [
            (ZI, 5, (5, 5)),  # split in Z[i]
            (ZI, 3, (9,)),  # inert in Z[i]
            (ZI, 2, (2,)),  # ramified in Z[i]
            (ZN7, 2, (2, 2)),  # split in den=2 imaginary order
            (QuadraticRing(10), 3, (3, 3)),  # split in a real quadratic order
            (QuadraticRing(10), 7, (49,)),  # inert in a real quadratic order
            (Z5, 5, (5,)),  # ramified in a den=2 real quadratic order
        ],
        ids=str,
    )
    def test_decomposition(self, ring: QuadraticRing, p: int, expected_norms: tuple[int, ...]):
        """Prime ideals over p should have the expected splitting type and reconstruct (p)."""
        ideals = ring.prime_ideals_over(p)

        assert tuple(ideal.norm for ideal in ideals) == expected_norms
        assert all(ideal.is_prime for ideal in ideals)
        assert all(p in ideal for ideal in ideals)

        if len(ideals) == 1 and ideals[0].norm == p:
            assert ideals[0] ** 2 == ring.ideal(p)
        else:
            assert ideal_prod(ring, ideals) == ring.ideal(p)

    @pytest.mark.parametrize(
        ("ring", "p"),
        [
            (ZI, 5),
            (ZN7, 2),
            (QuadraticRing(10), 3),
            (QuadraticRing(10), 7),
            (Z5, 5),
        ],
        ids=str,
    )
    def test_roots(self, ring: QuadraticRing, p: int):
        """Prime ideals over p should correspond to roots of the integral-basis minimal polynomial mod p."""
        roots = set()
        for ideal in ring.prime_ideals_over(p):
            _, b, c = ideal.hnf
            if c == 1:
                roots.add((-b) % p)

        if ring.den == 1:
            expected_roots = {r for r in range(p) if (r * r - ring.D) % p == 0}
        else:
            constant = (1 - ring.D) // 4
            expected_roots = {r for r in range(p) if (r * r - r + constant) % p == 0}

        assert roots == expected_roots

    @pytest.mark.parametrize("p", [-3, 0, 1, 4, 9], ids=str)
    def test_invalid(self, p: int):
        """Only rational primes should be accepted."""
        with pytest.raises(ValueError, match="prime"):
            ZI.prime_ideals_over(p)


class TestElementsWithNorm:
    """Tests for finite norm-solution enumeration."""

    def test_gaussian_elements_with_norm_five(self):
        """The Gaussian elements of norm 5 are exactly the integer solutions to a**2 + b**2 = 5."""
        expected = {
            ZI(1, 2),
            ZI(1, -2),
            ZI(-1, 2),
            ZI(-1, -2),
            ZI(2, 1),
            ZI(2, -1),
            ZI(-2, 1),
            ZI(-2, -1),
        }

        actual = set(ZI.elements_with_norm(5))

        assert actual == expected
        assert all(abs(z) == 5 for z in actual)

    def test_gaussian_elements_with_norm_three_is_empty(self):
        """There are no Gaussian integers with norm 3 because a**2 + b**2 = 3 has no integer solution."""
        assert list(ZI.elements_with_norm(3)) == []

    def test_gaussian_elements_with_norm_zero(self):
        """The only Gaussian integer with norm 0 is 0."""
        assert list(ZI.elements_with_norm(0)) == [ZI(0, 0)]

    def test_negative_norm_is_empty_in_imaginary_order(self):
        """Imaginary quadratic norm forms are positive definite, so negative norms have no elements."""
        assert list(ZN5.elements_with_norm(-1)) == []
        assert list(ZN5.elements_with_norm(-3)) == []

    def test_eisenstein_units_have_norm_one(self):
        """The maximal order for D=-3 has exactly six elements of norm 1."""
        expected = {
            ZE(2, 0),
            ZE(-2, 0),
            ZE(1, 1),
            ZE(1, -1),
            ZE(-1, 1),
            ZE(-1, -1),
        }

        actual = set(ZE.elements_with_norm(1))

        assert actual == expected
        assert all(abs(z) == 1 for z in actual)

    def test_z_sqrt_minus_five_elements_with_norm_nine(self):
        """In Z[sqrt(-5)], the elements of norm 9 solve a**2 + 5*b**2 = 9."""
        expected = {
            ZN5(3, 0),
            ZN5(-3, 0),
            ZN5(2, 1),
            ZN5(2, -1),
            ZN5(-2, 1),
            ZN5(-2, -1),
        }

        actual = set(ZN5.elements_with_norm(9))

        assert actual == expected
        assert all(abs(z) == 9 for z in actual)

    def test_z_sqrt_minus_five_has_no_elements_with_norm_two_or_three(self):
        """The equations a**2 + 5*b**2 = 2 and a**2 + 5*b**2 = 3 have no integer solutions."""
        assert list(ZN5.elements_with_norm(2)) == []
        assert list(ZN5.elements_with_norm(3)) == []

    def test_real_norm_generator_yields_solutions(self):
        """The first several generated solutions to a**2 - 2*b**2 = -1 all have norm -1."""
        values = list(islice(Z2.elements_with_norm(-1), 12))

        assert len(values) == 12
        assert all(abs(z) == -1 for z in values)
        assert len(set(values)) == len(values)

    def test_real_norm_generator_includes_unit_orbit_values(self):
        """Solutions to a real norm equation include unit multiples of Pell seed solutions."""
        seed = Z2(1, 1)
        unit = Z2(3, 2)

        assert abs(seed) == -1
        assert abs(unit) == 1
        assert seed * unit == Z2(7, 5)
        assert seed * unit.conjugate() == Z2(-1, 1)

        values = set(islice(Z2.elements_with_norm(-1), 20))

        assert Z2(1, 1) in values
        assert Z2(-1, -1) in values
        assert Z2(7, 5) in values
        assert Z2(-1, 1) in values
        assert all(abs(z) == -1 for z in values)

    def test_real_norm_generator_stops_when_no_seed_solutions_exist(self):
        """The equation a**2 - 2*b**2 = 3 has no integer solution, so the iterator stops immediately."""
        assert list(Z2.elements_with_norm(3)) == []

    def test_real_norm_zero_has_only_zero_solution(self):
        """For nonsquare D, the equation a**2 - D*b**2 = 0 has only the zero solution."""
        assert list(Z2.elements_with_norm(0)) == [Z2(0, 0)]

    @pytest.mark.parametrize(
        ("D", "den"),
        [(-4, 1), (-8, 1), (-9, 1), (-12, 1), (-18, 1), (-27, 1), (-27, 2), (-63, 2), (-75, 2)],
        ids=str,
    )
    def test_imaginary_non_squarefree_matches_brute_force(self, D: int, den: int):
        """Non-maximal imaginary orders like Z[2i] = Z[sqrt(-4)] yield exactly the solutions brute force finds."""
        ring = QuadraticRing(D, den)
        for n in range(300):
            values = list(ring.elements_with_norm(n))

            assert len(values) == len(set(values))
            assert set(values) == brute_norm_solutions(ring, n, isqrt(n * den * den // -D) + 1)

    @pytest.mark.parametrize(
        ("D", "den"),
        [(-1, 1), (-2, 1), (-3, 1), (-3, 2), (-5, 1), (-7, 2), (-19, 2), (-59, 1), (-59, 2), (-163, 2)],
        ids=str,
    )
    def test_imaginary_matches_brute_force_in_order(self, D: int, den: int):
        """Imaginary orders yield exactly the solutions brute force finds, ordered by b and then a."""
        ring = QuadraticRing(D, den)
        for n in range(400):
            values = [(z.a, z.b) for z in ring.elements_with_norm(n)]
            expected = sorted((z.b, z.a) for z in brute_norm_solutions(ring, n, isqrt(n * den * den // -D) + 1))

            assert values == [(a, b) for b, a in expected]

    @pytest.mark.parametrize(("D", "den"), [(-2, 1), (-5, 1), (-12, 1), (-59, 1), (-59, 2), (-163, 2)], ids=str)
    def test_imaginary_axis_solutions(self, D: int, den: int):
        """Solutions with a == 0 or b == 0 are found too, which sympy's diop_DN missed before 1.14 when D < -1."""
        ring = QuadraticRing(D, den)
        for k in range(1, 8):
            assert {ring.from_obj(k), ring.from_obj(-k)} <= set(ring.elements_with_norm(k * k))
            assert {ring.from_ab(0, k), ring.from_ab(0, -k)} <= set(ring.elements_with_norm(-D * k * k))

    def test_gaussian_huge_norms(self):
        """Huge Gaussian norms (far past a search over b) give exactly the count the sum-of-two-squares formula does."""
        rng = random.Random(24)
        for _ in range(40):
            # n = 2**j * q**(2*m) * (primes 1 mod 4 to various powers), which has 4 * prod(k + 1) solutions
            n = 2 ** rng.randint(0, 3) * rng.choice([1, 3, 7, 11]) ** (2 * rng.randint(0, 2))
            count = 4
            for p in rng.sample([5, 13, 17, 29, 37, 41, 53, 61, 73, 89, 97, 10**12 + 61], rng.randint(1, 5)):
                k = rng.randint(1, 4)
                n *= p**k
                count *= k + 1

            values = list(ZI.elements_with_norm(n))

            assert len(values) == count
            assert len(set(values)) == count
            assert all(abs(z) == n for z in values)

    @pytest.mark.parametrize(
        ("D", "den"),
        [(8, 1), (12, 1), (18, 1), (20, 1), (27, 1), (45, 1), (45, 2), (50, 1), (125, 2)],
        ids=str,
    )
    @pytest.mark.filterwarnings("ignore:D is not squarefree")
    def test_real_non_squarefree_finds_every_solution(self, D: int, den: int):
        """Non-maximal real orders like Z[sqrt(8)] reach every solution, through their Pell seeds and unit orbits."""
        ring = QuadraticRing(D, den)
        for n in range(-40, 41):
            missing = brute_norm_solutions(ring, n, 400)
            seen: set[QuadInt] = set()
            for z in islice(ring.elements_with_norm(n), 2_000):
                assert abs(z) == n
                assert z not in seen
                seen.add(z)

                missing.discard(z)
                if not missing:
                    break

            assert not missing, f"never yielded {missing} for n={n}"

    @pytest.mark.parametrize(("D", "den"), [(0, 1), (1, 1), (1, 2), (4, 1), (9, 1), (9, 2), (16, 1)], ids=str)
    @pytest.mark.filterwarnings("ignore:D is not squarefree")
    def test_square_d_is_rejected(self, D: int, den: int):
        """A square D (like the dual D=0 and split-complex D=1 integers) factors the norm, which this doesn't handle."""
        with pytest.raises(NotImplementedError, match="nonsquare D"):
            list(QuadraticRing(D, den).elements_with_norm(1))


class TestHasElementWithNorm:
    """Tests for the terminating existence predicate used by irreducibility checks."""

    def test_has_element_with_norm_finds_existing_imaginary_solution(self):
        """The existence predicate detects a Gaussian element with norm 5."""
        assert ZI.has_element_with_norm(5)

    def test_has_element_with_norm_rejects_missing_imaginary_solution(self):
        """The existence predicate rejects a Gaussian norm equation with no solution."""
        assert not ZI.has_element_with_norm(3)

    def test_has_element_with_norm_finds_existing_real_solution(self):
        """The existence predicate terminates successfully when a real norm equation has seed solutions."""
        assert Z2.has_element_with_norm(-1)

    def test_has_element_with_norm_rejects_missing_real_solution(self):
        """The existence predicate terminates when a real norm equation has no seed solutions."""
        assert not Z2.has_element_with_norm(3)

    def test_has_element_with_norm_works_for_negative_imaginary_norm(self):
        """The existence predicate rejects negative norms in imaginary quadratic orders."""
        assert not ZN5.has_element_with_norm(-1)

    @pytest.mark.filterwarnings("ignore:D is not squarefree")
    def test_has_element_with_norm_in_non_squarefree_orders(self):
        """Non-maximal orders answer too, instead of raising NotImplementedError."""
        z2i = QuadraticRing(-4)
        assert z2i.has_element_with_norm(5)  # 1 + 2i
        assert not z2i.has_element_with_norm(2)  # 1 + i is not in Z[2i]

        z8 = QuadraticRing(8)
        assert z8.has_element_with_norm(1)  # 3 + sqrt(8)
        assert not z8.has_element_with_norm(-1)  # a**2 - 8*b**2 == -1 has no solution, not even mod 8


class TestClassNumber:
    """Tests for QuadraticRing.class_number."""

    @pytest.mark.parametrize(
        "ring",
        [
            ZI,
            ZE,
            ZN2,
            ZN7,
            ZN11,
            ZN19,
        ],
        ids=str,
    )
    def test_imaginary_class_number_one(self, ring: QuadraticRing):
        """The standard Heegner/PID examples should have class number one."""
        assert ring.class_number == 1
        assert len(ring.class_group) == 1

    def test_imaginary_class_number_two(self):
        """Z[sqrt(-5)] should have class number two."""
        assert ZN5.class_number == 2
        assert len(ZN5.class_group) == 2

    @pytest.mark.parametrize(
        ("D", "den"),
        HarperRing._HARDCODED,
        ids=str,
    )
    def test_harper_hardcoded_class_number_one(self, D: int, den: int):
        """Every hardcoded Harper ring should have class number one."""
        assert QuadraticRing(D, den).class_number == 1

    @pytest.mark.parametrize(
        "ring",
        [
            QuadraticRing(0),
            QuadraticRing(1),
            QuadraticRing(4),
        ],
        ids=str,
    )
    def test_non_field_rejected(self, ring: QuadraticRing):
        """Class numbers should not be defined for dual, split, or positive-square rings."""
        with pytest.raises(NotImplementedError, match="quadratic field"):
            _ = ring.class_number

    @pytest.mark.parametrize(
        ("D", "den", "expected"),
        [
            (14, 1, True),  # Q(sqrt(14)) maximal order
            (61, 2, True),  # Q(sqrt(61)) maximal order
            (69, 2, True),  # Q(sqrt(69)) maximal order
            (15, 1, False),  # Q(sqrt(15)) has class number > 1
        ],
        ids=str,
    )
    def test_class_number_is_one(self, D: int, den: int, expected: bool):  # ruff: ignore[boolean-annotated-positional-parameter]
        """Verify the class-number helper on a few known real quadratic discriminants."""
        assert (QuadraticRing(D, den).class_number == 1) is expected


class TestFundamentalUnit:
    """Tests QuadraticRing.fundamental_unit."""

    def test_den_one(self):
        """The fundamental unit in Z[sqrt(2)] is the smallest unit greater than 1."""
        ring = QuadraticRing(2)

        unit = ring.fundamental_unit()

        assert unit == ring(1, 1)
        assert abs(unit) == -1

    def test_den_two(self):
        """The fundamental unit respects the half-integral basis when den is 2."""
        ring = QuadraticRing(5)

        unit = ring.fundamental_unit()

        assert unit == ring(1, 1)
        assert abs(unit) == -1

    def test_can_have_norm_one(self):
        """Some real quadratic rings have fundamental unit of norm 1."""
        ring = QuadraticRing(3)

        unit = ring.fundamental_unit()

        assert unit == ring(2, 1)
        assert abs(unit) == 1

    def test_uses_order_not_just_field(self):
        """The non-maximal order Z[sqrt(5)] has a different fundamental unit than O_Q(sqrt(5))."""
        ring = QuadraticRing(5, den=1)

        unit = ring.fundamental_unit()

        assert unit == ring(2, 1)
        assert abs(unit) == -1

    def test_is_cached(self):
        """The cached method returns the same object on repeated access."""
        ring = QuadraticRing(69)

        assert ring.fundamental_unit() is ring.fundamental_unit()

    @pytest.mark.parametrize("D", [-1, -3, 0, 1], ids=str)
    def test_needs_a_real_quadratic_order(self, D: int):
        """Imaginary, dual and split rings have no fundamental unit, and all say so with this method's own error."""
        with pytest.raises(NotImplementedError, match="nonsquare real quadratic order"):
            QuadraticRing(D).fundamental_unit()


class TestHarperAcceptOverride(RingTests):
    """Tests for HarperRing selection logic and hardcoded coverage."""

    @pytest.mark.parametrize(
        ("D", "den"),
        HarperRing._HARDCODED,
        ids=str,
    )
    def test_hardcoded_cases_are_selected(self, D: int, den: int):
        """QuadraticRing should select HarperRing for every hardcoded Harper case."""
        Q = QuadraticRing(D, den)
        assert isinstance(Q, HarperRing)
        assert Q.supports_division() is True

    @pytest.mark.parametrize(
        ("D", "den"),
        # Z[sqrt(D)] in Harper fields with D % 4 == 1 (the only non-default den that is a ring, see _check_den)
        [(53, 1), (61, 1), (77, 1), (97, 1)],
        ids=str,
    )
    def test_nonmax_orders_not_selected(self, D: int, den: int):
        """HarperRing should only apply to the maximal order (default denominator)."""
        default_den = 2 if (D % 4) == 1 else 1
        assert den != default_den

        Q = QuadraticRing(D, den)
        assert not isinstance(Q, HarperRing)

    @pytest.mark.parametrize(
        ("D", "den", "default_den"),
        [
            (0, 1, 1),
            (1, 2, 2),  # the split ring (SplitRing's), which used to warn that 1 is not squarefree
            (-14, 1, 1),
            (-61, 2, 2),
            (14, 2, 1),  # wrong denominator for maximal order
        ],
        ids=str,
    )
    def test_accept_override_rejects_wrong_domain(self, D: int, den: int, default_den: int):
        """HarperRing.accept_override should reject non-field, non-real or non-maximal inputs, and quietly."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert HarperRing.accept_override(D, den, default_den) is False

    @pytest.mark.parametrize("D", [2, 7, 13], ids=str)
    def test_norm_euclidean_cases_use_direct_division(self, D: int):
        """Norm-Euclidean rings should not be captured by HarperRing's slower fallback."""
        Q = QuadraticRing(D)

        assert isinstance(Q, RealNormEuclidRing)
        assert not isinstance(Q, HarperRing)

    def test_hardcoded_subset_contains_expected_literature_values(self):
        """The hardcoded list should include the standard Harper/Conrad examples."""
        expected = {(14, 1), (22, 1), (23, 1), (61, 2)}
        assert expected.issubset(HarperRing._HARDCODED)


class TestHarperDiv:
    """Tests for HarperRing.divmod and Euclidean reduction on hardcoded Harper rings."""

    @staticmethod
    def _rand_elem(rng: random.Random, Q: QuadraticRing, bound: int) -> QuadInt:
        """Create a random ring element while respecting den=2 parity constraints."""
        a = rng.randint(-bound, bound)
        b = rng.randint(-bound, bound)

        if Q.den == 2 and ((a ^ b) & 1):
            b += 1

        return Q(a, b)

    @pytest.mark.parametrize(
        ("D", "den"),
        HarperRing._HARDCODED,
        ids=str,
    )
    def test_zero_divisor(self, D: int, den: int):
        """Division by zero should raise ZeroDivisionError."""
        Q = QuadraticRing(D, den)
        x = Q(7, 3)
        with pytest.raises(ZeroDivisionError):
            _ = divmod(x, Q.zero)

    @pytest.mark.parametrize(
        ("D", "den", "xa", "xb", "ya", "yb"),
        [
            (14, 1, 69, 420, 13, 37),
            (22, 1, 91, 315, 11, 17),
            (23, 1, 77, 221, 9, 10),
            (61, 2, 69, 421, 13, 37),  # odd/odd parity for den=2
        ],
        ids=str,
    )
    def test_example_division_identity_and_phi_reduction(
        self,
        D: int,
        den: int,
        xa: int,
        xb: int,
        ya: int,
        yb: int,
    ):
        """A few concrete examples should satisfy x=qy+r and reduce the Euclidean size."""
        Q = QuadraticRing(D, den)
        x = Q(xa, xb)
        y = Q(ya, yb)

        q, r = divmod(x, y)

        assert x == q * y + r
        assert Q.phi(r) < Q.phi(y), f"phi did not decrease for D={D}, x={x}, y={y}, r={r}"

    @pytest.mark.parametrize(
        ("D", "den", "xa", "xb", "ya", "yb"),
        [
            # Each of these small divisions fails the local search and is only solved by the hyperbola-branch fallback
            (23, 1, 848841, 904501, 846546, -252070),
            (71, 1, -356728, 704616, 704769, 131101),  # principal-generator phi
            (77, 2, 954535, 921267, -569561, -79451),  # den=2
            (94, 1, -600505, -12855, 88563, 24224),  # 3 is a witness prime here
        ],
        ids=str,
    )
    def test_fallback_handles_huge_inputs(self, D: int, den: int, xa: int, xb: int, ya: int, yb: int):
        """
        The hyperbola-branch fallback must stay in integer math, floats overflow past ~1e308.

        Scaling x and y by a huge k that is coprime to the ring's witness primes scales every score by the same factor,
            so divmod(k*x, k*y) walks the exact same search path as divmod(x, y), just with ~2000-bit numbers.
        """
        Q = QuadraticRing(D, den)
        x = Q(xa, xb)
        y = Q(ya, yb)
        q, r = divmod(x, y)

        k = 7**700 if D == 94 else 3**700
        q_big, r_big = divmod(k * x, k * y)

        assert q_big == q
        assert r_big == k * r
        assert Q.phi(r_big) < Q.phi(k * y)

    @pytest.mark.parametrize(
        ("D", "den"),
        HarperRing._HARDCODED,
        ids=str,
    )
    def test_exact_products_divide_with_zero_remainder(self, D: int, den: int):
        """If x = a*b exactly then divmod(x, a) should return (b, 0)."""
        Q = QuadraticRing(D, den)

        # Hand-picked exact factors with valid parity in den=2 case.
        examples = [
            (Q(5, 1), Q(3, 1)),
            (Q(7, -3), Q(9, 1)),
            (Q(11, 5), Q(-3, 7)),
        ]

        for a, b in examples:
            x = a * b
            q, r = divmod(x, a)

            assert r == Q.zero, f"expected exact division remainder 0 for D={D}, x={x}, a={a}"
            assert q == b, f"expected exact quotient b for D={D}, x={x}, a={a}, got q={q}"

            # Also verify __truediv__ integration on exact divisions.
            assert x / a == b

    @pytest.mark.parametrize(
        ("D", "den"),
        HarperRing._HARDCODED,
        ids=str,
    )
    def test_random_phi_reducing(self, D: int, den: int):
        """Randomized regression: Harper divmod should always preserve identity and reduce phi."""
        Q = QuadraticRing(D, den)
        rng = random.Random(70_000 + 100 * D + den)

        # Use both small and medium sizes to exercise quotient-neighborhood searches.
        for bound in (40, 300):
            for _ in range(50):
                x = self._rand_elem(rng, Q, bound)
                y = self._rand_elem(rng, Q, bound)

                while not y:
                    y = self._rand_elem(rng, Q, bound)

                q, r = divmod(x, y)

                assert x == q * y + r, f"division identity failed for D={D}, x={x}, y={y}, q={q}, r={r}"
                assert Q.phi(r) < Q.phi(y), f"non-reducing remainder for D={D}, x={x}, y={y}, r={r}"

    @pytest.mark.parametrize(
        ("D", "den"),
        # I have cached all values below 100.
        #   These are the first couple rings passed 100 that should also work (if cypari is installed).
        [(101, 2), (103, 1)],
        ids=str,
    )
    def test_random_phi_reducing_not_cached(self, D: int, den: int):
        """Randomized regression: Harper divmod should always preserve identity and reduce phi."""
        assert (D, den) not in HarperRing._HARDCODED

        Q = QuadraticRing(D, den)
        assert isinstance(Q, HarperRing)
        rng = random.Random(70_000 + 100 * D + den)

        # Use both small and medium sizes to exercise quotient-neighborhood searches.
        for bound in (40, 300):
            for _ in range(50):
                x = self._rand_elem(rng, Q, bound)
                y = self._rand_elem(rng, Q, bound)

                while not y:
                    y = self._rand_elem(rng, Q, bound)

                q, r = divmod(x, y)

                assert x == q * y + r, f"division identity failed for D={D}, x={x}, y={y}, q={q}, r={r}"
                assert Q.phi(r) < Q.phi(y), f"non-reducing remainder for D={D}, x={x}, y={y}, r={r}"

    def test_runtime_ring_finds_its_generators_once(self):
        """A ring found at runtime should build its generators once, so phi caches one entry however often it runs."""
        Q = QuadraticRing(103)
        assert isinstance(Q, HarperRing)
        assert (Q.D, Q.den) not in HarperRing._HARDCODED

        cache_info = HarperRing._principal_generators_from_witness.cache_info
        before = cache_info().currsize
        rng = random.Random(103)
        for _ in range(500):
            Q.phi(self._rand_elem(rng, Q, 10**6))

        witness = Q._find_admissible_witness_primes()
        assert witness is not None
        assert Q._principal_generators_from_witness(witness) is Q._principal_generators_from_witness(witness)
        assert cache_info().currsize - before <= 1  # 0 if an earlier test in this process already used D=103

    def test_valuation_at_generator_counts_exact_powers(self):
        """_valuation_at_generator should count repeated exact divisibility by a generator."""
        Q = QuadraticRing(14, 1)
        assert isinstance(Q, HarperRing)

        pi = Q(5, 1)
        x = pi * pi * pi

        assert Q._valuation_at_generator(x, pi) == 3
        assert Q._valuation_at_generator(Q.one, pi) == 0


class TestExactDivAndDivides(QuadIntTests):
    """Tests for QuadInt.exact_div and QuadInt.divides."""

    @pytest.mark.parametrize(
        ("Q", "y", "q"),
        [
            # Gaussian integers (den=1)
            (ZI, ZI(1, 1), ZI(5, 2)),  # (1+i) divides (5+2i)(1+i)
            (ZI, ZI(2, -1), ZI(-3, 4)),  # random-ish
            # Eisenstein integers (den=2) - good for parity/den regressions
            (ZE, ZE(3, 1), ZE(5, 1)),  # ramified-ish generator and a nontrivial quotient
            (ZE, ZE(2, 2), ZE(7, -1)),  # another den=2 case
            # Real quadratic den=2 with negative norm unit (exercises N<0 branch)
            (Z5, Z5(3, 7), Z5(9, 3)),
            # Non-division ring: exact_div should still work (divmod not implemented)
            (Z15, Z15(5, 1), Z15(7, 2)),
            (ZN17, ZN17(5, 2), ZN17(3, -1)),
        ],
        ids=str,
    )
    def test_exact_div_roundtrip_on_products(self, Q: QuadraticRing, y: QuadInt, q: QuadInt):
        """If we construct x=q*y, then x.exact_div(y) must return q and y.divides(x) must be True."""
        assert y.ring is Q
        assert q.ring is Q
        assert y  # nonzero

        x = q * y

        got = x.exact_div(y)
        assert got == q
        assert got is not None
        assert got.ring is Q
        assert x == got * y

        Ny = abs(y)  # signed norm
        assert abs(Ny) != 1  # avoid units in real quadratic rings

        assert y.divides(x) is True
        assert y.divides(x + Q.one) is False
        assert (x + Q.one).exact_div(y) is None

    def test_exact_div_unit_divides_everything(self):
        """Every torsion unit u should divide every x (exactly)."""
        for Q in (ZI, ZE, Z5, Z15, ZN17):
            x = Q(37, -11)
            for u in x.units:
                q = x.exact_div(u)
                assert q is not None
                assert x == q * u
                assert u.divides(x) is True

    def test_exact_div_works_even_if_divmod_not_supported(self):
        """
        exact_div is independent of Euclidean division support.
        QuadraticRing(15) has supports_division()==False but exact_div should still work.
        """
        assert Z15.supports_division() is False

        y = Z15(3, 0)  # the integer 3
        x = Z15(21, 0)  # the integer 21

        q = x.exact_div(y)
        assert q == Z15(7, 0)
        assert y.divides(x) is True

        assert (x + Z15.one).exact_div(y) is None
        assert y.divides(x + Z15.one) is False

    def test_divides_is_equivalent_to_exact_div_not_none(self):
        """Coherence: y.divides(x) <=> x.exact_div(y) is not None."""
        rng = random.Random(12345)
        for Q in (ZI, ZE, Z5, Z15, ZN17):
            for _ in range(200):
                x = _rand_elem(rng, Q, 200)
                y = _rand_elem(rng, Q, 200)
                if not y:
                    continue

                ok = y.divides(x)
                q = x.exact_div(y)

                assert ok == (q is not None)
                if q is not None:
                    assert x == q * y

    @pytest.mark.parametrize("Q", [ZI, ZE, ZN7, ZN2, Z2, Z5, Z15, ZN17], ids=str)
    def test_exact_div_matches_small_bruteforce(self, Q: QuadraticRing):
        """exact_div should agree with a direct small-lattice search for divisible and non-divisible pairs."""
        xs = _small_elements(Q, 3)
        ys = [y for y in xs if y and abs(y) != 0]
        quotients = _small_elements(Q, 24)

        for y in ys:
            products = {q * y: q for q in quotients}

            for x in xs:
                expected = products.get(x)
                got = x.exact_div(y)

                assert got == expected
                assert y.divides(x) is (expected is not None)

    def test_exact_div_rejects_mixed_rings(self):
        """exact_div/divides should still enforce the identity ring check."""
        x = ZI(5, 2)
        y_other = Z2(5, 2)

        with pytest.raises(TypeError):
            _ = x.exact_div(y_other)

        with pytest.raises(TypeError):
            _ = x.divides(y_other)

    def test_exact_div_accepts_int_and_float(self):
        """exact_div/divides should accept int/float inputs via embedding."""
        x = ZI(12, 6)
        assert x.exact_div(2) == ZI(6, 3)
        assert x.exact_div(2.0) == ZI(6, 3)
        assert (2).__class__ is int  # sanity: we're not relying on weird coercions

        y = ZI(3, 0)
        assert y.divides(x) is True
        assert ZI(5, 0).divides(x) is False

    def test_exact_div_den2_parity_rejection_finds_a_witness(self):
        """
        Find an example in a den=2 ring where the field quotient would have wrong parity,
        so exact_div must return None (it enforces the den=2 integrality constraint).
        """
        Q = ZE  # D=-3, den=2
        assert Q.den == 2

        # Search small values for a (x,y) where:
        #  - computed (qa,qb) are integers (pass divisibility-by-norm check)
        #  - but qa,qb have opposite parity (not in the order)
        for ya in range(-9, 10):
            for yb in range(-9, 10):
                if (ya ^ yb) & 1:
                    continue
                y = Q(ya, yb)
                if not y:
                    continue
                N = abs(y)
                if N == 0:
                    continue

                m = abs(N)

                for xa in range(-15, 16):
                    for xb in range(-15, 16):
                        if (xa ^ xb) & 1:
                            continue
                        x = Q(xa, xb)

                        num_a = x.a * y.a - x.b * y.b * Q.D
                        num_b = y.a * x.b - x.a * y.b

                        if (num_a % m) or (num_b % m):
                            continue

                        qa = num_a // m
                        qb = num_b // m
                        if N < 0:
                            qa = -qa
                            qb = -qb

                        # This is the specific failure mode we want to witness:
                        if (qa ^ qb) & 1:
                            assert x.exact_div(y) is None
                            assert y.divides(x) is False
                            return

        pytest.skip("No den=2 parity-mismatch witness found in the search window (unexpected).")

    @pytest.mark.filterwarnings("ignore:D is not squarefree")
    def test_exact_div_zero_norm_divisor_not_supported(self):
        """A square D > 1 still rejects nonzero divisors of norm 0 like 2 - sqrt(4) (the dual and split rings don't)."""
        Q4 = QuadraticRing(4)
        y = Q4(2, -1)
        assert y
        assert abs(y) == 0
        with pytest.raises(NotImplementedError):
            _ = Q4(5, 7).exact_div(y)

    @pytest.mark.parametrize("Q", [ZI, ZE, ZN5, Z2, QuadraticRing(0), Z1, QuadraticRing(1, 1)], ids=str)
    def test_division_by_zero(self, Q: QuadraticRing):
        """exact_div by 0 should raise ZeroDivisionError, and 0 should divide only 0 (while everything divides 0)."""
        x = Q.one + Q.one

        with pytest.raises(ZeroDivisionError):
            _ = x.exact_div(Q.zero)

        assert Q.zero.divides(x) is False
        assert Q.zero.divides(Q.zero) is True
        assert x.divides(Q.zero) is True


class TestGcdXgcd(QuadIntTests):
    """Tests for gcd/xgcd."""

    @staticmethod
    def _is_associate(x: QuadInt, y: QuadInt) -> bool:
        """Return True iff x and y differ by multiplication by a torsion unit."""
        return any(x == y * u for u in y.units)

    @staticmethod
    def _plain_euclid(Q: QuadraticRing, a: QuadInt, b: QuadInt) -> QuadInt:
        """Run Euclid with nothing but Q.divmod (so no fallbacks), and return the last nonzero remainder."""
        while b:
            a, b = b, Q.divmod(a, b)[1]

        return a

    @pytest.mark.parametrize(
        "Q",
        [ZI, ZE, ZN2, ZN7, ZN11, Z1, QuadraticRing(1, 1), Z2, Z5, QuadraticRing(14), Z69, QuadraticRing(83)],
        ids=str,
    )
    def test_gcd_of_integers_is_positive(self, Q: QuadraticRing):
        """Integers have the same gcd in every ring, and like math.gcd it comes out positive (coprime gives 1)."""
        assert Q.from_obj(6).gcd(Q.from_obj(4)) == 2
        assert Q.from_obj(-9).gcd(Q.from_obj(-6)) == 3
        assert Q.from_obj(3).gcd(Q.from_obj(-5)) == 1
        assert Q.from_obj(-7).gcd(Q.zero) == 7

    def test_gcd_gaussian_first_quadrant(self):
        """Gaussian gcds come out in the first quadrant, like 2+i for gcd(5, (2+i)**2)."""
        assert complexint(5).gcd(complexint(3, 4)) == complexint(2, 1)
        assert complexint(3, 4).gcd(complexint(1, 2)) == 1
        assert complexint(-2, 4).gcd(complexint(-10, 0)) == complexint(4, 2)  # -2+4i == 2i(2+i), -10 == -2(2+i)(2-i)

    def test_gcd_eisenstein_first_sextant(self):
        """Eisenstein gcds come out with 0 <= arg < 60 degrees, which is 0 <= y < x for x + y*w."""
        assert eisensteinint(7).gcd(eisensteinint(2, 3)) == eisensteinint(3, 1)
        assert eisensteinint(6).gcd(eisensteinint(9)) == 3

    def test_split_xgcd_with_zero_divisor_gcd(self):
        """A split-complex gcd can be a zero divisor, which exact_div cannot divide by, and xgcd used to raise on it."""
        a, b = Z1(2, -2), Z1(4, -4)  # u = (a + b)/2 == 0 for both, so their gcd has u == 0 too

        g, s, t = Z1.xgcd(a, b)
        assert s * a + t * b == g
        assert g == Z1(2, -2)

    @pytest.mark.parametrize(
        "Q",
        [
            Z15,  # class number 2
            ZN5,  # class number 2
            QuadraticRing(-3, 1),  # not maximal: its invertible ideals are principal, but (2, 1 + sqrt(-3)) is neither
        ],
        ids=str,
    )
    def test_xgcd_requires_a_pid(self, Q: QuadraticRing):
        """xgcd/gcd should raise in rings that are not PIDs, where some pairs have no gcd that combines them."""
        a = Q(5, 3)
        b = Q(3, -1)
        with pytest.raises(NotImplementedError, match="principal ideal domain"):
            _ = a.xgcd(b)
        with pytest.raises(NotImplementedError, match="principal ideal domain"):
            _ = a.gcd(b)

    @pytest.mark.parametrize("D", [-19, -43, -67, -163], ids=str)
    def test_xgcd_in_pids_without_division(self, D: int):
        """
        These rings are PIDs but not Euclidean, so they have no divmod, and xgcd takes their gcds from the ideal (a, b).

        The gcd has to generate that ideal, which here is (c) times the ideal of the cofactors.
        """
        Q = QuadraticRing(D)
        assert Q.supports_division() is False
        rng = random.Random(19_000 - D)

        for _ in range(30):
            c = _rand_elem(rng, Q, 12)
            a = c * _rand_elem(rng, Q, 2_000)
            b = c * _rand_elem(rng, Q, 2_000)
            if not (c and a and b):
                continue

            g, s, t = a.xgcd(b)

            assert s * a + t * b == g
            assert Q.ideal(g) == Q.ideal(a, b)
            assert c.divides(g)
            assert g == g._canonical_associate()
            assert a.gcd(b) == g
            assert b.gcd(a) == g

    @pytest.mark.parametrize("D", [-19, -43], ids=str)
    def test_pid_gcd_matches_brute_force(self, D: int):
        """Without using ideals: the gcd is the common divisor of the largest norm, and every other one divides it."""
        Q = QuadraticRing(D)
        rng = random.Random(43_000 - D)

        checked = 0
        while checked < 40:
            c = _rand_elem(rng, Q, 4)
            a = c * _rand_elem(rng, Q, 12)
            b = c * _rand_elem(rng, Q, 12)
            n = gcd(abs(a), abs(b))
            if not (a and b) or n > 500:
                continue

            # A common divisor's norm divides both norms
            common = [
                d
                for k in range(1, n + 1)
                if n % k == 0
                for d in Q.elements_with_norm(k)
                if d.divides(a) and d.divides(b)
            ]

            g = a.gcd(b)
            assert abs(g) == max(abs(d) for d in common)
            assert all(d.divides(g) for d in common)
            checked += 1

    @pytest.mark.parametrize(
        ("a", "other"),
        [
            (complexint(6, 0), 4),
            (complexint(6, 0), 4.0),
            (complexint(6, 0), complex(4, 0)),
            (Z2(6, 0), 4),
            (ZE(12, 0), 4),
        ],
        ids=repr,
    )
    def test_gcd_and_xgcd_accept_plain_numbers(self, a: QuadInt, other: complex | int | float):
        """Plain numbers should be coerced by gcd and xgcd, like inv_mod does (compiled builds used to reject them)."""
        b = a.ring.from_obj(other)
        expected = a.gcd(b)

        assert a.gcd(other) == expected

        g, s, t = a.xgcd(other)
        assert g == expected
        assert s * a + t * b == g

    def test_xgcd_rejects_zero_divisor_rings(self):
        """Verify xgcd is intentionally not implemented for D=0 (dual numbers)."""
        Q = QuadraticRing(0)
        a = Q(5, 9)
        b = Q(3, 1)
        with pytest.raises(NotImplementedError):
            _ = a.xgcd(b)
        with pytest.raises(NotImplementedError):
            _ = a.gcd(b)

    def test_xgcd_trivial_cases_obey_bezout(self):
        """Verify xgcd should satisfy Bézout identity even when one argument is 0."""
        Q = ZI  # Gaussian integers have nontrivial torsion units, good stress-test.
        a = Q(5, 2)
        z = Q.zero

        g1, s1, t1 = a.xgcd(z)
        assert s1 * a + t1 * z == g1
        assert g1 == a._canonical_associate()
        assert a.gcd(z) == g1

        g2, s2, t2 = z.xgcd(a)
        assert s2 * z + t2 * a == g2
        assert g2 == a._canonical_associate()
        assert z.gcd(a) == g2

    def test_xgcd_trivial_cases_use_the_most_compact_associate(self):
        """With a zero argument in a real ring, xgcd should still return the most compact associate, and keep Bezout."""
        a = Z2(7, 3) * Z2.fundamental_unit() ** 5
        compact = Z2.ideal(a).principal_generator()

        g1, s1, _ = a.xgcd(Z2.zero)
        assert g1 == compact
        assert s1 * a == g1

        g2, _, t2 = Z2.zero.xgcd(a)
        assert g2 == compact
        assert t2 * a == g2

    @pytest.mark.parametrize("D", [-11, -7, -3, -2, -1, 2, 5, 57, 73, 69, 14, 23, 83, 94], ids=str)
    def test_xgcd_bezout_and_divisibility_random(self, D: int):
        """
        Property test:
          - s*a + t*b == g
          - g divides a and b
          - gcd agrees with xgcd()[0]
          - gcd is symmetric (stable canonical associate)
        """
        Q = QuadraticRing(D)
        rng = random.Random(99_000 + D)

        for bound in (50, 5000):
            for _ in range(30):
                a = _rand_elem(rng, Q, bound)
                b = _rand_elem(rng, Q, bound)
                if not b:
                    continue

                g, s, t = a.xgcd(b)

                # Bézout identity
                assert s * a + t * b == g

                # Stable canonical representative (torsion-unit canonicalization)
                assert g == g._canonical_associate()

                # Divisibility
                assert g.divides(a) is True
                assert g.divides(b) is True

                # gcd wrappers agree
                assert a.gcd(b) == g
                assert Q.gcd(a, b) == g

                # symmetry; gcds should be associates: each divides the other
                g2 = b.gcd(a)
                assert g.divides(g2)
                assert g2.divides(g)

    @pytest.mark.parametrize("D", [2, 5, 13, 57, 73], ids=str)
    def test_real_gcd_is_the_most_compact_associate(self, D: int):
        """
        Real rings have infinitely many units, but gcd should still settle on one associate, the most compact one.

        So it should match the ideal's generator, and not depend on the order of its inputs.
        """
        Q = QuadraticRing(D)
        rng = random.Random(4_000 + D)

        for _ in range(25):
            c = _rand_elem(rng, Q, 60)
            a = c * _rand_elem(rng, Q, 5000)
            b = c * _rand_elem(rng, Q, 5000)
            if not (a and b):
                continue

            g = a.gcd(b)
            assert g == b.gcd(a)
            if Q.ideal(g).norm > 1:
                assert g == Q.ideal(a, b).principal_generator()

    @pytest.mark.parametrize(
        ("D", "xa", "xb", "ya", "yb"),
        [
            # Plain Euclid gives up on every one of these, because a quotient search finds nothing that reduces phi.
            #   (xgcd in Harper rings no longer runs Euclid at all, it goes straight to the ideal (a, b))
            (14, 55, 37, 36, -34),  # coprime
            (14, 6, -12, 33, 39),  # gcd has norm 45
            (14, -189, -243, 224, 9),  # gcd has norm 217
            (83, 30, 49, -16, 50),  # coprime
            (83, 63, 53, -42, -32),  # gcd has norm 2
        ],
        ids=str,
    )
    def test_xgcd_when_euclid_gives_up(self, D: int, xa: int, xb: int, ya: int, yb: int):
        """When plain Euclid gives up, xgcd should still succeed by finishing from a generator of the ideal (a, b)."""
        Q = QuadraticRing(D)
        a = Q(xa, xb)
        b = Q(ya, yb)

        with pytest.raises(NotImplementedError):
            self._plain_euclid(Q, a, b)

        g, s, t = a.xgcd(b)

        assert s * a + t * b == g
        assert Q.ideal(g) == Q.ideal(a, b)
        assert g == g._canonical_associate()
        assert a.gcd(b) == g

        # The lattice solves behind these paths leave huge Bezout coefficients unless they are shrunk afterwards
        input_bits = max(abs(c) for z in (a, b) for c in (z.a, z.b)).bit_length()
        coeff_bits = max(abs(c) for z in (s, t) for c in (z.a, z.b)).bit_length()
        assert coeff_bits <= 2 * input_bits + 8

    @pytest.mark.parametrize("D", [14, 62, 83], ids=str)
    def test_harper_xgcd_with_a_shared_factor(self, D: int):
        """
        Harper xgcd should handle inputs sharing a factor, which used to cost Euclid seconds per pair.

        The gcd has to generate the ideal (a, b), which here is (c) times the ideal of the cofactors.
        """
        Q = QuadraticRing(D)
        rng = random.Random(9_000 + D)

        for _ in range(10):
            c = _rand_elem(rng, Q, 1_000)
            a = c * _rand_elem(rng, Q, 2**64)
            b = c * _rand_elem(rng, Q, 2**64)
            if not (c and a and b):
                continue

            g, s, t = a.xgcd(b)

            assert s * a + t * b == g
            assert Q.ideal(g) == Q.ideal(a, b)
            assert c.divides(g)
            assert g == g._canonical_associate()

            input_bits = max(abs(v) for z in (a, b) for v in (z.a, z.b)).bit_length()
            coeff_bits = max(abs(v) for z in (s, t) for v in (z.a, z.b)).bit_length()
            assert coeff_bits <= 2 * input_bits + 8

    @pytest.mark.parametrize("Q", [ZI, ZE, Z5], ids=str)
    def test_gcd_contains_common_factor(self, Q: QuadraticRing):
        """If d divides both a and b, then d should divide gcd(a,b)."""
        rng = random.Random(12_345 + Q.D)

        # Pick a small non-unit d
        d = _rand_elem(rng, Q, 20)
        while not d or abs(abs(d)) == 1:
            d = _rand_elem(rng, Q, 20)

        u = _rand_elem(rng, Q, 200)
        v = _rand_elem(rng, Q, 200)
        a = d * u
        b = d * v

        g = a.gcd(b)
        assert d.divides(g) is True

    @pytest.mark.parametrize("D", [-163, -19, -11, -3, -1, 2, 5, 13, 14, 69, 83], ids=str)
    def test_gcd_matches_xgcd(self, D: int):
        """
        Without the Bezout coefficients, gcd takes xgcd's steps, so it should give the same g, zeros and units included.

        These rings take each way there: Euclid, imaginary and real (and Clark's D=69), the PIDs without division
            (-163 and -19), and the Harper rings, which go straight to the ideal (a, b) (14 and 83).
            test_xgcd_when_euclid_gives_up has pairs where plain Euclid gives up.
        """
        Q = QuadraticRing(D)
        rng = random.Random(31_000 + D)

        c = _rand_elem(rng, Q, 20)
        values = [Q.zero, Q.one, -Q.one, Q.from_obj(6)]
        values += [_rand_elem(rng, Q, 300) for _ in range(6)]
        values += [c * _rand_elem(rng, Q, 300) for _ in range(6)]  # with a common factor, so not every gcd is a unit

        for a in values:
            for b in values:
                g = Q.xgcd(a, b)[0]
                assert Q.gcd(a, b) == g
                assert type(Q.gcd(a, b)) is type(g)


class TestInvModAndNegativePow(QuadIntTests):
    """Tests for inv_mod and negative exponents in pow(x, e, mod)."""

    @staticmethod
    def _embed_int(Q: QuadraticRing, n: int) -> QuadInt:
        """Embed Python int n as an element of Q (works for den=1 and den=2)."""
        return Q(n * Q.den, 0)

    @staticmethod
    def _find_invertible(Q: QuadraticRing, mod: QuadInt) -> tuple[QuadInt, QuadInt]:
        """
        Find a small element a with inverse modulo mod.

        Returns:
            (a, inv): with a*inv ≡ 1 (mod mod).
        """
        for a0 in range(-6, 7):
            for b0 in range(-6, 7):
                if a0 == 0 and b0 == 0:
                    continue
                if Q.den == 2 and ((a0 ^ b0) & 1):
                    continue
                a = Q(a0, b0)
                try:
                    inv = a.inv_mod(mod)
                except ValueError:
                    continue
                return a, inv

        pytest.skip(f"Could not find invertible element modulo {mod} in {Q}")

    @pytest.mark.parametrize("Q", [ZI, ZE, Z2, Z5, Z69], ids=str)
    def test_inv_mod_matches_pow_negative_one(self, Q: QuadraticRing):
        """inv_mod agrees with pow(a, -1, m), and a*inv ≡ 1 (mod m)."""
        assert Q.supports_division() is True

        m = self._embed_int(Q, 29)  # integer modulus
        a, inv = self._find_invertible(Q, m)

        one_mod = a.one % m
        assert (a * inv) % m == one_mod
        assert (inv * a) % m == one_mod

        assert pow(a, -1, m) == inv
        assert pow(a, -1, m) * a % m == one_mod

    @pytest.mark.parametrize("Q", [ZI, ZE, Z2, Z5, Z69], ids=str)
    def test_pow_negative_exponents_use_inverse(self, Q: QuadraticRing):
        """pow(a, -e, m) equals pow(a.inv_mod(m), e, m) for e>0."""
        assert Q.supports_division() is True

        m = self._embed_int(Q, 31)
        a, inv = self._find_invertible(Q, m)

        for e in [1, 2, 5, 17]:
            left = pow(a, -e, m)
            right = pow(inv, e, m)
            assert left == right

    @pytest.mark.parametrize("Q", [ZI, ZE, ZN19, Z2, Z5, Z69, QuadraticRing(23), QuadraticRing(71)], ids=str)
    def test_inv_mod_is_reduced(self, Q: QuadraticRing):
        """
        inv_mod's result is reduced mod m already, and reducing it again changes nothing (see _round_div), which is
            why pow(a, -e, m) takes its powers without another reduction
        """
        rng = random.Random(1_234)
        for _ in range(60):
            a = _rand_elem(rng, Q, 12)
            m = _rand_elem(rng, Q, 6)
            if not a or abs(abs(m)) <= 1 or Q.ideal(a, m) != Q.unit_ideal():
                continue

            inv = a.inv_mod(m)
            assert pow(inv, 1, m) == inv, f"a={a}, m={m}"
            assert pow(a, -1, m) == inv, f"a={a}, m={m}"

    def test_pow_negative_without_mod_raises(self):
        """A negative exponent without a modulus is still rejected for a non-unit, whose inverse is a fraction."""
        a = ZI(3, 2)
        error_msg = r"Negative powers of a non-unit need a modulus"
        with pytest.raises(ValueError, match=error_msg):
            _ = a**-1
        with pytest.raises(ValueError, match=error_msg):
            _ = pow(a, -7)
        with pytest.raises(ValueError, match=error_msg):
            _ = ZI.zero**-1

    @pytest.mark.parametrize(
        "Q",
        [ZI, ZE, ZN19, Z2, Z5, Z15, Z69, QuadraticRing(0), Z1, QuadraticRing(1, 1)],
        ids=str,
    )
    def test_pow_negative_units(self, Q: QuadraticRing):
        """A unit's negative powers are the powers of its inverse ~u, which is in the ring (like quatint's units)."""
        units = list(Q.one.units)
        if Q.D > 1:
            units.append(Q.fundamental_unit())  # infinite order, and its norm is -1 in Z[sqrt(2)] and Z[(1+sqrt(5))/2]
        if Q.D == 0:
            units.append(Q(1, 3))  # 1 + 3ε, whose inverse is 1 - 3ε

        for u in units:
            assert u.is_unit
            for k in range(1, 9):
                assert u**-k == (~u) ** k
                assert u**-k * u**k == Q.one
                assert pow(u, -k) == u**-k

    @pytest.mark.parametrize("Q", [ZI, ZE, Z2, Z5, Z69], ids=str)
    def test_inv_mod_noninvertible_raises(self, Q: QuadraticRing):
        """If gcd(a,m) is not a unit, inv_mod / pow(-1, mod) must raise ValueError."""
        assert Q.supports_division() is True

        m = self._embed_int(Q, 6)
        a = self._embed_int(Q, 2)  # shares a non-unit gcd with 6
        error_msg = r".* is not invertible mod .* \(gcd\=.*\)"

        with pytest.raises(ValueError, match=error_msg):
            _ = a.inv_mod(m)
        with pytest.raises(ValueError, match=error_msg):
            _ = pow(a, -1, m)

    def test_coprime_xgcd_is_exactly_one(self):
        """Coprime inputs should give the gcd 1 itself (not another unit such as -1), with Bezout and inv_mod intact."""
        Q = QuadraticRing(2)
        a = Q(-5, -5)
        m = Q(7, 0)

        g, s, t = a.xgcd(m)
        assert g == Q.one
        assert s * a + t * m == Q.one

        inv = a.inv_mod(m)
        assert (a * inv) % m == Q.one % m

    def test_inv_mod_when_divmod_gives_up(self):
        """
        inv_mod should still work when reducing the inverse is a division that no quotient can do.

        In Z[sqrt(14)], every remainder of 1 + sqrt(14) mod 2 is s + t*sqrt(14) with s and t odd,
            so its norm is 3 mod 8, and 3 itself is impossible (it is not a square mod 7). So every remainder r has
            |N(r)| >= 5 > |N(2)|, and since 2 is not one of this ring's witness primes, phi(r) >= 5 > 4 == phi(2).
        """
        Q = QuadraticRing(14)
        a = Q(1, 1)
        m = Q(2, 0)

        with pytest.raises(NotImplementedError):
            divmod(a, m)

        inv = a.inv_mod(m)
        assert m.divides(a * inv - 1)
        assert pow(a, -1, m) == inv

    def test_pow_when_divmod_gives_up(self):
        """Modular pow should still work when reductions along the way are divisions that no quotient can do."""
        Q = QuadraticRing(14)
        a = Q(1, 1)  # every element of this class mod 2 is such a division, see test_inv_mod_when_divmod_gives_up
        m = Q(2, 0)

        assert m.divides(pow(a, 3, m) - a**3)

    def test_inv_mod_requires_a_pid(self):
        """Rings that are not PIDs (Z[sqrt(15)] has class number 2) should reject inv_mod and modular pow."""
        assert Z15.supports_division() is False

        a = Z15(5, 2)
        m = self._embed_int(Z15, 7)

        with pytest.raises(NotImplementedError):
            _ = a.inv_mod(m)
        with pytest.raises(NotImplementedError):
            _ = pow(a, -1, m)
        with pytest.raises(NotImplementedError):
            _ = pow(a, 3, m)

    @pytest.mark.parametrize("D", [-19, -43, -67, -163], ids=str)
    def test_inv_mod_and_pow_in_pids_without_division(self, D: int):
        """inv_mod and pow(x, e, m) work in the PIDs with no divmod too, which reduce by rounding x / m instead."""
        Q = QuadraticRing(D)
        rng = random.Random(21_000 - D)

        for _ in range(30):
            a = _rand_elem(rng, Q, 300)
            m = _rand_elem(rng, Q, 30)
            if not a or abs(abs(m)) <= 1:
                continue

            e = rng.randint(0, 40)
            assert m.divides(pow(a, e, m) - a**e)

            if Q.ideal(a, m) == Q.unit_ideal():
                inv = a.inv_mod(m)
                assert m.divides(a * inv - 1)
                assert pow(a, -1, m) == inv
                assert m.divides(pow(a, -e, m) * a**e - 1)
            else:
                with pytest.raises(ValueError, match="is not invertible"):
                    _ = a.inv_mod(m)

    @pytest.mark.parametrize("Q", [ZI, Z2, Z5], ids=str)
    def test_inv_mod_and_pow_reject_modulus_zero(self, Q: QuadraticRing):
        """Modulus == 0 should raise ZeroDivisionError (both inv_mod and pow)."""
        assert Q.supports_division() is True

        a = Q(3 * Q.den, Q.den)  # nonzero element
        z = Q.zero

        with pytest.raises(ZeroDivisionError):
            _ = a.inv_mod(z)
        with pytest.raises(ZeroDivisionError):
            _ = pow(a, -1, z)


# region Factoring tests
class TestFactorDetail(QuadIntTests):
    """Tests for the factor_detail method"""

    @pytest.mark.parametrize(
        "x",
        [
            ZN2(1, 0),
            ZN2(-1, 0),
            ZN2(0, 1),
            ZN2(5, 2),
            ZN2(4, 53),
            ZN2(6, 0),
            ZN7(2, 0),
            ZN7(-2, 0),
            ZN7(0, 2),
            ZN7(10, 2),
            ZN7(4, 56),
            ZN7(6, 0),
            ZN11(2, 0),
            ZN11(-2, 0),
            ZN11(0, 2),
            ZN11(10, 2),
            ZN11(4, 56),
            ZN11(6, 0),
            # Primes of norm 179, 317, 643, and 983, which decompose_prime used to miss (so these raised ValueError)
            ZN11(21, 5),
            ZN11(21, 5) * ZN11(27, -7),
            ZN11(41, 9) * ZN11(51, 11) ** 2,
        ],
        ids=str,
    )
    def test_examples(self, x: QuadInt):
        """Validate some given examples"""
        f = x.factor_detail()
        self.assert_factoring(x, f)

    def test_iter(self):
        """Factorization can be unpacked into unit and prime factors."""
        x = ZN2(4, 53)
        f = x.factor_detail()
        unit, primes = f

        assert unit == f.unit
        assert primes == f.primes

    @pytest.mark.parametrize(
        "x",
        [
            ZN2(0, 0),
            ZN7(0, 0),
            ZN11(0, 0),
        ],
        ids=str,
    )
    def test_zero_raises(self, x: QuadInt):
        """Validate zero cannot be factored"""
        with pytest.raises(ValueError, match="0 does not have a finite factorization"):
            _ = x.factor_detail()

    @pytest.mark.parametrize(
        "x",
        [
            # This test only works with D=-2 because the other two require same parity, and I can't
            #   create the same parity as 0 with 2 odd primes...
            ZN2(17 * 31, 0),
        ],
        ids=str,
    )
    def test_527_primitive_vs_full(self, x: QuadInt):
        """Test factoring with a composite wholly real number"""
        # 17 splits (norm 17 twice), 31 stays Gaussian prime (norm 31^2)
        f_full = x.factor_detail()
        self.assert_factoring(x, f_full)
        assert len(f_full.primes) == 3
        assert norm_multiset(f_full.primes) == [17, 17, 31 * 31]

    @pytest.mark.parametrize(
        ("z", "expected_prime_norm"),
        [
            (ZN2(1, 1), 3),
            (ZN7(-1, 1), 2),
            (ZN11(3, 1), 5),
        ],
        ids=str,
    )
    def test_square(self, z: QuadInt, expected_prime_norm: int):
        """This is designed to catch candidate pruning that accidentally drops a needed divisor."""
        x = z * z

        f = x.factor_detail()
        self.assert_factoring(x, f)

        norms = norm_multiset(f.primes)
        assert norms.count(expected_prime_norm) == 2, (
            f"expected two norm-{expected_prime_norm} primes, got norms={norms} primes={f.primes}"
        )

    @pytest.mark.parametrize("b", [-5, -3, -1, 1, 3, 4])
    @pytest.mark.parametrize("a", [-4, -2, -1, 1, 2, 5])
    @pytest.mark.parametrize("test_klass", [ZN2, ZN7, ZN11])
    def test_small_grid(self, a: int, b: int, test_klass: QuadraticRing):
        """Check factor_detail().prod() round-trips for a small Gaussian grid."""
        try:
            x = test_klass(a, b)
        except ValueError:
            return

        if not x:
            return

        f = x.factor_detail()
        self.assert_factoring(x, f)

    def test_notimplemented_for_real_non_pid(self):
        """Real rings only factor when they are PIDs, unlike Z[sqrt(10)], where 2*3 == (4 + sqrt(10))(4 - sqrt(10))."""
        Z10 = QuadraticRing(10)
        assert Z10(2) * Z10(3) == Z10(4, 1) * Z10(4, -1)

        with pytest.raises(NotImplementedError, match="principal ideal domain"):
            _ = Z10(5, 2).factor_detail()

    def test_notimplemented_for_non_norm_euclid_ring(self):
        """Non-UFD / non-supported imaginary rings should still reject factorization."""
        # D=-17 is proven to be not norm-Euclidean
        x = ZN17(5, 2)
        with pytest.raises(NotImplementedError):
            _ = x.factor_detail()

    def test_heegner_non_euclid_ramified_prime_factorization(self):
        """For D=-19, sqrt(D) should be a ramified prime element (norm 19)."""
        x = ZN19(0, 2)  # == sqrt(-19)
        f = x.factor_detail()
        self.assert_factoring(x, f)
        assert norm_multiset(f.primes) == [19]

    def test_heegner_non_euclid_inert_prime_factorization(self):
        """Inert rational primes should stay prime as elements (norm p^2)."""
        # For D=-19, p=3 is inert (since -19 is not a square mod 3).
        x = ZN19(6, 0)  # == 3
        f = x.factor_detail()
        self.assert_factoring(x, f)
        assert norm_multiset(f.primes) == [9]

    def test_heegner_non_euclid_69_1337(self):
        """Regression: ensure (69 + 1337*sqrt(-19))/2 factors and round-trips."""
        x = ZN19(69, 1337)
        f = x.factor_detail()
        self.assert_factoring(x, f)

        # From observed output: N(x)=11^2 * 70183, so expect norms [11, 11, 70183].
        assert norm_multiset(f.primes) == [11, 11, 70183]

    @pytest.mark.parametrize("test_klass", [ZN2, ZN7, ZN11])
    def test_associate_factorization_norm_invariant(self, test_klass: QuadraticRing):
        """Associates should keep the same factor-norm multiset."""
        x = test_klass(4, 56)
        fx = x.factor_detail()
        base_norms = norm_multiset(fx.primes)

        for u in x.units:
            y = x * u
            fy = y.factor_detail()
            assert fy.prod() == y
            assert norm_multiset(fy.primes) == base_norms


class TestRealFactorDetail(QuadIntTests):
    """Tests for factor_detail in the real PIDs, where every prime has infinitely many associates."""

    def test_examples(self):
        """In Z[sqrt(2)], 7 splits, 2 ramifies and 3 stays prime, and each prime is its most compact associate."""
        f = Z2(7).factor_detail()
        assert f.unit == -1
        assert f.primes == {Z2(1, -2): 1, Z2(1, 2): 1}

        f = Z2(6).factor_detail()
        assert f.unit == 1
        assert f.primes == {Z2(0, 1): 2, Z2(3): 1}

        # Multiplying by a unit only changes the unit
        u = Z2.fundamental_unit() ** 9
        f = (Z2(7) * u).factor_detail()
        assert f.unit == -u
        assert f.primes == {Z2(1, -2): 1, Z2(1, 2): 1}

    @pytest.mark.parametrize("D", [2, 3, 5, 13, 14, 23, 57, 69, 71, 73, 103], ids=str)
    def test_random_products(self, D: int):
        """Factorizations multiply back exactly, into canonical primes, with the prime ideals Ideal.factor finds."""
        Q = QuadraticRing(D)
        assert Q.supports_factorization() is True
        rng = random.Random(77_000 + D)
        unit = Q.fundamental_unit()

        for _ in range(15):
            # Powers of small elements, so primes repeat and are shared, times a power of the fundamental unit
            powers = [_rand_elem(rng, Q, 6) ** rng.randint(1, 3) for _ in range(rng.randint(1, 3))]
            x = prod(powers, start=unit ** rng.randint(0, 6))
            if not x:
                continue

            f = x.factor_detail()
            self.assert_factoring(x, f)
            self.assert_factoring(x, x.factor())
            assert f.unit.is_unit
            assert all(p == p._canonical_associate() for p in f.primes)

            ideals = [Q.ideal(p).hnf for p, k in f.primes.items() for _ in range(k)]
            assert sorted(ideals) == sorted(P.hnf for P in Q.ideal(x).factor())

            if not x.is_unit:
                assert x.is_irreducible == (sum(f.primes.values()) == 1)


class TestFactor(QuadIntTests):
    """Tests for factor"""

    @pytest.mark.parametrize(
        "x",
        [
            ZN2(4, 53),
            ZN2(6, 0),
            ZN2(17 * 31, 0),
            ZN2(5, 2),
            ZN7(4, 56),
            ZN7(6, 0),
            ZN7(17, 7),
            ZN11(4, 56),
            ZN11(6, 0),
            ZN11(17, 7),
        ],
        ids=str,
    )
    def test_examples(self, x: QuadInt):
        """Validate some given examples"""
        factors = x.factor()
        assert isinstance(factors, dict)
        self.assert_factoring(x, factors)


# endregion
