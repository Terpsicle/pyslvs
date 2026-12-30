# -*- coding: utf-8 -*-

"""Compare the results with exact geometry.

Every expected value here is worked out from a formula written in this file,
never from the engine itself.
"""

__author__ = "Pyslvs contributors"
__license__ = "AGPL"

from math import (
    radians, degrees, cos, sin, sqrt, hypot, atan2, acos, pi, isnan, nan,
    remainder,
)
from random import Random
from numpy import array, arange, hypot as np_hypot, cos as np_cos, sin as np_sin
from pyslvs import (
    Coord, VPoint, VJoint, SolverSystem, pllp, plpp, palp, parse_vpoints,
    t_config, expr_solving, example_list, all_examples, vpoint_dof,
)
from pyslvs.optimization import derivative, curvature
from . import TestBase

CRANK, COUPLER, ROCKER, GROUND = 35., 70., 70., 90.


def four_bar(theta: float, scale: float = 1.):
    """Exact position: two circles meet at the coupler and rocker joint."""
    a, b, c, d = (n * scale for n in (CRANK, COUPLER, ROCKER, GROUND))
    ax, ay = a * cos(theta), a * sin(theta)
    dx, dy = d - ax, -ay
    length = hypot(dx, dy)
    x = (b * b - c * c + length * length) / (2 * length)
    h = sqrt(b * b - x * x)
    return (ax, ay), (ax + (x * dx - h * dy) / length,
                      ay + (x * dy + h * dx) / length)


def four_bar_vpoints(theta: float = 1., scale: float = 1.):
    p2, p3 = four_bar(theta, scale)
    return [
        VPoint.r_joint(['ground', 'L1'], 0, 0),
        VPoint.r_joint(['ground', 'L3'], GROUND * scale, 0),
        VPoint.r_joint(['L1', 'L2'], *p2),
        VPoint.r_joint(['L2', 'L3'], *p3),
    ]


SLIDER = ("M[J[R, P[0, 0], L[ground, L1]], J[R, P[30, 0], L[L1, L2]], "
          "J[RP, A[0], P[110, 0], L[ground, L2]]]")


def crank_slider(theta: float) -> float:
    """Exact slider position for crank 30 and rod 80."""
    return 30 * cos(theta) + sqrt(80 ** 2 - (30 * sin(theta)) ** 2)


def move(vpoints, result):
    """Continue from the result, as the program does when it plays."""
    for p, c in zip(vpoints, result):
        if isinstance(c[0], tuple):
            p.move(*c)
        else:
            p.move(c)


def distance(p, q) -> float:
    return hypot(p[0] - q[0], p[1] - q[1])


def angle_error(p, q, angle: float) -> float:
    """Error of the direction from p to q in degrees."""
    return abs(remainder(degrees(atan2(q[1] - p[1], q[0] - p[0])) - angle, 360))


class PositionTest(TestBase):
    """Position of the joints."""

    def test_four_bar_direct(self):
        """The error is only rounding, for every size of the mechanism."""
        for scale in (1e-3, 1., 1e3, 1e6):
            vpoints = four_bar_vpoints(1., scale)
            exprs = t_config(vpoints, ((0, 2),))
            for i in range(0, 360):
                r = expr_solving(exprs, vpoints, {(0, 2): i})
                error = distance(r[3], four_bar(radians(i), scale)[1])
                self.assertLess(error / scale, 1e-12)

    def test_crank_slider_direct(self):
        vpoints = parse_vpoints(SLIDER)
        exprs = t_config(vpoints, ((0, 1),))
        for i in range(0, 360):
            _, pin = expr_solving(exprs, vpoints, {(0, 1): i})[2]
            self.assertLess(distance(pin, (crank_slider(radians(i)), 0)), 1e-11)

    def test_four_bar_iterative(self):
        """Every crank angle is reachable directly from the design position."""
        for i in range(0, 360, 3):
            with self.subTest(angle=i):
                r = SolverSystem(four_bar_vpoints(), {(0, 2): i}).solve()
                self.assertLess(angle_error(r[0], r[2], i), 1e-7)
                self.assertLess(distance(r[3], four_bar(radians(i))[1]), 1e-7)

    def test_crank_slider_iterative(self):
        """The pin must stay on its slot."""
        for i in range(0, 360, 3):
            with self.subTest(angle=i):
                r = SolverSystem(parse_vpoints(SLIDER), {(0, 1): i}).solve()
                self.assertLess(
                    distance(r[2][1], (crank_slider(radians(i)), 0)), 1e-7)

    def test_inverted_slider(self):
        """A crank pin moves in a slot which turns about the origin.

        The slot must always point from its pivot to the crank pin.
        """
        vpoints = parse_vpoints(
            "M[J[R, P[0, 0], L[ground, L1]], J[R, P[50, 0], L[ground, L2]], "
            "J[RP, A[0], P[80, 0], L[L1, L2]]]")
        for i in range(0, 361, 2):
            r = SolverSystem(vpoints, {(1, 2): i}).solve()
            move(vpoints, r)
            x, y = 50 + 30 * cos(radians(i)), 30 * sin(radians(i))
            with self.subTest(angle=i):
                slot, pin = r[2]
                self.assertLess(distance(pin, (x, y)), 1e-7)
                # Slot base, pin and pivot are on one line; the base is rigid
                self.assertLess(abs(hypot(*slot) - 80), 1e-7)
                self.assertLess(
                    abs(slot[0] * pin[1] - slot[1] * pin[0]) / 80, 1e-6)

    def test_inverted_slider_steps(self):
        """The slot turns up to 1.5 times faster than the crank, so a step
        which is fine for the crank can be too far for the slot."""
        for step in (1, 3, 5, 10, 45):
            vpoints = parse_vpoints(
                "M[J[R, P[0, 0], L[ground, L1]], J[R, P[50, 0], L[ground, L2]], "
                "J[RP, A[0], P[80, 0], L[L1, L2]]]")
            for i in range(0, 361, step):
                r = SolverSystem(vpoints, {(1, 2): i}).solve()
                move(vpoints, r)
                x, y = 50 + 30 * cos(radians(i)), 30 * sin(radians(i))
                slot, pin = r[2]
                self.assertLess(distance(pin, (x, y)), 1e-7, (step, i))
                k = 80 / hypot(x, y)
                self.assertLess(distance(slot, (x * k, y * k)), 1e-6, (step, i))

    def test_example_inverted_slider(self):
        """The slot pin used to leave its slot by 0.22 at one position."""
        expr, inputs = example_list("Inverted slider")
        design = parse_vpoints(expr)
        vpoints = [p.copy() for p in design]
        start = design[0].slope_angle(design[2])
        for i in range(0, 361):
            r = expr_solving(t_config(vpoints, inputs), vpoints,
                             {(0, 2): (start + i) % 360})
            move(vpoints, r)
            for n, p in enumerate(design):
                if p.type == VJoint.R:
                    continue
                # The slot turns with the first link of the joint
                m = next(k for k, q in enumerate(design)
                         if k != n and p.links[0] in q.links)
                (sx, sy), (px, py) = r[n]
                mx, my = r[m]
                a = (radians(p.angle) + atan2(my - sy, mx - sx)
                     - atan2(design[m].y - p.y, design[m].x - p.x))
                off = abs((py - sy) * cos(a) - (px - sx) * sin(a))
                with self.subTest(step=i):
                    self.assertLess(off, 1e-6)

    def test_travel_limit(self):
        """Both solvers must stop where the links can not reach."""
        a, b, c, d = 60., 40., 40., 90.
        limit = acos((a * a + d * d - (b + c) ** 2) / (2 * a * d))
        th = limit - radians(3)
        x, y = a * cos(th), a * sin(th)
        length = hypot(d - x, y)
        h = sqrt(b * b - length * length / 4)
        design = [
            VPoint.r_joint(['ground', 'L1'], 0, 0),
            VPoint.r_joint(['ground', 'L3'], d, 0),
            VPoint.r_joint(['L1', 'L2'], x, y),
            VPoint.r_joint(['L2', 'L3'], (x + d) / 2 + h * y / length,
                           y / 2 + h * (d - x) / length),
        ]
        limit = degrees(limit)
        vpoints = [p.copy() for p in design]
        for n in range(291):
            move(vpoints, SolverSystem(vpoints, {(0, 2): limit - 3 + n * .01}).solve())
        for past in (.01, .1, .5):
            with self.subTest(past=past), self.assertRaises(ValueError):
                SolverSystem(vpoints, {(0, 2): limit + past}).solve()
            with self.assertRaises(ValueError):
                expr_solving(t_config(design, ((0, 2),)), design,
                             {(0, 2): limit + past})

    def test_parallelogram(self):
        """It passes its two dead centers without changing the assembly."""
        vpoints = parse_vpoints(example_list("Parallel Linkage")[0])
        for i in range(0, 361):
            r = expr_solving(t_config(vpoints, ((0, 2),)), vpoints,
                             {(0, 2): (90. + i) % 360})
            move(vpoints, r)
            self.assertLess(distance(r[3], (r[2][0] + 100, r[2][1])), 1e-9)

    def test_links_are_not_mirrored(self):
        """A link must not flip over, even if its joints are almost in line.

        The lengths are the same after a flip, so compare the turning
        direction (twice the signed area) of every three joints.
        """
        def area(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        for name in ("Ball lifter (Double)", "Ball lifter (Triple)",
                     "Crank slider (RP joint)", "Jansen's linkage (Single)"):
            expr, inputs = example_list(name)
            design = parse_vpoints(expr)
            vpoints = [p.copy() for p in design]
            links = {}
            for n, p in enumerate(design):
                for link in p.links:
                    links.setdefault(link, []).append(n)
            links.pop('ground')
            start = design[0].slope_angle(design[1])
            for i in range(0, 361):
                r = SolverSystem(vpoints, {(0, 1): (start + i) % 360}).solve()
                move(vpoints, r)
                pin = [c[1] if isinstance(c[0], tuple) else c for c in r]
                for joints in links.values():
                    for n in joints[2:]:
                        ids = (joints[0], joints[1], n)
                        with self.subTest(name=name, step=i, joints=ids):
                            self.assertAlmostEqual(
                                area(*[(design[m].x, design[m].y) for m in ids]),
                                area(*[pin[m] for m in ids]), 6)

    def test_solvers_agree(self):
        """Two independent methods give the same position.

        The parallelogram is left out. It has two assemblies after its dead
        center, and both of them are correct.
        """
        for name in all_examples():
            expr, inputs = example_list(name)
            if name == "Parallel Linkage" or inputs[0][0] == inputs[0][1]:
                continue
            design = parse_vpoints(expr)
            vpoints = [p.copy() for p in design]
            angles = {(b, d): design[b].slope_angle(design[d])
                      for b, d in inputs}
            for i in range(0, 361):
                try:
                    r = expr_solving(t_config(vpoints, inputs), vpoints, angles)
                except ValueError:
                    with self.assertRaises(ValueError, msg=(name, i)):
                        SolverSystem(vpoints, angles).solve()
                    break
                for p, q in zip(r, SolverSystem(vpoints, angles).solve()):
                    if isinstance(p[0], tuple):
                        self.assertLess(distance(p[0], q[0]), 1e-7, (name, i))
                        p, q = p[1], q[1]
                    self.assertLess(distance(p, q), 1e-7, (name, i))
                move(vpoints, r)
                angles[inputs[0]] = (angles[inputs[0]] + 1) % 360

    def test_reused_solver(self):
        """A solver which is kept and turned finds the same positions."""
        for name in all_examples():
            expr, inputs = example_list(name)
            if name == "Parallel Linkage" or inputs[0][0] == inputs[0][1]:
                continue
            vpoints = parse_vpoints(expr)
            design = [p.copy() for p in vpoints]
            angles = {(b, d): design[b].slope_angle(design[d])
                      for b, d in inputs}
            for step in (5, 12):
                system = SolverSystem(design, dict(angles))
                vpoints = [p.copy() for p in design]
                for i in range(0, 361):
                    now = dict(angles)
                    now[inputs[0]] = (now[inputs[0]] + i) % 360
                    try:
                        r = expr_solving(t_config(vpoints, inputs), vpoints, now)
                    except ValueError:
                        # The end of the travel
                        break
                    move(vpoints, r)
                    if i % step:
                        continue
                    system.set_inputs(now)
                    for p, q in zip(r, system.solve()):
                        if isinstance(p[0], tuple):
                            self.assertLess(distance(p[0], q[0]), 1e-6, (name, i))
                            p, q = p[1], q[1]
                        self.assertLess(distance(p, q), 1e-6, (name, i))

    def test_far_position_direct(self):
        """A far angle gives the same assembly as playing up to it."""
        for name in ("Stephenson II", "Stephenson III", "Inverted slider"):
            expr, inputs = example_list(name)
            design = parse_vpoints(expr)
            exprs = t_config(design, inputs)
            vpoints = [p.copy() for p in design]
            start = design[inputs[0][0]].slope_angle(design[inputs[0][1]])
            for i in range(0, 181):
                angles = {inputs[0]: (start + i) % 360}
                r = expr_solving(t_config(vpoints, inputs), vpoints, angles)
                move(vpoints, r)
                if i % 20:
                    continue
                for p, q in zip(r, expr_solving(exprs, design, angles)):
                    if isinstance(p[0], tuple):
                        p, q = p[1], q[1]
                    self.assertLess(distance(p, q), 1e-6, (name, i))

    def test_moving_slot_position(self):
        """A slot on a turning link moves with the link."""
        vpoints = parse_vpoints(
            "M[J[R, P[0, 0], L[ground, L1]], J[R, P[50, 0], L[ground, L2]], "
            "J[R, P[80, 10], L[L1]], J[RP, A[0], P[80, 0], L[L1, L2]]]")
        for i in range(0, 361, 2):
            r = expr_solving(t_config(vpoints, ((1, 3),)), vpoints, {(1, 3): i})
            move(vpoints, r)
            slot, pin = r[3]
            x, y = 50 + 30 * cos(radians(i)), 30 * sin(radians(i))
            self.assertLess(distance(pin, (x, y)), 1e-7)
            s = 80 / hypot(x, y)
            self.assertLess(distance(slot, (x * s, y * s)), 1e-6)

    def test_slot_position(self):
        """A slot on the ground does not move with its pin."""
        expr, inputs = example_list("Crank lifter")
        design = parse_vpoints(expr)
        vpoints = [p.copy() for p in design]
        start = design[0].slope_angle(design[1])
        slots = [n for n, p in enumerate(design)
                 if p.type != VJoint.R and p.grounded()]
        self.assertTrue(slots)
        for i in range(0, 361, 5):
            r = expr_solving(t_config(vpoints, inputs), vpoints,
                             {(0, 1): (start + i) % 360})
            move(vpoints, r)
            for n in slots:
                self.assertLess(
                    distance(r[n][0], (design[n].x, design[n].y)), 1e-9)


class DeadCenterTest(TestBase):
    """Positions where the links are exactly in line."""

    def test_two_links_in_line(self):
        rng = Random(1)
        for _ in range(5000):
            a, b = rng.uniform(1, 100), rng.uniform(1, 100)
            th = rng.uniform(0, 2 * pi)
            for reach, along in ((a + b, a), (abs(a - b), a if a > b else -a)):
                c = pllp(Coord(0, 0), a, b, Coord(reach * cos(th), reach * sin(th)))
                self.assertFalse(isnan(c.x), (a, b, th))
                # The result has the right distance to both ends
                self.assertAlmostEqual(hypot(c.x, c.y), a, 9)

    def test_link_square_to_slot(self):
        rng = Random(2)
        for _ in range(5000):
            d, th = rng.uniform(1, 100), rng.uniform(0, pi)
            x, y = d * -sin(th), d * cos(th)
            c = plpp(Coord(x, y), d, Coord(0, 0), Coord(cos(th), sin(th)))
            self.assertFalse(isnan(c.x), (d, th))
            self.assertAlmostEqual(distance((c.x, c.y), (x, y)), d, 9)

    def test_real_gap_is_refused(self):
        """Only rounding is forgiven, never a real gap."""
        for gap in (1e-6, 1e-3, 1.):
            self.assertTrue(isnan(pllp(Coord(0, 0), 30, 40, Coord(70 + gap, 0)).x))
            self.assertTrue(isnan(pllp(Coord(0, 0), 30, 40, Coord(10 - gap, 0)).x))
            self.assertTrue(isnan(
                plpp(Coord(0, 30 + gap), 30, Coord(0, 0), Coord(1, 0)).x))


class SmallFaultTest(TestBase):

    def test_palp_every_direction(self):
        """The line may also be horizontal or vertical."""
        for deg in range(0, 360, 5):
            a = radians(deg)
            x, y = 3 + 50 * cos(a), 4 + 50 * sin(a)
            d = distance((x, y), (23, 4))
            error = min(
                distance((c.x, c.y), (x, y)) if not isnan(c.x) else 1e9
                for c in (palp(Coord(3, 4), a, d, Coord(23, 4), inverse)
                          for inverse in (False, True)))
            with self.subTest(angle=deg):
                self.assertLess(error, 1e-6)

    def test_set_same_data(self):
        """Setting the values which are already set changes nothing."""
        data = {0: Coord(0, 0), 1: Coord(GROUND, 0)}
        system = SolverSystem(four_bar_vpoints(), {(0, 2): 60}, dict(data))
        before = system.solve()
        system.set_data(dict(data))
        for p, q in zip(before, system.solve()):
            self.assertLess(distance(p, q), 1e-7)

    def test_mobility_of_parallel_cranks(self):
        """The third crank is redundant, so the linkage still moves."""
        expr = ("M[J[R, P[0, 0], L[ground, A]], J[R, P[50, 0], L[ground, B]], "
                "J[R, P[{}, 0], L[ground, C]], J[R, P[0, 30], L[A, D]], "
                "J[R, P[50, 30], L[B, D]], J[R, P[100, 30], L[C, D]]]")
        self.assertEqual(1, vpoint_dof(parse_vpoints(expr.format(100))))
        # Move one pivot and it is a rigid structure
        self.assertEqual(0, vpoint_dof(parse_vpoints(expr.format(90))))


class DerivativeTest(TestBase):
    """Change of a path from one sample to the next."""

    @staticmethod
    def circle(start: int, stop: int):
        t = arange(start, stop) * pi / 180
        return array([50 * np_cos(t), 50 * np_sin(t)]).T

    def check(self, path, start: int):
        """The exact change per sample of the circle, without any delay."""
        v = derivative(path)
        h = radians(1)
        for n, (vx, vy) in enumerate(v):
            t = radians(start + n)
            error = hypot(vx / h + 50 * sin(t), vy / h - 50 * cos(t))
            self.assertLess(error, 50 * 2e-4, n)
        return v

    def test_full_turn(self):
        self.assertEqual(360, len(self.check(self.circle(0, 360), 0)))

    def test_repeated_end_point(self):
        self.assertEqual(360, len(self.check(self.circle(0, 361), 0)))

    def test_unfinished_turn(self):
        """The end is not joined to the start."""
        for start, stop in ((270, 361), (0, 120), (90, 271)):
            v = self.check(self.circle(start, stop), start)
            self.assertEqual(stop - start, len(v))

    def test_curvature(self):
        for k in curvature(self.circle(0, 360)):
            self.assertAlmostEqual(1 / 50, k, 5)
        # Only one side is known at the ends of an unfinished path. The limit
        # there is 0.1 percent, for samples of one degree
        k = curvature(self.circle(270, 361))
        for n in range(len(k)):
            self.assertLess(abs(k[n] * 50 - 1), 1e-3, n)
