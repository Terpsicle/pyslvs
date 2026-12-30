# -*- coding: utf-8 -*-

"""Compare velocity and acceleration with exact formulas."""

__author__ = "Pyslvs contributors"
__license__ = "AGPL"

from math import radians, degrees, cos, sin, sqrt, hypot, acos, atan2, isnan
from numpy import array, isnan as np_isnan, nanmax, abs as np_abs
from pyslvs import (
    VJoint, VPoint, SolverSystem, Kinematics, all_examples, example_list,
    expr_solving, parse_vpoints, path_motion, t_config, transmission_angle,
)
from . import TestBase
from .test_accuracy import (
    CRANK, COUPLER, ROCKER, GROUND, SLIDER, four_bar, four_bar_vpoints, move,
)


def sweep(vpoints, inputs, angles):
    """Record the path of all joints like the program does."""
    path = [[] for _ in vpoints]
    slider_path = {i: [] for i, p in enumerate(vpoints) if p.is_slider()}
    moved = [p.copy() for p in vpoints]
    for a in angles:
        r = SolverSystem(moved, {**{p: vpoints[p[0]].slope_angle(vpoints[p[1]])
                                    for p in inputs}, inputs[0]: a % 360}).solve()
        move(moved, r)
        for i, c in enumerate(r):
            if i in slider_path:
                slider_path[i].append(c[0])
                c = c[1]
            path[i].append(c)
    return path, slider_path


class KinematicsTest(TestBase):

    def assertVector(self, expected, actual, limit, msg=None):
        self.assertLess(hypot(expected[0] - actual[0], expected[1] - actual[1]),
                        limit, msg)

    def test_four_bar(self):
        """Freudenstein's method: differentiate the loop equation.

        a e^(it) + b e^(iu) = d + c e^(iv), at a constant crank speed w.
        """
        w = 7.
        angles = range(0, 360, 5)
        path = sweep(four_bar_vpoints(), ((0, 2),), angles)
        _, vel, acc = path_motion(four_bar_vpoints(), ((0, 2),), *path, degrees(w))
        a, b, c = CRANK, COUPLER, ROCKER
        for n, angle in enumerate(angles):
            t = radians(angle)
            p, q = four_bar(t)
            u = atan2(q[1] - p[1], q[0] - p[0])
            v = atan2(q[1], q[0] - GROUND)
            wu = a * w * sin(v - t) / (b * sin(u - v))
            wv = a * w * sin(t - u) / (c * sin(v - u))
            # The part of the rocker acceleration from its own angular speed
            av = (a * w ** 2 * cos(t - u) + b * wu ** 2
                  - c * wv ** 2 * cos(v - u)) / (c * sin(v - u))
            self.assertVector((-c * wv * sin(v), c * wv * cos(v)),
                              vel[n, 3, 1], 1e-8, n)
            self.assertVector((-c * av * sin(v) - c * wv ** 2 * cos(v),
                               c * av * cos(v) - c * wv ** 2 * sin(v)),
                              acc[n, 3, 1], 1e-7, n)
            self.assertVector((-a * w * sin(t), a * w * cos(t)), vel[n, 2, 0], 1e-9)
            self.assertVector((-a * w * w * cos(t), -a * w * w * sin(t)),
                              acc[n, 2, 0], 1e-8)

    def test_crank_slider(self):
        """x = r cos t + sqrt(l^2 - r^2 sin^2 t)"""
        r, k, w = 30., 80., 2 * 3.141592653589793
        angles = range(0, 360, 5)
        path = sweep(parse_vpoints(SLIDER), ((0, 1),), angles)
        time, vel, acc = path_motion(parse_vpoints(SLIDER), ((0, 1),), *path, 360)
        for n, angle in enumerate(angles):
            s, c = sin(radians(angle)), cos(radians(angle))
            root = sqrt(k * k - r * r * s * s)
            v = -r * s - r * r * s * c / root
            a = -r * c - r * r * (c * c - s * s) / root - r ** 4 * (s * c) ** 2 / root ** 3
            self.assertVector((v * w, 0), vel[n, 2, 1], 1e-8)
            self.assertVector((a * w * w, 0), acc[n, 2, 1], 1e-6)
            # The slot is on the ground
            self.assertVector((0, 0), vel[n, 2, 0], 1e-12)
            # 60 rpm is a turn in a second
            self.assertAlmostEqual(angle / 360, time[n], 9)

    def test_turning_slot(self):
        """The slot turns about the origin to follow a crank pin."""
        vpoints = parse_vpoints(
            "M[J[R, P[0, 0], L[ground, L1]], J[R, P[50, 0], L[ground, L2]], "
            "J[RP, A[0], P[80, 0], L[L1, L2]]]")
        angles = range(0, 360, 5)
        path = sweep(vpoints, ((1, 2),), angles)
        _, vel, acc = path_motion(vpoints, ((1, 2),), *path, degrees(1))
        for n, angle in enumerate(angles):
            s, c = sin(radians(angle)), cos(radians(angle))
            x, y, vx, vy, ax, ay = 50 + 30 * c, 30 * s, -30 * s, 30 * c, -30 * c, -30 * s
            r2 = x * x + y * y
            w = (x * vy - y * vx) / r2
            e = ((x * ay - y * ax) * r2
                 - (x * vy - y * vx) * 2 * (x * vx + y * vy)) / r2 ** 2
            u, v = x / sqrt(r2), y / sqrt(r2)
            self.assertVector((-80 * w * v, 80 * w * u), vel[n, 2, 0], 1e-8)
            self.assertVector((-80 * e * v - 80 * w * w * u,
                               80 * e * u - 80 * w * w * v), acc[n, 2, 0], 1e-7)

    def test_direction(self):
        """A path which goes backwards has the opposite velocity and the same
        acceleration, also after a gap."""
        angles = list(range(40, 60)) + [None] + list(range(59, 39, -1))
        path = sweep(four_bar_vpoints(), ((0, 2),), [a or 0 for a in angles])
        for p in path[0]:
            p[20] = (float('nan'), float('nan'))
        _, vel, acc = path_motion(four_bar_vpoints(), ((0, 2),), *path, 360)
        self.assertTrue(np_isnan(vel[20]).all())
        for n in range(20):
            self.assertVector(-vel[n, 3, 1], vel[40 - n, 3, 1], 1e-7)
            self.assertVector(acc[n, 3, 1], acc[40 - n, 3, 1], 1e-6)

    def test_examples(self):
        """Compare all examples with very small steps of the exact solver.

        Fourth order differences of 0.05 degrees have an error of about 1e-6
        of the peak or less, far below the error of the recorded samples.
        """
        h = .05
        for name in all_examples():
            expr, inputs = example_list(name)
            if inputs[0][0] == inputs[0][1]:
                continue
            vpoints = parse_vpoints(expr)
            start = vpoints[inputs[0][0]].slope_angle(vpoints[inputs[0][1]])
            for middle in (start + 2, start + 35, start - 2):
                try:
                    path = sweep(vpoints, inputs, [
                        start + (middle - start) * k / 10 for k in range(10)
                    ] + [middle + h * k for k in (-2, -1, 0, 1, 2)])
                except ValueError:
                    # Out of its travel
                    continue
                path = ([p[10:] for p in path[0]],
                        {i: p[10:] for i, p in path[1].items()})
                _, vel, acc = path_motion(vpoints, inputs, *path, 1)
                for i, p in enumerate(path[0]):
                    p = array(p)
                    v = (p[0] - 8 * p[1] + 8 * p[3] - p[4]) / (12 * h)
                    a = (-p[0] + 16 * p[1] - 30 * p[2] + 16 * p[3] - p[4]) / (12 * h * h)
                    size = 1 + hypot(*v)
                    self.assertVector(v, vel[2, i, 1], 1e-6 * size, (name, i))
                    self.assertVector(a, acc[2, i, 1], 1e-5 * size ** 2, (name, i))

    def test_wrong_path(self):
        """A path of another mechanism is refused."""
        path = sweep(four_bar_vpoints(), ((0, 2),), range(10))
        path[0][3] = [(x + 5, y) for x, y in path[0][3]]
        with self.assertRaises(ValueError):
            path_motion(four_bar_vpoints(), ((0, 2),), *path, 360)

    def test_dead_center(self):
        """The rocker velocity has no answer when the links are in line."""
        a, b, c, d = 60., 40., 40., 90.
        t = acos((a * a + d * d - (b + c) ** 2) / (2 * a * d))
        x, y = a * cos(t), a * sin(t)
        vpoints = [
            VPoint.r_joint(['ground', 'L1'], 0, 0),
            VPoint.r_joint(['ground', 'L3'], d, 0),
            VPoint.r_joint(['L1', 'L2'], x, y),
            VPoint.r_joint(['L2', 'L3'], (x + d) / 2, y / 2),
        ]
        solver = Kinematics(vpoints, ((0, 2),))
        q = solver.fit([(p.x, p.y) for p in vpoints])
        self.assertTrue(np_isnan(solver.motion(q, [1.])[0]).all())
        self.assertLess(solver.singular_values(q)[-1], 1e-9)

    def test_transmission_angle(self):
        """The law of cosines gives the angle of a four-bar linkage."""
        vpoints = four_bar_vpoints()
        exprs = t_config(vpoints, ((0, 2),))
        for i in range(0, 360, 5):
            move(vpoints, expr_solving(exprs, four_bar_vpoints(), {(0, 2): i}))
            diagonal = (CRANK ** 2 + GROUND ** 2
                        - 2 * CRANK * GROUND * cos(radians(i)))
            a = degrees(acos((COUPLER ** 2 + ROCKER ** 2 - diagonal)
                             / (2 * COUPLER * ROCKER)))
            self.assertAlmostEqual(
                min(a, 180 - a), transmission_angle(vpoints, exprs.as_list()), 9)

    def test_transmission_angle_slider(self):
        """The rod is square to the slot at zero degrees."""
        vpoints = parse_vpoints(SLIDER)
        exprs = t_config(vpoints, ((0, 1),))
        for i in range(0, 360, 5):
            move(vpoints, expr_solving(exprs, parse_vpoints(SLIDER), {(0, 1): i}))
            self.assertAlmostEqual(
                degrees(acos(abs(30 * sin(radians(i))) / 80)),
                transmission_angle(vpoints, exprs.as_list()), 9)

    def test_rigid_structure(self):
        """Three cranks can only turn if they are parallel and equal."""
        def cranks(x: float, y: float):
            return Kinematics([
                VPoint.r_joint(['ground', 'L1'], 0, 0),
                VPoint.r_joint(['ground', 'L2'], 50, 0),
                VPoint.r_joint(['ground', 'L3'], 90, 0),
                VPoint.r_joint(['L1', 'L4'], 10, 30),
                VPoint.r_joint(['L2', 'L4'], 60, 30),
                VPoint.r_joint(['L3', 'L4'], x, y),
            ], ()).mobility()

        self.assertEqual(1, cranks(100, 30))
        # The normals of all cranks still meet in a point, so it can shake
        # by an infinitely small amount, but it can not turn
        self.assertEqual(0, cranks(105, 45))
        self.assertEqual(0, cranks(100, 31))
