# -*- coding: utf-8 -*-

"""Velocity, acceleration and mobility from the equations of the links.

Every link is a rigid body with a position and a rotation. The joints give
the equations between them. Differentiating the equations gives a linear
system for the velocities and the accelerations, so nothing is estimated
from the neighboring positions of a path.
"""

from __future__ import annotations

__author__ = "Pyslvs contributors"
__license__ = "AGPL"

from typing import Dict, List, Mapping, Optional, Sequence, Tuple
from math import atan2, cos, degrees, radians, sin
from numpy import (
    abs as np_abs, array, cumsum, diff, full, isfinite, median, nan, ndarray,
    zeros, hypot,
)
from numpy.linalg import lstsq, svd
from .expression import VJoint, VLink, VPoint

_Coord = Tuple[float, float]
_Pair = Tuple[int, int]
# Singular values below this are zero, the unknowns have comparable sizes
_RANK = 1e-9


class Kinematics:
    """Equations of motion of a mechanism.

    The shape of the links is taken from the design position (`x` and `y`) of
    the joints. A slider has two points: its slot, which is fixed on the first
    link, and its pin, which is fixed on the other links.
    """

    def __init__(self, vpoints: Sequence[VPoint], inputs: Sequence[_Pair] = ()):
        self.vpoints = list(vpoints)
        self.inputs = list(inputs)
        joints: Dict[str, List[int]] = {}
        for i, p in enumerate(self.vpoints):
            for name in p.links:
                joints.setdefault(name, []).append(i)
        self.joints = joints
        self.links = {name: n for n, name in enumerate(
            name for name in joints if name != VLink.FRAME)}
        self.center = {
            name: array([[self.vpoints[i].x, self.vpoints[i].y]
                         for i in nodes]).mean(axis=0)
            for name, nodes in joints.items()}
        # The size of the mechanism, to compare rotations with lengths
        size = max((hypot(p.x - c[0], p.y - c[1])
                    for name, c in self.center.items() if name != VLink.FRAME
                    for p in (self.vpoints[i] for i in joints[name])),
                   default=0.)
        self.scale = size or 1.
        # A link has 2 position unknowns and its rotation times the scale
        self.size = 3 * len(self.links)

    def is_slot(self, node: int, link: str) -> bool:
        """Return true if the point on this link is the slot."""
        p = self.vpoints[node]
        return p.type != VJoint.R and p.links[0] == link

    def driven_link(self, pair: _Pair) -> str:
        """Get the link which is turned by an input."""
        b, d = pair
        for name in self.vpoints[d].links:
            if name != VLink.FRAME and name in self.vpoints[b].links:
                return name
        raise ValueError(f"no link between the input joints {b} and {d}")

    # Positions

    def _point(self, q: ndarray, node: int, link: str):
        """Position of a joint on a link, its derivative with respect to the
        unknowns, and the part of the acceleration from the rotation."""
        p = array([self.vpoints[node].x, self.vpoints[node].y])
        row = zeros((2, self.size))
        if link == VLink.FRAME:
            return p, row
        n = 3 * self.links[link]
        a = q[n + 2] / self.scale
        s = p - self.center[link]
        arm = array([cos(a) * s[0] - sin(a) * s[1], sin(a) * s[0] + cos(a) * s[1]])
        row[0, n] = row[1, n + 1] = 1
        row[0, n + 2] = -arm[1] / self.scale
        row[1, n + 2] = arm[0] / self.scale
        return q[n:n + 2] + arm, row

    def _rotation(self, q: ndarray, link: str) -> Tuple[float, ndarray]:
        row = zeros(self.size)
        if link == VLink.FRAME:
            return 0., row
        n = 3 * self.links[link] + 2
        row[n] = 1 / self.scale
        return q[n] / self.scale, row

    def fit(self, position: Sequence) -> ndarray:
        """Find the position and the rotation of the links."""
        q = zeros(self.size)
        for link, n in self.links.items():
            nodes = self.joints[link]
            real = array([position[i][0 if self.is_slot(i, link) else -1]
                          if self.vpoints[i].type != VJoint.R else position[i]
                          for i in nodes], dtype=float)
            center = real.mean(axis=0)
            design = array([[self.vpoints[i].x, self.vpoints[i].y]
                            for i in nodes]) - self.center[link]
            real = real - center
            angle = atan2((design[:, 0] * real[:, 1] - design[:, 1] * real[:, 0]).sum(),
                          (design * real).sum())
            q[3 * n:3 * n + 2] = center
            q[3 * n + 2] = angle * self.scale
        # A link with a single point turns with the slot it slides in
        for p in self.vpoints:
            if p.type != VJoint.P:
                continue
            known = [link for link in p.links if link == VLink.FRAME
                     or len(self.joints[link]) > 1]
            for link in p.links:
                if known and link not in known:
                    q[3 * self.links[link] + 2] = (
                        self._rotation(q, known[0])[0] * self.scale)
        return q

    def equations(self, q: ndarray, offset: bool = True):
        """The errors of the joints and their derivatives.

        `offset`: Include the sliders which have a fixed offset.
        """
        error: List[float] = []
        rows: List[ndarray] = []
        for i, p in enumerate(self.vpoints):
            if len(p.links) < 2:
                continue
            pins = p.links if p.type == VJoint.R else p.links[1:]
            first, first_row = self._point(q, i, pins[0])
            for link in pins[1:]:
                other, row = self._point(q, i, link)
                error.extend(other - first)
                rows.extend(row - first_row)
            if p.type == VJoint.R:
                continue
            slot, slot_row = self._point(q, i, p.links[0])
            turn, turn_row = self._rotation(q, p.links[0])
            a = radians(p.angle) + turn
            along = array([cos(a), sin(a)])
            normal = array([-sin(a), cos(a)])
            d = first - slot
            error.append(d @ normal)
            rows.append(normal @ (first_row - slot_row) - (d @ along) * turn_row)
            if p.type == VJoint.P:
                for link in pins:
                    other_turn, row = self._rotation(q, link)
                    error.append((other_turn - turn) * self.scale)
                    rows.append((row - turn_row) * self.scale)
            if offset and p.has_offset() and (i, i) not in self.inputs:
                error.append(0.)
                rows.append(along @ (first_row - slot_row) + (d @ normal) * turn_row)
        return array(error), array(rows).reshape(-1, self.size)

    def _input_rows(self, q: ndarray) -> ndarray:
        rows = []
        for b, d in self.inputs:
            if b != d:
                rows.append(self._rotation(q, self.driven_link((b, d)))[1])
                continue
            p = self.vpoints[b]
            pin, row = self._point(q, b, p.links[1])
            slot, slot_row = self._point(q, b, p.links[0])
            turn, turn_row = self._rotation(q, p.links[0])
            a = radians(p.angle) + turn
            along = array([cos(a), sin(a)])
            normal = array([-sin(a), cos(a)])
            rows.append(along @ (row - slot_row) + ((pin - slot) @ normal) * turn_row)
        return array(rows).reshape(-1, self.size)

    def input_values(self, q: ndarray) -> List[float]:
        """Rotation of the input links in radians, or the slider offset."""
        values = []
        for b, d in self.inputs:
            if b != d:
                values.append(self._rotation(q, self.driven_link((b, d)))[0])
                continue
            p = self.vpoints[b]
            pin = self._point(q, b, p.links[1])[0]
            slot = self._point(q, b, p.links[0])[0]
            a = radians(p.angle) + self._rotation(q, p.links[0])[0]
            values.append((pin - slot) @ array([cos(a), sin(a)]))
        return values

    def correct(self, q: ndarray) -> ndarray:
        """Remove the small errors of the position. Raise `ValueError` if the
        position does not belong to this mechanism."""
        start = q
        for _ in range(8):
            error, rows = self.equations(q, offset=False)
            if not len(error) or np_abs(error).max() < 1e-13 * self.scale:
                break
            q = q - lstsq(rows, error, rcond=_RANK)[0]
        else:
            if np_abs(error).max() > 1e-9 * self.scale:
                raise ValueError("the position does not fit the mechanism")
        if len(q) and np_abs(q - start).max() > 1e-3 * self.scale:
            raise ValueError("the position does not fit the mechanism")
        return q

    # Motion

    def _acceleration_terms(self, q: ndarray, v: ndarray) -> ndarray:
        """The parts of the second derivative of the equations which only
        depend on the velocity."""

        def turning(node: int, link: str) -> ndarray:
            """Centripetal acceleration of a joint on a link."""
            if link == VLink.FRAME:
                return zeros(2)
            n = 3 * self.links[link]
            w = v[n + 2] / self.scale
            return -w * w * (self._point(q, node, link)[0] - q[n:n + 2])

        terms: List[float] = []

        def slide(node: int, direction: float) -> float:
            """Second derivative of the distance in a direction which turns
            with the slot."""
            p = self.vpoints[node]
            pin, pin_row = self._point(q, node, p.links[1])
            slot, slot_row = self._point(q, node, p.links[0])
            turn, turn_row = self._rotation(q, p.links[0])
            w = turn_row @ v
            a = radians(p.angle) + turn + direction
            e = array([cos(a), sin(a)])
            left = array([-sin(a), cos(a)])
            d = pin - slot
            return (2 * w * (left @ ((pin_row - slot_row) @ v)) - w * w * (e @ d)
                    + e @ (turning(node, p.links[1]) - turning(node, p.links[0])))

        quarter = radians(90)
        for i, p in enumerate(self.vpoints):
            if len(p.links) < 2:
                continue
            pins = p.links if p.type == VJoint.R else p.links[1:]
            for link in pins[1:]:
                terms.extend(turning(i, link) - turning(i, pins[0]))
            if p.type == VJoint.R:
                continue
            terms.append(slide(i, quarter))
            if p.type == VJoint.P:
                terms.extend([0.] * len(pins))
            if p.has_offset() and (i, i) not in self.inputs:
                terms.append(slide(i, 0.))
        for b, d in self.inputs:
            terms.append(slide(b, 0.) if b == d else 0.)
        return array(terms)

    def _system(self, q: ndarray) -> ndarray:
        rows = self.equations(q)[1]
        full_rows = zeros((len(rows) + len(self.inputs), self.size))
        full_rows[:len(rows)] = rows
        full_rows[len(rows):] = self._input_rows(q)
        return full_rows

    def _used(self, rows: ndarray) -> ndarray:
        """The unknowns which have any equation."""
        return np_abs(rows).max(axis=0) > 0 if len(rows) else zeros(self.size, bool)

    def motion(self, q: ndarray, speed: Sequence[float]):
        """Velocity and acceleration of the unknowns for constant speeds of
        the inputs. They are NAN where the inputs do not define them, which
        is the case at a dead center."""
        rows = self._system(q)
        used = self._used(rows)
        right = zeros(len(rows))
        right[len(rows) - len(self.inputs):] = speed
        v = zeros(self.size)
        a = zeros(self.size)
        rows = rows[:, used]
        v[used], _, rank, _ = lstsq(rows, right, rcond=_RANK)
        if rank < used.sum() or np_abs(rows @ v[used] - right).max() > (
                1e-6 * max(1e-300, np_abs(right).max())):
            v[:] = a[:] = nan
            return v, a
        a[used] = lstsq(rows, -self._acceleration_terms(q, v), rcond=_RANK)[0]
        return v, a

    def joint_motion(self, q: ndarray, v: ndarray, a: ndarray) -> ndarray:
        """Turn the unknowns into the motion of the joints.

        The shape is `(joints, 2, 2, 2)`: slot or pin (the same for revolute
        joints), velocity or acceleration, x or y.
        """
        out = zeros((len(self.vpoints), 2, 2, 2))
        for i, p in enumerate(self.vpoints):
            if not p.links:
                continue
            for k, link in enumerate((p.links[0], p.links[-1])):
                if link == VLink.FRAME:
                    continue
                n = 3 * self.links[link]
                pos, row = self._point(q, i, link)
                w = v[n + 2] / self.scale
                out[i, k, 0] = row @ v
                out[i, k, 1] = row @ a - w * w * (pos - q[n:n + 2])
        return out

    # Mobility

    def singular_values(self, q: ndarray) -> ndarray:
        """Singular values of the equations and the inputs.

        The smallest one is zero at a dead center, where the inputs do not
        define the position of the other links.
        """
        rows = self._system(q)
        used = self._used(rows)
        rows = rows[:, used]
        value = svd(rows, compute_uv=False)
        if len(value) < used.sum():
            return zeros(1)
        return value

    def freedom(self, q: ndarray) -> int:
        """The number of independent motions at this position."""
        rows = self.equations(q)[1]
        if not len(rows):
            return self.size
        return self.size - int((svd(rows, compute_uv=False) > 1e-7).sum())

    def mobility(self) -> int:
        """Degrees of freedom, without counting redundant links twice.

        A rigid structure can have an extra motion at a single position, so
        move a little and check that the motion is still possible.
        """
        q = self.fit([((p.x, p.y), (p.x, p.y)) if p.type != VJoint.R
                      else (p.x, p.y) for p in self.vpoints])
        free = self.freedom(q)
        rows = self.equations(q)[1]
        if not free or not len(rows):
            return free
        for direction in svd(rows)[2][-free:]:
            try:
                moved = self.correct(q + direction * self.scale * 5e-4)
            except ValueError:
                return 0
            # A structure springs back to the only possible position
            if abs((moved - q) @ direction) < self.scale * 2.5e-4:
                return 0
            free = min(free, self.freedom(moved))
        return free


def path_motion(
    vpoints: Sequence[VPoint],
    inputs: Sequence[_Pair],
    path: Sequence[Sequence[_Coord]],
    slider_path: Mapping[int, Sequence[_Coord]],
    speed: float
) -> Tuple[ndarray, ndarray, ndarray]:
    """Get the velocity and the acceleration for a path of all joints.

    + `path`: The positions of each joint. For a slider it is the pin.
    + `slider_path`: The slot positions of the sliders.
    + `speed`: The constant speed of the input which is moving, in degrees or
        in length units per second. Its direction is taken from the path.

    Return the time of the samples, the velocities and the accelerations. The
    last two have the shape `(samples, joints, 2, 2)`, see
    [`Kinematics.joint_motion`](#kinematicsjoint_motion). A sample without a
    solution is NAN.

    Raise `ValueError` if the path does not belong to the mechanism.
    """
    solver = Kinematics(vpoints, inputs)
    count = min((len(p) for p in path), default=0)
    if len(path) != len(solver.vpoints) or not solver.inputs or not count:
        raise ValueError("the path does not fit the mechanism")
    poses: List[Optional[ndarray]] = []
    values = full((count, len(solver.inputs)), nan)
    for n in range(count):
        position = [
            (slider_path[i][n], path[i][n]) if p.type != VJoint.R else path[i][n]
            for i, p in enumerate(solver.vpoints)]
        if not isfinite(array([p[n] for p in path], dtype=float)).all():
            poses.append(None)
            continue
        q = solver.correct(solver.fit(position))
        poses.append(q)
        values[n] = solver.input_values(q)
    rotary = array([b != d for b, d in solver.inputs])
    step = diff(values, axis=0)
    turn = radians(180)
    step[:, rotary] = (step[:, rotary] + turn) % (2 * turn) - turn
    rate = array([radians(speed) if r else speed for r in rotary])
    velocity = full((count, len(path), 2, 2), nan)
    acceleration = velocity.copy()
    for n, q in enumerate(poses):
        if q is None:
            continue
        # The direction of the input which moves the most around this sample
        near = [s for s in (step[n - 1] if n else None,
                            step[n] if n < count - 1 else None)
                if s is not None and isfinite(s).all()]
        change = sum(near) if near else zeros(len(rate))
        active = int(np_abs(change / rate).argmax()) if near else 0
        speeds = zeros(len(rate))
        speeds[active] = rate[active] * (-1 if change[active] < 0 else 1)
        out = solver.joint_motion(q, *solver.motion(q, speeds))
        velocity[n] = out[:, :, 0]
        acceleration[n] = out[:, :, 1]
    time = zeros(count)
    if count > 1:
        used = np_abs(step / rate).max(axis=1)
        good = isfinite(used)
        used[~good] = median(used[good]) if good.any() else 0.
        time[1:] = cumsum(used)
    return time, velocity, acceleration


def transmission_angle(
    vpoints: Sequence[VPoint],
    exprs: Sequence[Sequence[str]]
) -> Optional[float]:
    """Return the smallest transmission angle at the current position in
    degrees, or `None` if there is no pair of moving links to measure.

    + `exprs`: The solution from `t_config(...).as_list()`.

    For two links joined at a point, it is the acute angle between them. For
    a link which moves a slider, it is measured from the line square to the
    slot. The motion is transmitted best at 90 degrees, and the links lock or
    change their assembly at zero.
    """
    smallest = None

    def pos(name: str) -> ndarray:
        p = vpoints[int(name[1:])]
        return array([p.cx, p.cy])

    def measure(u: ndarray, v: ndarray, crossed: bool) -> None:
        nonlocal smallest
        cross = abs(u[0] * v[1] - u[1] * v[0])
        dot = abs(u @ v)
        if not cross and not dot:
            return
        a = degrees(atan2(cross, dot) if crossed else atan2(dot, cross))
        smallest = a if smallest is None else min(smallest, a)

    for expr in exprs:
        if expr[0] == 'PLLP' and expr[-1].startswith('P'):
            a, b, c = expr[1], expr[4], expr[-1]
            links = [set(vpoints[int(n[1:])].links) for n in (a, b, c)]
            if set.intersection(*links):
                # They are on the same link
                continue
            measure(pos(a) - pos(c), pos(b) - pos(c), True)
        elif expr[0] == 'PLPP':
            p = vpoints[int(expr[-1][1:])]
            t = radians(p.angle)
            measure(pos(expr[1]) - pos(expr[-1]), array([cos(t), sin(t)]), False)
    return smallest
