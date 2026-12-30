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
from math import atan2, degrees, pi, radians
from numpy import (
    abs as np_abs, arctan2, array, broadcast_to, concatenate, cos, cumsum,
    diff, einsum, full, isfinite, median, nan, ndarray, sin, stack, zeros,
    hypot,
)
from numpy.linalg import svd
from .expression import VJoint, VLink, VPoint

_Coord = Tuple[float, float]
_Pair = Tuple[int, int]
# Singular values below this are zero, the unknowns have comparable sizes
_RANK = 1e-9
# Samples of a path which are solved together
_BATCH = 500


def _dot(a: ndarray, b: ndarray) -> ndarray:
    """Dot product of the last axis."""
    return (a * b).sum(axis=-1)


def _turned(angle: ndarray) -> Tuple[ndarray, ndarray]:
    """Unit vectors in a direction, and to the left of it."""
    c, s = cos(angle), sin(angle)
    return stack([c, s], axis=-1), stack([-s, c], axis=-1)


def _solve(rows: ndarray, right: ndarray) -> Tuple[ndarray, ndarray]:
    """Least squares solutions and the ranks of a batch of systems."""
    u, s, v = svd(rows, full_matrices=False)
    good = s > _RANK * s[..., :1]
    part = einsum('...ji,...j->...i', u, right)
    part = part * good / (s + ~good)
    return einsum('...ji,...j->...i', v, part), good.sum(axis=-1)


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
    #
    # The unknowns `q` have the shape `(..., size)`, so many positions can be
    # solved together.

    def _point(self, q: ndarray, node: int, link: str) -> Tuple[ndarray, ndarray]:
        """Position of a joint on a link, and its derivative with respect to
        the unknowns."""
        p = array([self.vpoints[node].x, self.vpoints[node].y])
        row = zeros((*q.shape[:-1], 2, self.size))
        if link == VLink.FRAME:
            return broadcast_to(p, (*q.shape[:-1], 2)), row
        n = 3 * self.links[link]
        along, left = _turned(q[..., n + 2] / self.scale)
        s = p - self.center[link]
        arm = along * s[0] + left * s[1]
        row[..., 0, n] = row[..., 1, n + 1] = 1
        row[..., 0, n + 2] = -arm[..., 1] / self.scale
        row[..., 1, n + 2] = arm[..., 0] / self.scale
        return q[..., n:n + 2] + arm, row

    def _rotation(self, q: ndarray, link: str) -> Tuple[ndarray, ndarray]:
        """Rotation of a link in radians, and its derivative."""
        row = zeros(q.shape)
        if link == VLink.FRAME:
            return zeros(q.shape[:-1]), row
        n = 3 * self.links[link] + 2
        row[..., n] = 1 / self.scale
        return q[..., n] / self.scale, row

    def fit(self, position: Sequence) -> ndarray:
        """Find the position and the rotation of the links.

        Use the format of the solvers: a slider has its slot and its pin.
        """
        slot = array([c[0] if p.type != VJoint.R else c
                      for p, c in zip(self.vpoints, position)], dtype=float)
        pin = array([c[1] if p.type != VJoint.R else c
                     for p, c in zip(self.vpoints, position)], dtype=float)
        return self.fit_path(slot, pin)

    def fit_path(self, slot: ndarray, pin: ndarray) -> ndarray:
        """The same for many positions. The shapes are `(..., joints, 2)`."""
        q = zeros((*pin.shape[:-2], self.size))
        for link, n in self.links.items():
            nodes = self.joints[link]
            real = stack([(slot if self.is_slot(i, link) else pin)[..., i, :]
                          for i in nodes], axis=-2)
            center = real.mean(axis=-2)
            design = array([[self.vpoints[i].x, self.vpoints[i].y]
                            for i in nodes]) - self.center[link]
            real = real - center[..., None, :]
            q[..., 3 * n:3 * n + 2] = center
            q[..., 3 * n + 2] = self.scale * arctan2(
                (design[:, 0] * real[..., 1] - design[:, 1] * real[..., 0]).sum(axis=-1),
                (design * real).sum(axis=(-2, -1)))
        # A link with a single point turns with the slot it slides in
        for p in self.vpoints:
            if p.type != VJoint.P:
                continue
            known = [link for link in p.links if link == VLink.FRAME
                     or len(self.joints[link]) > 1]
            for link in p.links:
                if known and link not in known:
                    q[..., 3 * self.links[link] + 2] = (
                        self._rotation(q, known[0])[0] * self.scale)
        return q

    def _slide(self, q: ndarray, node: int):
        """The pin relative to the slot, and the directions of the slot."""
        p = self.vpoints[node]
        pin, pin_row = self._point(q, node, p.links[1])
        slot, slot_row = self._point(q, node, p.links[0])
        turn, turn_row = self._rotation(q, p.links[0])
        along, normal = _turned(radians(p.angle) + turn)
        return pin - slot, pin_row - slot_row, turn, turn_row, along, normal

    @staticmethod
    def _along_row(d, d_row, turn_row, along, normal) -> ndarray:
        """Derivative of the distance of the pin along the slot."""
        return (einsum('...i,...ij->...j', along, d_row)
                + _dot(d, normal)[..., None] * turn_row)

    def equations(self, q: ndarray, offset: bool = True) -> Tuple[ndarray, ndarray]:
        """The errors of the joints and their derivatives.

        `offset`: Include the sliders which have a fixed offset.
        """
        shape = q.shape[:-1]
        error: List[ndarray] = []
        rows: List[ndarray] = []
        for i, p in enumerate(self.vpoints):
            if len(p.links) < 2:
                continue
            pins = p.links if p.type == VJoint.R else p.links[1:]
            if len(pins) > 1:
                first, first_row = self._point(q, i, pins[0])
            for link in pins[1:]:
                other, row = self._point(q, i, link)
                for k in (0, 1):
                    error.append(other[..., k] - first[..., k])
                    rows.append(row[..., k, :] - first_row[..., k, :])
            if p.type == VJoint.R:
                continue
            d, d_row, turn, turn_row, along, normal = self._slide(q, i)
            error.append(_dot(d, normal))
            rows.append(einsum('...i,...ij->...j', normal, d_row)
                        - _dot(d, along)[..., None] * turn_row)
            if p.type == VJoint.P:
                for link in pins:
                    other_turn, row = self._rotation(q, link)
                    error.append((other_turn - turn) * self.scale)
                    rows.append((row - turn_row) * self.scale)
            if offset and p.has_offset() and (i, i) not in self.inputs:
                error.append(zeros(shape))
                rows.append(self._along_row(d, d_row, turn_row, along, normal))
        if not rows:
            return zeros((*shape, 0)), zeros((*shape, 0, self.size))
        return stack(error, axis=-1), stack(rows, axis=-2)

    def _input_rows(self, q: ndarray) -> ndarray:
        rows = []
        for b, d in self.inputs:
            if b != d:
                rows.append(self._rotation(q, self.driven_link((b, d)))[1])
                continue
            v, v_row, _, turn_row, along, normal = self._slide(q, b)
            rows.append(self._along_row(v, v_row, turn_row, along, normal))
        if not rows:
            return zeros((*q.shape[:-1], 0, self.size))
        return stack(rows, axis=-2)

    def input_values(self, q: ndarray) -> ndarray:
        """Rotation of the input links in radians, or the slider offset."""
        values = []
        for b, d in self.inputs:
            if b != d:
                values.append(self._rotation(q, self.driven_link((b, d)))[0])
                continue
            v, _, _, _, along, _ = self._slide(q, b)
            values.append(_dot(v, along))
        return stack(values, axis=-1)

    def correct(self, q: ndarray) -> ndarray:
        """Remove the small errors of the position. Raise `ValueError` if the
        position does not belong to this mechanism."""
        start = q
        worst = 0.
        for _ in range(8):
            error, rows = self.equations(q, offset=False)
            worst = np_abs(error).max(initial=0.)
            if worst < 1e-13 * self.scale:
                break
            q = q - _solve(rows, error)[0]
        if (worst > 1e-9 * self.scale
                or np_abs(q - start).max(initial=0.) > 1e-3 * self.scale):
            raise ValueError("the position does not fit the mechanism")
        return q

    # Motion

    def _acceleration_terms(self, q: ndarray, v: ndarray) -> ndarray:
        """The parts of the second derivative of the equations which only
        depend on the velocity."""
        shape = q.shape[:-1]

        def turning(node: int, link: str) -> ndarray:
            """Centripetal acceleration of a joint on a link."""
            if link == VLink.FRAME:
                return zeros((*shape, 2))
            n = 3 * self.links[link]
            w = v[..., n + 2, None] / self.scale
            return -w * w * (self._point(q, node, link)[0] - q[..., n:n + 2])

        def slide(node: int, across: bool) -> ndarray:
            """Second derivative of the distance along or across the slot,
            in a direction which turns with the slot."""
            p = self.vpoints[node]
            d, d_row, _, turn_row, along, normal = self._slide(q, node)
            e, left = (normal, -along) if across else (along, normal)
            w = _dot(turn_row, v)
            return (2 * w * _dot(left, einsum('...ij,...j->...i', d_row, v))
                    - w * w * _dot(e, d)
                    + _dot(e, turning(node, p.links[1]) - turning(node, p.links[0])))

        terms: List[ndarray] = []
        for i, p in enumerate(self.vpoints):
            if len(p.links) < 2:
                continue
            pins = p.links if p.type == VJoint.R else p.links[1:]
            for link in pins[1:]:
                difference = turning(i, link) - turning(i, pins[0])
                terms.extend((difference[..., 0], difference[..., 1]))
            if p.type == VJoint.R:
                continue
            terms.append(slide(i, True))
            if p.type == VJoint.P:
                terms.extend([zeros(shape)] * len(pins))
            if p.has_offset() and (i, i) not in self.inputs:
                terms.append(slide(i, False))
        for b, d in self.inputs:
            terms.append(slide(b, False) if b == d else zeros(shape))
        return stack(terms, axis=-1)

    def _system(self, q: ndarray) -> ndarray:
        return concatenate([self.equations(q)[1], self._input_rows(q)], axis=-2)

    @staticmethod
    def _used(rows: ndarray) -> ndarray:
        """The unknowns which have any equation."""
        return np_abs(rows).max(axis=tuple(range(rows.ndim - 1)), initial=0.) > 0

    def motion(self, q: ndarray, speed: Sequence[float]) -> Tuple[ndarray, ndarray]:
        """Velocity and acceleration of the unknowns for constant speeds of
        the inputs. They are NAN where the inputs do not define them, which
        is the case at a dead center."""
        rows = self._system(q)
        used = self._used(rows)
        rows = rows[..., used]
        right = zeros(rows.shape[:-1])
        right[..., right.shape[-1] - len(self.inputs):] = speed
        v = zeros(q.shape)
        a = zeros(q.shape)
        v[..., used], rank = _solve(rows, right)
        error = np_abs(einsum('...ij,...j->...i', rows, v[..., used]) - right).max(axis=-1)
        a[..., used] = _solve(rows, -self._acceleration_terms(q, v))[0]
        bad = (rank < used.sum()) | (error > 1e-6 * np_abs(right).max(axis=-1))
        v[bad] = a[bad] = nan
        return v, a

    def joint_motion(self, q: ndarray, v: ndarray, a: ndarray) -> ndarray:
        """Turn the unknowns into the motion of the joints.

        The shape is `(..., joints, 2, 2, 2)`: slot or pin (the same for
        revolute joints), velocity or acceleration, x or y.
        """
        out = zeros((*q.shape[:-1], len(self.vpoints), 2, 2, 2))
        for i, p in enumerate(self.vpoints):
            if not p.links:
                continue
            for k, link in enumerate((p.links[0], p.links[-1])):
                if link == VLink.FRAME:
                    continue
                n = 3 * self.links[link]
                pos, row = self._point(q, i, link)
                w = v[..., n + 2, None] / self.scale
                out[..., i, k, 0, :] = einsum('...ij,...j->...i', row, v)
                out[..., i, k, 1, :] = (einsum('...ij,...j->...i', row, a)
                                        - w * w * (pos - q[..., n:n + 2]))
        return out

    # Mobility

    def singular_values(self, q: ndarray) -> ndarray:
        """Singular values of the equations and the inputs.

        The smallest one is zero at a dead center, where the inputs do not
        define the position of the other links.
        """
        rows = self._system(q)
        used = self._used(rows)
        rows = rows[..., used]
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
        design = array([(p.x, p.y) for p in self.vpoints], dtype=float)
        q = self.fit_path(design, design)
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
    if (len(path) != len(solver.vpoints) or not solver.inputs or not count
            or any(len(slider_path.get(i, ())) < count
                   for i, p in enumerate(solver.vpoints)
                   if p.type != VJoint.R and isfinite(path[i]).any())):
        raise ValueError("the path does not fit the mechanism")
    pin = stack([array(p[:count], dtype=float) for p in path], axis=1)
    slot = pin.copy()
    for i, p in enumerate(solver.vpoints):
        if p.type != VJoint.R:
            slot[:, i] = array(slider_path[i][:count], dtype=float)
    good = isfinite(pin).all(axis=(1, 2)) & isfinite(slot).all(axis=(1, 2))
    solved = good.nonzero()[0]
    batches = [solved[n:n + _BATCH] for n in range(0, len(solved), _BATCH)]
    poses = full((count, solver.size), nan)
    values = full((count, len(solver.inputs)), nan)
    for n in batches:
        poses[n] = solver.correct(solver.fit_path(slot[n], pin[n]))
        values[n] = solver.input_values(poses[n])
    rotary = array([b != d for b, d in solver.inputs])
    step = diff(values, axis=0)
    step[:, rotary] = (step[:, rotary] + pi) % (2 * pi) - pi
    rate = array([radians(speed) if r else speed for r in rotary])
    # The direction of the input which moves the most around each sample
    known = step.copy()
    known[~isfinite(step).all(axis=1)] = 0
    change = zeros((count, len(rate)))
    change[1:] += known
    change[:-1] += known
    active = np_abs(change / rate).argmax(axis=1)
    speeds = zeros((count, len(rate)))
    for n in range(count):
        i = active[n]
        speeds[n, i] = rate[i] * (-1 if change[n, i] < 0 else 1)
    velocity = full((count, len(path), 2, 2), nan)
    acceleration = velocity.copy()
    for n in batches:
        out = solver.joint_motion(poses[n], *solver.motion(poses[n], speeds[n]))
        velocity[n] = out[..., 0, :]
        acceleration[n] = out[..., 1, :]
    time = zeros(count)
    if count > 1:
        used = np_abs(step / rate).max(axis=1)
        fine = isfinite(used)
        used[~fine] = median(used[fine]) if fine.any() else 0.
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
