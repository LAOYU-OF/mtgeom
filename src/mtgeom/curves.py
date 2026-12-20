"""Arc-length parameterized protofilament curves and lattice correction (nm)."""
from __future__ import annotations

from typing import Optional
import numpy as np
from scipy.interpolate import BSpline

from .topology import MicrotubuleTopology, make_orthonormal_basis

DEFAULT_CURVE_CUTOFF_MULTIPLIER = 4.5


def _unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / n if n > 1e-12 else np.zeros_like(v)


def calibrate_lattice_zigzag(topology: MicrotubuleTopology, ref_centroids_nm: np.ndarray) -> np.ndarray:
    """Estimate the median alternating displacement, jointly fitting drift and parity."""
    values = []
    axis = _unit(topology.axis_unit)
    for pf in topology.protofilaments:
        for seg in pf.contiguous_segments:
            if len(seg) < 4:
                continue
            p = np.asarray(ref_centroids_nm)[seg]
            r = p.mean(axis=0) - topology.axis_origin_nm
            er = _unit(r - np.dot(r, axis) * axis)
            if np.linalg.norm(er) < 1e-9:
                continue
            ep = _unit(np.cross(axis, er))
            k = np.arange(len(p))
            design = np.column_stack((np.ones(len(k)), k, (-1.0) ** k))
            values.append(np.linalg.lstsq(design, p @ np.column_stack((er, ep)), rcond=None)[0][2])
    if not values:
        return np.zeros(2)
    d = np.median(values, axis=0)
    return d * min(1.0, 0.15 / max(np.linalg.norm(d), 1e-30))


def dezigzag_segment(pts: np.ndarray, radial_ref: np.ndarray, d0: np.ndarray) -> np.ndarray:
    """Remove alternating offsets using a minimally rotating frame at every point."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 3 or np.linalg.norm(d0) < 1e-9:
        return p.copy()
    chords = np.empty_like(p)
    chords[0], chords[-1] = p[1] - p[0], p[-1] - p[-2]
    chords[1:-1] = p[2:] - p[:-2]
    tangents = np.array([_unit(v) for v in chords])
    t = tangents[0]
    er = _unit(radial_ref - np.dot(radial_ref, t) * t)
    if np.linalg.norm(er) < 1e-9:
        er, _ = make_orthonormal_basis(t)
    out = p.copy()
    for k, t in enumerate(tangents):
        if k:
            prev = tangents[k - 1]
            v = np.cross(prev, t)
            c = float(np.clip(np.dot(prev, t), -1, 1))
            if c > -1 + 1e-10:
                er = er + np.cross(v, er) + np.cross(v, np.cross(v, er)) / (1 + c)
            er = _unit(er - np.dot(er, t) * t)
            if np.linalg.norm(er) < 1e-9:
                er, _ = make_orthonormal_basis(t)
        ep = _unit(np.cross(t, er))
        out[k] -= (-1.0) ** k * (d0[0] * er + d0[1] * ep)
    return out


class ProtofilamentCurve:
    """Smooth a contiguous PF segment with a cubic third-derivative penalty."""

    def __init__(self, points_nm: np.ndarray, monomer_rise_nm: Optional[float] = None,
                 curve_cutoff_nm: Optional[float] = None):
        y = np.asarray(points_nm, dtype=float)
        if y.ndim != 2 or y.shape[1] != 3 or len(y) < 2 or not np.isfinite(y).all():
            raise ValueError("points_nm must contain at least two finite 3D points")
        steps = np.linalg.norm(np.diff(y, axis=0), axis=1)
        if np.any(steps <= 1e-12):
            raise ValueError("successive curve points must be distinct")
        self.s = np.r_[0., np.cumsum(steps)]
        self.length = float(self.s[-1])
        h = float(monomer_rise_nm) if monomer_rise_nm is not None else float(np.median(steps))
        if not np.isfinite(h) or h <= 0:
            raise ValueError("monomer rise must be positive")
        self.cutoff_nm = float(curve_cutoff_nm) if curve_cutoff_nm is not None else DEFAULT_CURVE_CUTOFF_MULTIPLIER * h
        if not np.isfinite(self.cutoff_nm) or self.cutoff_nm <= 0:
            raise ValueError("curve cutoff must be positive")
        self._linear = len(y) == 2
        if len(y) < 5:
            degree = 1 if self._linear else 2
            self._poly = np.polynomial.polynomial.polyfit(self.s, y, degree)
            fitted = np.polynomial.polynomial.polyval(self.s, self._poly).T
            self.edf = float(degree + 1)
        else:
            knots = np.r_[[self.s[0]] * 4, self.s[1:-1], [self.s[-1]] * 4]
            count = len(y) + 2
            basis = BSpline(knots, np.eye(count), 3, extrapolate=False)
            b = basis(self.s)
            third = basis.derivative(3)((self.s[:-1] + self.s[1:]) / 2)
            penalty = third.T @ (steps[:, None] * third)
            lam = (self.cutoff_nm / (2 * np.pi)) ** 6 / h
            system = b.T @ b + lam * penalty
            coef = np.linalg.solve(system, b.T @ y)
            self._spline = BSpline(knots, coef, 3, extrapolate=False)
            fitted = b @ coef
            self.edf = float(np.trace(np.linalg.solve(system, b.T @ b)))
        self.rmse_fit_nm = float(np.sqrt(np.mean(np.sum((fitted - y) ** 2, axis=1))))
        if self._linear:
            self.rmse_fit_nm = 0.0
        self.kink_warning = self.rmse_fit_nm > 0.25

    def _derivative(self, s, order):
        x = np.asarray(s, dtype=float)
        if hasattr(self, '_spline'):
            return self._spline(x, nu=order)
        coef = np.polynomial.polynomial.polyder(self._poly, m=order, axis=0)
        return np.moveaxis(np.polynomial.polynomial.polyval(x, coef), 0, -1)

    def evaluate(self, s):
        return self._derivative(s, 0)

    def tangent(self, s):
        d = self._derivative(s, 1)
        return d / np.maximum(np.linalg.norm(d, axis=-1, keepdims=True), 1e-30)

    def curvature(self, s):
        d = self._derivative(s, 1)
        if self._linear:
            return np.full_like(d, np.nan)
        dd = self._derivative(s, 2)
        speed = np.linalg.norm(d, axis=-1, keepdims=True)
        t = d / np.maximum(speed, 1e-30)
        return (dd - np.sum(dd * t, axis=-1, keepdims=True) * t) / np.maximum(speed ** 2, 1e-30)

    def sample(self, n_per_bond: int = 8) -> np.ndarray:
        if n_per_bond < 1:
            raise ValueError("n_per_bond must be positive")
        x = np.concatenate([np.linspace(a, b, n_per_bond, endpoint=False)
                            for a, b in zip(self.s[:-1], self.s[1:])] + [self.s[-1:]])
        return self.evaluate(x)


def intersect_curve_with_plane(curve: ProtofilamentCurve, plane_origin: np.ndarray,
                               plane_normal: np.ndarray) -> Optional[np.ndarray]:
    """Return the sampled crossing nearest the plane origin, if one exists."""
    p = curve.sample(8)
    d = (p - plane_origin) @ plane_normal
    candidates = []
    for i in range(len(p) - 1):
        if d[i] * d[i + 1] <= 0:
            denom = d[i + 1] - d[i]
            t = -d[i] / denom if abs(denom) > 1e-12 else 0.0
            candidates.append(p[i] + np.clip(t, 0, 1) * (p[i + 1] - p[i]))
    return min(candidates, key=lambda v: np.linalg.norm(v - plane_origin)) if candidates else None
