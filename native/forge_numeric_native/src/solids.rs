//! The judge's solids, compiled: `forge_checks.shapes`, `.csg`, `.letters` and `.oracle`'s hot paths, bit for bit
//! (V2-stage4b-0d1.md; ADR-0024, ADR-0037).
//!
//! A part's steps are read once from two flat arrays (`forge_checks.compiled` writes them) into trees of solids, and
//! asked about many points at a time. Every operation is the Python's, in its order: the Python is the
//! specification, and `tests/test_v2_checks_compiled.py` holds the two to each other. Where the Python settles a
//! point on a surface by its first-order models, it is told so here (`UNSURE`) and does it itself.

// `!(a < b)` is NumPy's `~(a < b)`: true where either isn't a number, as the Python has it.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::collections::HashMap;
use std::f64::consts::PI;
use std::slice;

#[path = "euler.rs"]
mod euler;

use super::{acos1, asin1, atan2_1, bounds, cbrt1, exp1, hypot2, log1, sincos1, Bounds};

pub(crate) type V3 = [f64; 3];

/// A point this close to a surface is on it (`shapes.ON`).
const ON: f64 = 1e-9;
/// How far off a cell its sides are asked (`oracle.OFF`).
const OFF: f64 = 1e-6;

// ----------------------------------------------------------------------
// NumPy's small operations, as it does them
// ----------------------------------------------------------------------
#[inline(always)]
fn max(a: f64, b: f64) -> f64 {
    if a > b || a != a {
        a
    } else {
        b
    }
}

#[inline(always)]
fn min(a: f64, b: f64) -> f64 {
    if a < b || a != a {
        a
    } else {
        b
    }
}

#[inline(always)]
fn clip(x: f64, lo: f64, hi: f64) -> f64 {
    if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// `numpy.mod` by a positive number.
#[inline(always)]
fn modulo(x: f64, m: f64) -> f64 {
    let r = x % m;
    if r != 0.0 {
        if r < 0.0 {
            r + m
        } else {
            r
        }
    } else {
        0.0
    }
}

#[inline(always)]
pub(crate) fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
pub(crate) fn norm(a: &V3) -> f64 {
    dot(a, a).sqrt()
}

#[inline(always)]
pub(crate) fn less(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// How far a point is outside a box, squared: 0 within it.
#[inline(always)]
pub(crate) fn outside2(p: &V3, lo: &V3, hi: &V3) -> f64 {
    let g = [
        max(max(lo[0] - p[0], p[0] - hi[0]), 0.0),
        max(max(lo[1] - p[1], p[1] - hi[1]), 0.0),
        max(max(lo[2] - p[2], p[2] - hi[2]), 0.0),
    ];
    dot(&g, &g)
}

// ----------------------------------------------------------------------
// Frames and outlines
// ----------------------------------------------------------------------
struct Frame {
    origin: V3,
    u: V3,
    v: V3,
    w: V3,
}

impl Frame {
    #[inline(always)]
    fn local(&self, p: &V3) -> (f64, f64, f64) {
        let d = less(p, &self.origin);
        (dot(&d, &self.u), dot(&d, &self.v), dot(&d, &self.w))
    }

    #[inline(always)]
    fn world(&self, a: f64, b: f64, c: f64) -> V3 {
        let one = |k: usize| self.origin[k] + a * self.u[k] + b * self.v[k] + c * self.w[k];
        [one(0), one(1), one(2)]
    }

    #[inline(always)]
    fn turn(&self, a: f64, b: f64, c: f64) -> V3 {
        let one = |k: usize| a * self.u[k] + b * self.v[k] + c * self.w[k];
        [one(0), one(1), one(2)]
    }
}

enum Piece {
    Seg {
        x0: f64,
        y0: f64,
        dx: f64,
        dy: f64,
        length2: f64,
        na: f64,
        nb: f64,
    },
    Arc {
        cx: f64,
        cy: f64,
        r: f64,
        start: f64,
        sweep: f64,
    },
    /// An ellipse's whole edge, about the origin, longer along a.
    Oval { a: f64, b: f64 },
}

/// The point of the ellipse `(x/a)^2 + (y/b)^2 = 1` (`a >= b`) nearest a point: `ovals.nearest_on_oval`.
fn on_oval(x: f64, y: f64, a: f64, b: f64) -> (f64, f64) {
    let sx = if x.is_sign_negative() { -1.0 } else { 1.0 };
    let sy = if y.is_sign_negative() { -1.0 } else { 1.0 };
    let (u, v) = (x.abs(), y.abs());
    let (a2, b2) = (a * a, b * b);
    if a == b {
        let away = hypot2(u, v);
        return if away > 0.0 {
            (sx * (a * u / away), sy * (a * v / away))
        } else {
            (sx * a, sy * 0.0)
        };
    }
    if v == 0.0 {
        if u * a < a2 - b2 {
            let p = a2 * u / (a2 - b2);
            let share = p / a;
            return (sx * p, sy * (b * max(1.0 - share * share, 0.0).sqrt()));
        }
        return (sx * a, sy * 0.0);
    }
    let (ax, by) = (a * u, b * v);
    let mut s = by;
    for _ in 0..OVAL_STEPS {
        let c = s + (a2 - b2);
        let (m, n) = (ax / c, by / s);
        let value = m * m + n * n - 1.0;
        let slope = -2.0 * (m * m / c + n * n / s);
        let after = s - value / slope;
        if !(after > s) {
            break;
        }
        s = after;
    }
    let mut p = min(a * ax / (s + (a2 - b2)), a);
    let mut q = min(b * by / s, b);
    let (share_p, share_q) = (p / a, q / b);
    if share_p > share_q {
        p = a * max(1.0 - share_q * share_q, 0.0).sqrt();
    } else {
        q = b * max(1.0 - share_p * share_p, 0.0).sqrt();
    }
    (sx * p, sy * q)
}

/// `ovals._STEPS`.
const OVAL_STEPS: usize = 200;

/// The unit normal out of an ellipse at a point of it (`ovals._outward`).
#[inline(always)]
fn off_oval(p: f64, q: f64, a: f64, b: f64) -> (f64, f64) {
    let (n, m) = (p / (a * a), q / (b * b));
    let size = hypot2(n, m);
    (n / size, m / size)
}

/// A line of letters (`letters.Ink`): its pieces, each running one way along y, and its edge.
struct Ink {
    /// Each part: p0, p1, p2 (x, y each), whether it runs up, its lower and upper y, a, b, whether it is flat.
    parts: Vec<Part>,
    edges: Vec<Stretch>,
}

struct Part {
    p: [f64; 6],
    up: bool,
    lo: f64,
    hi: f64,
    a: f64,
    b: f64,
    flat: bool,
}

struct Stretch {
    p: [f64; 6],
    side: f64,
    hull: [f64; 4],
}

enum Outline {
    Disc(f64),
    RoundRect {
        h1: f64,
        h2: f64,
        corners: [f64; 4],
    },
    /// A convex polygon's corners, each with the way to the next.
    Polygon(Vec<[f64; 4]>),
    Letters(Ink),
    /// An ellipse: half as long, and half as wide.
    Oval(f64, f64),
}

struct Shape {
    outline: Outline,
    pieces: Vec<Piece>,
}

/// The nearest point of an outline's edge: its distance, the point, and the outward normal there.
type Edge = (f64, f64, f64, f64, f64);

impl Piece {
    #[inline(always)]
    fn distance(&self, a: f64, b: f64, bd: &Bounds) -> f64 {
        match *self {
            Piece::Seg {
                x0,
                y0,
                dx,
                dy,
                length2,
                ..
            } => {
                let t = clip(((a - x0) * dx + (b - y0) * dy) / length2, 0.0, 1.0);
                hypot2(a - (x0 + t * dx), b - (y0 + t * dy))
            }
            Piece::Arc {
                cx,
                cy,
                r,
                start,
                sweep,
            } => {
                let (s, c, _) = sincos1(arc_at(a - cx, b - cy, start, sweep), bd);
                hypot2(a - (cx + r * c), b - (cy + r * s))
            }
            Piece::Oval { a: long, b: wide } => {
                let (p, q) = on_oval(a, b, long, wide);
                hypot2(a - p, b - q)
            }
        }
    }

    #[inline(always)]
    fn edge(&self, a: f64, b: f64, bd: &Bounds) -> Edge {
        let (pa, pb, ma, mb) = match *self {
            Piece::Seg {
                x0,
                y0,
                dx,
                dy,
                length2,
                na,
                nb,
            } => {
                let t = clip(((a - x0) * dx + (b - y0) * dy) / length2, 0.0, 1.0);
                (x0 + t * dx, y0 + t * dy, na, nb)
            }
            Piece::Arc {
                cx,
                cy,
                r,
                start,
                sweep,
            } => {
                let (s, c, _) = sincos1(arc_at(a - cx, b - cy, start, sweep), bd);
                (cx + r * c, cy + r * s, c, s)
            }
            Piece::Oval { a: long, b: wide } => {
                let (p, q) = on_oval(a, b, long, wide);
                let (n, m) = off_oval(p, q, long, wide);
                (p, q, n, m)
            }
        };
        (hypot2(a - pa, b - pb), pa, pb, ma, mb)
    }
}

/// The angle of an arc's point nearest a point: at the point's own angle, or the nearer end's.
#[inline(always)]
fn arc_at(a: f64, b: f64, start: f64, sweep: f64) -> f64 {
    let angle = atan2_1(b, a);
    let along = modulo(angle - start, 2.0 * PI);
    if along <= sweep {
        angle
    } else if along - sweep < 2.0 * PI - along {
        start + sweep
    } else {
        start
    }
}

impl Shape {
    #[inline]
    fn inside(&self, a: f64, b: f64) -> bool {
        match &self.outline {
            Outline::Disc(r) => hypot2(a, b) <= *r,
            Outline::RoundRect { h1, h2, corners } => {
                if !(a.abs() <= *h1 && b.abs() <= *h2) {
                    return false;
                }
                const SIGNS: [(f64, f64); 4] = [(1.0, 1.0), (-1.0, 1.0), (-1.0, -1.0), (1.0, -1.0)];
                for (r, (s1, s2)) in corners.iter().zip(SIGNS) {
                    if *r > 0.0 && s1 * a > h1 - r && s2 * b > h2 - r {
                        let (cx, cy) = (s1 * (h1 - r), s2 * (h2 - r));
                        if hypot2(a - cx, b - cy) > *r {
                            return false;
                        }
                    }
                }
                true
            }
            Outline::Polygon(corners) => corners
                .iter()
                .all(|&[x0, y0, dx, dy]| dx * (b - y0) - dy * (a - x0) >= 0.0),
            Outline::Letters(ink) => ink.winding(a, b) != 0,
            Outline::Oval(long, wide) => {
                let (x, y) = (a / long, b / wide);
                x * x + y * y <= 1.0
            }
        }
    }

    #[inline]
    fn distance(&self, a: f64, b: f64, bd: &Bounds) -> f64 {
        if let Outline::Letters(ink) = &self.outline {
            return ink.nearest(a, b, bd).0;
        }
        let mut best = f64::INFINITY;
        for piece in &self.pieces {
            best = min(best, piece.distance(a, b, bd));
        }
        best
    }

    #[inline]
    fn sd(&self, a: f64, b: f64, bd: &Bounds) -> f64 {
        if let Outline::Disc(r) = self.outline {
            return hypot2(a, b) - r;
        }
        let d = self.distance(a, b, bd);
        if self.inside(a, b) {
            -d
        } else {
            d
        }
    }

    /// `Shape2D.edge`.
    #[inline]
    fn edge(&self, a: f64, b: f64, bd: &Bounds) -> Edge {
        match &self.outline {
            Outline::Disc(r) => {
                let rho = hypot2(a, b);
                let (na, nb) = if rho > 0.0 {
                    (a / rho, b / rho)
                } else {
                    (1.0, 0.0)
                };
                ((rho - r).abs(), r * na, r * nb, na, nb)
            }
            Outline::Letters(ink) => {
                let (d, k, t) = ink.nearest(a, b, bd);
                if k == usize::MAX {
                    return (d, 0.0, 0.0, 0.0, 0.0);
                }
                let s = &ink.edges[k];
                let (x, y) = at_quad(&s.p, t);
                let (lx, ly) = left_of(&s.p, t);
                (d, x, y, -s.side * lx, -s.side * ly)
            }
            _ => {
                let mut best = (f64::INFINITY, 0.0, 0.0, 0.0, 0.0);
                for piece in &self.pieces {
                    let found = piece.edge(a, b, bd);
                    if found.0 < best.0 {
                        best = found;
                    }
                }
                best
            }
        }
    }

    /// `Shape2D.nearest2d`: the nearest point of the edge and the outward normal there.
    #[inline]
    fn nearest(&self, a: f64, b: f64, bd: &Bounds) -> Edge {
        let (d, qa, qb, mut na, mut nb) = self.edge(a, b, bd);
        let inside = self.inside(a, b);
        if !inside && d > ON {
            let (da, db) = (a - qa, b - qb);
            let length = hypot2(da, db);
            if length > 0.0 {
                (na, nb) = (da / length, db / length);
            }
        }
        (if inside { -d } else { d }, qa, qb, na, nb)
    }
}

// ----------------------------------------------------------------------
// Letters: quadratic pieces
// ----------------------------------------------------------------------
#[inline(always)]
fn at_quad(p: &[f64; 6], t: f64) -> (f64, f64) {
    let u = 1.0 - t;
    (
        u * u * p[0] + 2.0 * u * t * p[2] + t * t * p[4],
        u * u * p[1] + 2.0 * u * t * p[3] + t * t * p[5],
    )
}

/// `letters._left_of`: the unit normal to the left of the way a piece runs.
#[inline(always)]
fn left_of(p: &[f64; 6], t: f64) -> (f64, f64) {
    let mut vx = (1.0 - t) * (p[2] - p[0]) + t * (p[4] - p[2]);
    let mut vy = (1.0 - t) * (p[3] - p[1]) + t * (p[5] - p[3]);
    if vx == 0.0 && vy == 0.0 {
        vx = p[4] - p[0];
        vy = p[5] - p[1];
    }
    let length = hypot2(vx, vy);
    (-vy / length, vx / length)
}

/// `letters._to_quads`: a point's distance to a quadratic piece, and where on it the nearest point is.
#[inline]
fn to_quad(q: &[f64; 6], px: f64, py: f64, bd: &Bounds) -> (f64, f64) {
    let [x0, y0, x1, y1, x2, y2] = *q;
    let (ax, ay) = (x0 - 2.0 * x1 + x2, y0 - 2.0 * y1 + y2);
    let (bx, by) = (x1 - x0, y1 - y0);
    let (dx, dy) = (x0 - px, y0 - py);
    let c3 = ax * ax + ay * ay;
    let c2 = 3.0 * (ax * bx + ay * by);
    let c1 = 2.0 * (bx * bx + by * by) + ax * dx + ay * dy;
    let c0 = bx * dx + by * dy;
    let dist = |t: f64| {
        let u = 1.0 - t;
        let qx = u * u * x0 + 2.0 * u * t * x1 + t * t * x2;
        let qy = u * u * y0 + 2.0 * u * t * y1 + t * t * y2;
        hypot2(qx - px, qy - py)
    };
    let straight = c3 == 0.0;
    let mut roots = [0.0f64; 3];
    if straight {
        let line = if c1 != 0.0 { -c0 / c1 } else { 0.0 };
        roots = [line; 3];
    } else {
        let (a, b, c) = (c2 / c3, c1 / c3, c0 / c3);
        let p = b - a * a / 3.0;
        let q = 2.0 * (a * a * a) / 27.0 - a * b / 3.0 + c;
        let half = q / 2.0;
        let third = p / 3.0;
        let disc = half * half + third * third * third;
        let shift = -a / 3.0;
        if disc > 0.0 {
            let root = max(disc, 0.0).sqrt();
            let one = cbrt1(-q / 2.0 + root) + cbrt1(-q / 2.0 - root) + shift;
            roots = [one; 3];
        } else {
            let m = 2.0 * max(-p / 3.0, 0.0).sqrt();
            let inner = if p < 0.0 { 3.0 * q / (p * m) } else { 0.0 };
            let angle = acos1(clip(inner, -1.0, 1.0)) / 3.0;
            for (k, root) in roots.iter_mut().enumerate() {
                *root = m * sincos1(angle - 2.0 * PI * k as f64 / 3.0, bd).1 + shift;
            }
        }
    }
    let (d0, d1) = (dist(0.0), dist(1.0));
    let mut found = (min(d0, d1), if d1 < d0 { 1.0 } else { 0.0 });
    for root in roots {
        let mut t = if root.is_nan() {
            0.0
        } else {
            clip(root, 0.0, 1.0)
        };
        for _ in 0..2 {
            let g = ((c3 * t + c2) * t + c1) * t + c0;
            let dg = (3.0 * c3 * t + 2.0 * c2) * t + c1;
            t = clip(if dg != 0.0 { t - g / dg } else { t }, 0.0, 1.0);
        }
        let d = dist(t);
        if d < found.0 {
            found = (d, t);
        }
    }
    found
}

impl Ink {
    /// `Ink.winding`.
    #[inline]
    fn winding(&self, x: f64, y: f64) -> i64 {
        let mut found = 0i64;
        for part in &self.parts {
            if !(y >= part.lo && y < part.hi) {
                continue;
            }
            let c = part.p[1] - y;
            let (aa, bb) = (part.a, part.b);
            let mut t = if part.flat {
                -c / bb
            } else {
                let disc = max(bb * bb - 4.0 * aa * c, 0.0).sqrt();
                let q = -0.5 * (bb + if bb >= 0.0 { disc } else { -disc });
                let r1 = q / aa;
                let r2 = if q != 0.0 { c / q } else { 0.0 };
                if (-1e-12..=1.0 + 1e-12).contains(&r1) {
                    r1
                } else {
                    r2
                }
            };
            t = clip(t, 0.0, 1.0);
            let u = 1.0 - t;
            let at_x = u * u * part.p[0] + 2.0 * u * t * part.p[2] + t * t * part.p[4];
            if at_x > x {
                found += if part.up { 1 } else { -1 };
            }
        }
        found
    }

    /// The nearest stretch of the edge: its distance, which, and where on it (`Ink._nearest_of`: the first of those as
    /// near, in their order). Only stretches whose box is as near as the best so far are measured.
    #[inline]
    fn nearest(&self, x: f64, y: f64, bd: &Bounds) -> (f64, usize, f64) {
        let mut best = (f64::INFINITY, usize::MAX, 0.0);
        // The stretch whose box is nearest first: what it leaves near is little.
        let gap2 = |s: &Stretch| {
            let gx = max(max(s.hull[0] - x, x - s.hull[2]), 0.0);
            let gy = max(max(s.hull[1] - y, y - s.hull[3]), 0.0);
            gx * gx + gy * gy
        };
        let mut start = 0usize;
        let mut least = f64::INFINITY;
        for (k, s) in self.edges.iter().enumerate() {
            let g = gap2(s);
            if g < least {
                (least, start) = (g, k);
            }
        }
        if self.edges.is_empty() {
            return best;
        }
        let (d, t) = to_quad(&self.edges[start].p, x, y, bd);
        best = (d, start, t);
        // A little wider than the best, so rounding leaves out none as near.
        let mut reach = (best.0 * (1.0 + 1e-12) + 1e-12) * (best.0 * (1.0 + 1e-12) + 1e-12);
        for (k, s) in self.edges.iter().enumerate() {
            if k == start || gap2(s) > reach {
                continue;
            }
            let (d, t) = to_quad(&s.p, x, y, bd);
            if d < best.0 || (d == best.0 && k < best.1) {
                best = (d, k, t);
                reach = (d * (1.0 + 1e-12) + 1e-12) * (d * (1.0 + 1e-12) + 1e-12);
            }
        }
        best
    }
}

// ----------------------------------------------------------------------
// Solids
// ----------------------------------------------------------------------
enum Solid {
    Prism {
        frame: Frame,
        shape: Shape,
        t0: f64,
        t1: f64,
        letters: bool,
    },
    /// A frustum (its section a polygon across the axis), or a convex outline turned round its axis (its sides on the
    /// axis left out): the outline of (distance from the axis, height).
    Turned {
        frame: Frame,
        section: Shape,
        revolved: bool,
        /// The heights at which it comes to a point on its axis.
        apexes: Vec<f64>,
        /// A frustum's heights and radii: t0, t1, r0, r1.
        ends: [f64; 4],
    },
    Ball {
        centre: V3,
        r: f64,
    },
    Torus {
        frame: Frame,
        big: f64,
        r: f64,
        pole: f64,
    },
    Round {
        frame: Frame,
        r: f64,
    },
    Halfspace {
        point: V3,
        normal: V3,
    },
    Complement(Box<Solid>),
    /// All within `r` of an ellipse in the frame's (a, b) plane (`ovals.Pipe`), and a ball about it.
    Pipe {
        frame: Frame,
        a: f64,
        b: f64,
        r: f64,
        middle: V3,
        reach: f64,
    },
}

/// `ovals.Pipe._from_middle`, less the ellipse's point: the way from there to a point, and how far.
#[inline]
fn from_middle(frame: &Frame, a: f64, b: f64, p: &V3) -> (f64, f64, f64, f64) {
    let (x, y, z) = frame.local(p);
    let (px, py) = on_oval(x, y, a, b);
    let (dx, dy) = (x - px, y - py);
    (dx, dy, z, hypot2(hypot2(dx, dy), z))
}

/// (distance from the axis, height along it, the way out from it) at a point.
#[inline(always)]
fn polar(frame: &Frame, p: &V3) -> (f64, f64, f64, f64) {
    let (a, b, c) = frame.local(p);
    let rho = hypot2(a, b);
    if rho > 0.0 {
        (rho, c, a / rho, b / rho)
    } else {
        (rho, c, 1.0, 0.0)
    }
}

#[inline(always)]
fn over(n: V3, length: f64) -> V3 {
    [n[0] / length, n[1] / length, n[2] / length]
}

impl Solid {
    /// `signed_distance`.
    #[inline]
    fn sd(&self, p: &V3, bd: &Bounds) -> f64 {
        match self {
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                ..
            } => {
                let (a, b, c) = frame.local(p);
                let d2 = shape.sd(a, b, bd);
                let dz = max(t0 - c, c - t1);
                let inside = min(max(d2, dz), 0.0);
                inside + hypot2(max(d2, 0.0), max(dz, 0.0))
            }
            Solid::Turned { frame, section, .. } => {
                let (a, b, c) = frame.local(p);
                section.sd(hypot2(a, b), c, bd)
            }
            Solid::Ball { centre, r } => norm(&less(p, centre)) - r,
            Solid::Torus {
                frame,
                big,
                r,
                pole,
            } => {
                let (a, b, c) = frame.local(p);
                let rho = hypot2(a, b);
                let dr = rho - big;
                let length = hypot2(dr, c);
                let mut found = length - r;
                if *big != 0.0 && big < r {
                    let ur = if length > 0.0 { dr / length } else { 1.0 };
                    if big + r * ur < 0.0 {
                        let to = hypot2(rho, c.abs() - pole);
                        found = if found < 0.0 { -to } else { to };
                    }
                }
                found
            }
            Solid::Round { frame, r } => {
                let (a, b, _) = frame.local(p);
                hypot2(a, b) - r
            }
            Solid::Halfspace { point, normal } => dot(&less(p, point), normal),
            Solid::Complement(of) => -of.sd(p, bd),
            Solid::Pipe { frame, a, b, r, .. } => from_middle(frame, *a, *b, p).3 - r,
        }
    }

    /// `nearest`'s normal: the outward normal at the surface's nearest point.
    #[inline]
    fn normal(&self, p: &V3, bd: &Bounds) -> V3 {
        match self {
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                ..
            } => {
                let (a, b, c) = frame.local(p);
                let d2 = shape.sd(a, b, bd);
                let dz = max(t0 - c, c - t1);
                let (out_side, out_cap) = (d2 > 0.0, dz > 0.0);
                let side = out_side || (!out_cap && d2 >= dz);
                let n = if out_side && out_cap {
                    let (_, qa, qb, _, _) = shape.nearest(a, b, bd);
                    less(p, &frame.world(qa, qb, clip(c, *t0, *t1)))
                } else if side {
                    let (_, _, _, na, nb) = shape.nearest(a, b, bd);
                    frame.turn(na, nb, 0.0)
                } else if out_cap {
                    frame.turn(0.0, 0.0, if c > (t0 + t1) / 2.0 { 1.0 } else { -1.0 })
                } else {
                    let near = if (c - t0).abs() < (c - t1).abs() {
                        t0
                    } else {
                        t1
                    };
                    frame.turn(0.0, 0.0, if near == t1 { 1.0 } else { -1.0 })
                };
                let length = norm(&n);
                over(n, if length > 0.0 { length } else { 1.0 })
            }
            Solid::Turned { frame, section, .. } => {
                let (rho, c, ca, cb) = polar(frame, p);
                let (_, _, _, nr, nc) = section.nearest(rho, c, bd);
                let n = frame.turn(nr * ca, nr * cb, nc);
                over(n, norm(&n))
            }
            Solid::Ball { centre, .. } => {
                let d = less(p, centre);
                let length = norm(&d);
                if length > 0.0 {
                    over(d, length)
                } else {
                    [0.0, 0.0, 1.0]
                }
            }
            Solid::Torus {
                frame,
                big,
                r,
                pole,
            } => {
                let (rho, c, ca, cb) = polar(frame, p);
                let dr = rho - big;
                let length = hypot2(dr, c);
                let (mut ur, mut uc) = if length > 0.0 {
                    (dr / length, c / length)
                } else {
                    (1.0, 0.0)
                };
                if *big != 0.0 && big < r && big + r * ur < 0.0 {
                    ur = -big / r;
                    uc = (if c >= 0.0 { *pole } else { -pole }) / r;
                }
                frame.turn(ur * ca, ur * cb, uc)
            }
            Solid::Round { frame, .. } => {
                let (a, b, _) = frame.local(p);
                let rho = hypot2(a, b);
                let (ca, cb) = if rho > 0.0 {
                    (a / rho, b / rho)
                } else {
                    (1.0, 0.0)
                };
                frame.turn(ca, cb, 0.0)
            }
            Solid::Halfspace { normal, .. } => *normal,
            Solid::Complement(of) => {
                let n = of.normal(p, bd);
                [-n[0], -n[1], -n[2]]
            }
            Solid::Pipe { frame, a, b, .. } => {
                let (dx, dy, z, away) = from_middle(frame, *a, *b, p);
                if away > 0.0 {
                    frame.turn(dx / away, dy / away, z / away)
                } else {
                    frame.turn(0.0, 0.0, 1.0)
                }
            }
        }
    }
}

// ----------------------------------------------------------------------
// Solids made of solids, and a part's steps
// ----------------------------------------------------------------------
struct Node {
    lo: V3,
    hi: V3,
    of: Of,
}

enum Of {
    Leaf(usize),
    Union(Vec<Node>),
    Inter(Vec<Node>),
    Minus(Box<(Node, Node)>),
}

struct Leaf {
    solid: Solid,
    /// Which solid it is (the Python object's identity): one solid may be in several steps.
    id: i64,
    /// Its box.
    lo: V3,
    hi: V3,
    /// Its place in their order (`Oracle._ranks`): those that end every way, then the endless ones.
    rank: usize,
    /// Whether its surface's own cells cover what lies on it (`Oracle._covers`).
    covers: bool,
}

struct Step {
    node: Node,
    adds: bool,
    /// 0: in both forms of the part; 1: in its inner form; 2: in its outer.
    form: i64,
    /// Its leaves, first to last, in the part's list of them.
    leaves: Vec<usize>,
    /// For each of them the box outside which it changes nothing of the step (`csg.leaves_within`).
    within: Vec<(V3, V3)>,
}

/// A part's steps, in order, and the tree over their boxes (`tree.Tree`, for what a line reaches).
pub struct Part_ {
    steps: Vec<Step>,
    leaves: Vec<Leaf>,
    /// Each leaf's place in their order, by which solid it is.
    ranks: HashMap<i64, usize>,
    tree: Vec<Branch>,
    order: Vec<usize>,
}

/// A node of the tree: its box, its children (none: a leaf), and which steps it holds, in `order`.
struct Branch {
    lo: V3,
    hi: V3,
    left: i64,
    right: i64,
    start: usize,
    count: usize,
}

impl Part_ {
    /// `csg.bound` with `enough` (`_bound_near`): the exact bound within its box's reach, else the distance to its box.
    #[inline]
    fn near(&self, node: &Node, p: &V3, enough: f64, bd: &Bounds) -> f64 {
        let gap = outside2(p, &node.lo, &node.hi).sqrt();
        if gap <= enough {
            self.within(node, p, enough, bd)
        } else {
            gap
        }
    }

    fn within(&self, node: &Node, p: &V3, enough: f64, bd: &Bounds) -> f64 {
        match &node.of {
            Of::Leaf(k) => self.leaves[*k].solid.sd(p, bd),
            Of::Union(parts) => {
                let mut found = self.near(&parts[0], p, enough, bd);
                for part in &parts[1..] {
                    found = min(found, self.near(part, p, enough, bd));
                }
                found
            }
            Of::Inter(parts) => {
                let mut found = self.near(&parts[0], p, enough, bd);
                for part in &parts[1..] {
                    found = max(found, self.near(part, p, enough, bd));
                }
                found
            }
            Of::Minus(two) => max(
                self.near(&two.0, p, enough, bd),
                -self.near(&two.1, p, enough, bd),
            ),
        }
    }

    /// `csg.bound` without: every solid's.
    fn exact(&self, node: &Node, p: &V3, bd: &Bounds) -> f64 {
        match &node.of {
            Of::Leaf(k) => self.leaves[*k].solid.sd(p, bd),
            Of::Union(parts) => {
                let mut found = self.exact(&parts[0], p, bd);
                for part in &parts[1..] {
                    found = min(found, self.exact(part, p, bd));
                }
                found
            }
            Of::Inter(parts) => {
                let mut found = self.exact(&parts[0], p, bd);
                for part in &parts[1..] {
                    found = max(found, self.exact(part, p, bd));
                }
                found
            }
            Of::Minus(two) => max(self.exact(&two.0, p, bd), -self.exact(&two.1, p, bd)),
        }
    }

    #[inline]
    fn bound(&self, node: &Node, p: &V3, enough: f64, bd: &Bounds) -> f64 {
        if enough.is_infinite() {
            self.exact(node, p, bd)
        } else {
            self.near(node, p, enough, bd)
        }
    }

    /// `oracle._fold`: the steps' bounds folded in order, those within `reach` of the point.
    #[inline]
    fn fold(&self, p: &V3, form: i64, reach: f64, enough: f64, bd: &Bounds) -> f64 {
        let mut value = f64::INFINITY;
        for step in &self.steps {
            if step.form != 0 && step.form != form {
                continue;
            }
            if outside2(p, &step.node.lo, &step.node.hi) > reach * reach {
                continue;
            }
            let b = self.bound(&step.node, p, enough, bd);
            value = if step.adds {
                min(value, b)
            } else {
                max(value, -b)
            };
        }
        value
    }
}

// ----------------------------------------------------------------------
// Reading a part
// ----------------------------------------------------------------------
struct Reader<'a> {
    ints: &'a [i64],
    floats: &'a [f64],
    i: usize,
    f: usize,
    bad: bool,
}

impl Reader<'_> {
    fn int(&mut self) -> i64 {
        let found = self.ints.get(self.i).copied();
        self.i += 1;
        found.unwrap_or_else(|| {
            self.bad = true;
            0
        })
    }

    fn count(&mut self) -> usize {
        let n = self.int();
        // (a malformed count is no larger than what is left to read)
        if n < 0 || n as usize > self.ints.len() + self.floats.len() {
            self.bad = true;
            return 0;
        }
        n as usize
    }

    fn float(&mut self) -> f64 {
        let found = self.floats.get(self.f).copied();
        self.f += 1;
        found.unwrap_or_else(|| {
            self.bad = true;
            0.0
        })
    }

    fn some<const N: usize>(&mut self) -> [f64; N] {
        std::array::from_fn(|_| self.float())
    }

    fn frame(&mut self) -> Frame {
        Frame {
            origin: self.some(),
            u: self.some(),
            v: self.some(),
            w: self.some(),
        }
    }

    fn shape(&mut self) -> Shape {
        let outline = match self.int() {
            0 => Outline::Disc(self.float()),
            1 => Outline::RoundRect {
                h1: self.float(),
                h2: self.float(),
                corners: self.some(),
            },
            2 => {
                let n = self.count();
                let corners: Vec<[f64; 2]> = (0..n).map(|_| self.some()).collect();
                Outline::Polygon(
                    (0..n)
                        .map(|k| {
                            let ([x0, y0], [x1, y1]) = (corners[k], corners[(k + 1) % n]);
                            [x0, y0, x1 - x0, y1 - y0]
                        })
                        .collect(),
                )
            }
            3 => {
                let parts = (0..self.count())
                    .map(|_| {
                        let p: [f64; 6] = self.some();
                        let a = p[1] - 2.0 * p[3] + p[5];
                        let b = 2.0 * (p[3] - p[1]);
                        Part {
                            p,
                            up: p[5] > p[1],
                            lo: min(p[1], p[5]),
                            hi: max(p[1], p[5]),
                            a,
                            b,
                            flat: a.abs() <= 1e-12 * (b.abs() + p[1].abs() + 1.0),
                        }
                    })
                    .collect();
                let edges = (0..self.count())
                    .map(|_| Stretch {
                        p: self.some(),
                        side: self.float(),
                        hull: self.some(),
                    })
                    .collect();
                Outline::Letters(Ink { parts, edges })
            }
            4 => Outline::Oval(self.float(), self.float()),
            _ => {
                self.bad = true;
                Outline::Disc(1.0)
            }
        };
        let pieces = (0..self.count())
            .map(|_| match self.int() {
                0 => {
                    let [x0, y0, x1, y1] = self.some();
                    let (dx, dy) = (x1 - x0, y1 - y0);
                    let length2 = dx * dx + dy * dy;
                    let length = length2.sqrt();
                    Piece::Seg {
                        x0,
                        y0,
                        dx,
                        dy,
                        length2,
                        na: dy / length,
                        nb: -dx / length,
                    }
                }
                1 => {
                    let [cx, cy, r, start, sweep] = self.some();
                    Piece::Arc {
                        cx,
                        cy,
                        r,
                        start,
                        sweep,
                    }
                }
                _ => {
                    let [a, b] = self.some();
                    Piece::Oval { a, b }
                }
            })
            .collect();
        Shape { outline, pieces }
    }

    fn solid(&mut self) -> Solid {
        match self.int() {
            0 => {
                let letters = self.int() != 0;
                Solid::Prism {
                    frame: self.frame(),
                    shape: self.shape(),
                    t0: self.float(),
                    t1: self.float(),
                    letters,
                }
            }
            1 => {
                let revolved = self.int() != 0;
                Solid::Turned {
                    frame: self.frame(),
                    section: self.shape(),
                    revolved,
                    apexes: (0..self.count()).map(|_| self.float()).collect(),
                    ends: self.some(),
                }
            }
            2 => Solid::Ball {
                centre: self.some(),
                r: self.float(),
            },
            3 => {
                let frame = self.frame();
                let (big, r) = (self.float(), self.float());
                Solid::Torus {
                    frame,
                    big,
                    r,
                    pole: (r * r - big * big).sqrt(),
                }
            }
            4 => Solid::Round {
                frame: self.frame(),
                r: self.float(),
            },
            5 => Solid::Halfspace {
                point: self.some(),
                normal: self.some(),
            },
            6 => Solid::Complement(Box::new(self.solid())),
            7 => Solid::Pipe {
                frame: self.frame(),
                a: self.float(),
                b: self.float(),
                r: self.float(),
                middle: self.some(),
                reach: self.float(),
            },
            _ => {
                self.bad = true;
                Solid::Ball {
                    centre: [0.0; 3],
                    r: 1.0,
                }
            }
        }
    }

    /// A node, its solids put in `leaves` (each once, by its identity), and which they are in `mine`, each with its box
    /// where it is within `clip`.
    fn node(
        &mut self,
        leaves: &mut Vec<Leaf>,
        mine: &mut Vec<(usize, (V3, V3))>,
        clip: &(V3, V3),
        deep: usize,
    ) -> Node {
        let (lo, hi): (V3, V3) = (self.some(), self.some());
        let clip = (
            std::array::from_fn(|a| max(clip.0[a], lo[a])),
            std::array::from_fn(|a| min(clip.1[a], hi[a])),
        );
        let of = match self.int() {
            _ if deep > 200 => {
                self.bad = true;
                Of::Union(Vec::new())
            }
            0 => {
                let id = self.int();
                let solid = self.solid();
                let at = leaves.iter().position(|l| l.id == id).unwrap_or_else(|| {
                    let ends = lo.iter().chain(&hi).all(|x| x.is_finite());
                    let convex = matches!(
                        solid,
                        Solid::Prism { letters: false, .. }
                            | Solid::Turned {
                                revolved: false,
                                ..
                            }
                            | Solid::Ball { .. }
                    );
                    leaves.push(Leaf {
                        solid,
                        id,
                        lo,
                        hi,
                        rank: 0,
                        covers: ends && convex,
                    });
                    leaves.len() - 1
                });
                mine.push((at, clip));
                Of::Leaf(at)
            }
            kind @ (1 | 2) => {
                let n = self.count();
                self.bad |= n == 0;
                let mut parts = Vec::new();
                for _ in 0..n {
                    if self.bad {
                        break;
                    }
                    parts.push(self.node(leaves, mine, &clip, deep + 1));
                }
                if kind == 1 {
                    Of::Union(parts)
                } else {
                    Of::Inter(parts)
                }
            }
            3 => {
                let whole = self.node(leaves, mine, &clip, deep + 1);
                let taken = self.node(leaves, mine, &clip, deep + 1);
                Of::Minus(Box::new((whole, taken)))
            }
            _ => {
                self.bad = true;
                Of::Union(Vec::new())
            }
        };
        Node { lo, hi, of }
    }
}

guarded! {
/// A part's steps, read from what `forge_checks.compiled` wrote; null where it can't be read.
#[no_mangle]
pub unsafe extern "C" fn fsol_make(
    ints: *const i64,
    ni: usize,
    floats: *const f64,
    nf: usize,
) -> *mut Part_ {
    let mut from = Reader {
        ints: slice::from_raw_parts(ints, ni),
        floats: slice::from_raw_parts(floats, nf),
        i: 0,
        f: 0,
        bad: false,
    };
    let mut leaves = Vec::new();
    let mut steps = Vec::new();
    for _ in 0..from.count() {
        let (adds, form) = (from.int() != 0, from.int());
        let mut mine = Vec::new();
        let all = ([f64::NEG_INFINITY; 3], [f64::INFINITY; 3]);
        let node = from.node(&mut leaves, &mut mine, &all, 0);
        if from.bad {
            return std::ptr::null_mut();
        }
        steps.push(Step {
            node,
            adds,
            form,
            leaves: mine.iter().map(|&(l, _)| l).collect(),
            within: mine.into_iter().map(|(_, clip)| clip).collect(),
        });
    }
    let tree: Vec<Branch> = (0..from.count())
        .map(|_| Branch {
            lo: from.some(),
            hi: from.some(),
            left: from.int(),
            right: from.int(),
            start: from.count(),
            count: from.count(),
        })
        .collect();
    let order: Vec<usize> = (0..from.count()).map(|_| from.count()).collect();
    let within = |k: i64| k < tree.len() as i64;
    let sound = tree.iter().all(|b| {
        within(b.left)
            && within(b.right)
            && (b.left < 0) == (b.right < 0)
            && b.start + b.count <= order.len()
    }) && order.iter().all(|&k| k < steps.len());
    if from.bad || !sound || from.i != ni || from.f != nf {
        return std::ptr::null_mut();
    }
    let ends = |l: &Leaf| l.lo.iter().chain(&l.hi).all(|x| x.is_finite());
    let many = leaves.iter().filter(|l| ends(l)).count();
    let (mut bounded, mut endless) = (0, many);
    for leaf in &mut leaves {
        let next = if ends(leaf) {
            &mut bounded
        } else {
            &mut endless
        };
        leaf.rank = *next;
        *next += 1;
    }
    let ranks = leaves.iter().map(|l| (l.id, l.rank)).collect();
    Box::into_raw(Box::new(Part_ {
        steps,
        leaves,
        ranks,
        tree,
        order,
    }))
}
}

guarded! {
#[no_mangle]
pub unsafe extern "C" fn fsol_free(part: *mut Part_) {
    if !part.is_null() {
        drop(Box::from_raw(part));
    }
}
}

#[inline(always)]
unsafe fn points<'a>(p: *const f64, n: usize) -> &'a [V3] {
    slice::from_raw_parts(p.cast::<V3>(), n)
}

// ----------------------------------------------------------------------
// What is asked of a part
// ----------------------------------------------------------------------
guarded! {
/// `csg.bound` of the k-th step's solid at each point.
#[no_mangle]
pub unsafe extern "C" fn fsol_bound(
    part: *const Part_,
    k: usize,
    p: *const f64,
    n: usize,
    enough: f64,
    out: *mut f64,
) {
    let (part, p) = (&*part, points(p, n));
    let node = &part.steps[k].node;
    let out = slice::from_raw_parts_mut(out, n);
    shared(n, [out], |first, [out]| {
        let bd = bounds();
        for (o, p) in out.iter_mut().zip(&p[first..]) {
            *o = part.bound(node, p, enough, &bd);
        }
    });
}
}

guarded! {
/// `oracle._fold` at each point: `form` 1 the inner, 2 the outer; `reach` each point's.
#[no_mangle]
pub unsafe extern "C" fn fsol_fold(
    part: *const Part_,
    p: *const f64,
    n: usize,
    form: i64,
    reach: *const f64,
    enough: f64,
    out: *mut f64,
) {
    let (part, p) = (&*part, points(p, n));
    let reach = slice::from_raw_parts(reach, n);
    let out = slice::from_raw_parts_mut(out, n);
    shared(n, [out], |first, [out]| {
        let bd = bounds();
        for ((o, p), &r) in out.iter_mut().zip(&p[first..]).zip(&reach[first..]) {
            *o = part.fold(p, form, r, enough, &bd);
        }
    });
}
}

guarded! {
/// Each point's side of the part's inner form and of its outer (`Oracle._replay`): 1 in, -1 out, 0 on it, 2 not known
/// (a cone's point), 3 where the Python must say (on a letter's edge).
#[no_mangle]
pub unsafe extern "C" fn fsol_sides(
    part: *const Part_,
    p: *const f64,
    n: usize,
    inner: *mut i8,
    outer: *mut i8,
) {
    let (part, p) = (&*part, points(p, n));
    let inner = slice::from_raw_parts_mut(inner, n);
    let outer = slice::from_raw_parts_mut(outer, n);
    shared(n, [inner, outer], |first, [inner, outer]| {
        let bd = bounds();
        for (k, (i, o)) in inner.iter_mut().zip(outer.iter_mut()).enumerate() {
            [*i, *o] = part.sides(&p[first + k], &bd);
        }
    });
}
}

impl Part_ {
    /// A point's side of the inner form, and of the outer.
    #[inline]
    fn sides(&self, p: &V3, bd: &Bounds) -> [i8; 2] {
        // (inner form, outer form)
        let (mut held, mut unsure) = ([false; 2], [false; 2]);
        for step in &self.steps {
            if outside2(p, &step.node.lo, &step.node.hi) > REACH2 {
                continue;
            }
            let d = self.near(&step.node, p, ON, bd);
            let (inside, near) = (d < -ON, d.abs() <= ON);
            for form in 0..2usize {
                if step.form != 0 && step.form != form as i64 + 1 {
                    continue;
                }
                if step.adds {
                    held[form] |= inside;
                } else {
                    held[form] &= !inside;
                }
                unsure[form] |= near;
            }
        }
        let mut models = None;
        [0usize, 1].map(|form| {
            if unsure[form] {
                let folded = self.fold(p, form as i64 + 1, 2.0 * ON, ON, bd);
                if folded.abs() > ON {
                    if folded < 0.0 {
                        1
                    } else {
                        -1
                    }
                } else {
                    let models = models.get_or_insert_with(|| self.models(p, bd));
                    self.settled(models, form as i64 + 1)
                }
            } else if held[form] {
                1
            } else {
                -1
            }
        })
    }
}

// ----------------------------------------------------------------------
// The surface's pieces, and their cells (oracle._settle_cells)
// ----------------------------------------------------------------------
enum Patch {
    Flat {
        origin: V3,
        e1: V3,
        e2: V3,
        normal: V3,
        lo: [f64; 2],
        shape: Shape,
    },
    Round {
        centre: V3,
        e1: V3,
        e2: V3,
        w: V3,
        r: f64,
        start: f64,
        t0: f64,
        sign: f64,
    },
    Cone {
        origin: V3,
        e1: V3,
        e2: V3,
        w: V3,
        r0: f64,
        r1: f64,
        t0: f64,
        t1: f64,
        slant: f64,
    },
    Ball {
        centre: V3,
        e1: V3,
        e2: V3,
        w: V3,
        r: f64,
    },
    Torus {
        centre: V3,
        e1: V3,
        e2: V3,
        w: V3,
        big: f64,
        r: f64,
        phi0: f64,
    },
    Wall {
        frame: Frame,
        q: [f64; 6],
        side: f64,
        t0: f64,
        speed: f64,
    },
    Flipped {
        of: Box<Patch>,
        within: Option<(V3, V3)>,
    },
    /// An ellipse's side (`ovals.OvalPatch`).
    Oval {
        frame: Frame,
        a: f64,
        b: f64,
        t0: f64,
    },
    /// A pipe's surface (`ovals.PipePatch`).
    Pipe {
        frame: Frame,
        a: f64,
        b: f64,
        r: f64,
        speed: f64,
        bow: [f64; 2],
    },
}

#[inline(always)]
fn sum3(o: &V3, a: f64, x: &V3, b: f64, y: &V3) -> V3 {
    let one = |k: usize| o[k] + a * x[k] + b * y[k];
    [one(0), one(1), one(2)]
}

#[inline(always)]
fn sum2(a: f64, x: &V3, b: f64, y: &V3) -> V3 {
    let one = |k: usize| a * x[k] + b * y[k];
    [one(0), one(1), one(2)]
}

impl Patch {
    /// `Patch.at`: the point at (u, v), the outward normal there, and whether it is on the patch.
    #[inline]
    fn at(&self, u: f64, v: f64, bd: &Bounds) -> (V3, V3, bool) {
        match self {
            Patch::Flat {
                origin,
                e1,
                e2,
                normal,
                lo,
                shape,
            } => {
                let (a, b) = (u + lo[0], v + lo[1]);
                (sum3(origin, a, e1, b, e2), *normal, shape.inside(a, b))
            }
            Patch::Round {
                centre,
                e1,
                e2,
                w,
                r,
                start,
                t0,
                sign,
            } => {
                let (s, c, _) = sincos1(start + u / r, bd);
                let radial = sum2(c, e1, s, e2);
                let p = sum3(centre, *r, &radial, t0 + v, w);
                (
                    p,
                    [sign * radial[0], sign * radial[1], sign * radial[2]],
                    true,
                )
            }
            Patch::Cone {
                origin,
                e1,
                e2,
                w,
                r0,
                r1,
                t0,
                t1,
                slant,
            } => {
                let s = u / slant;
                let (rho, t) = (r0 + (r1 - r0) * s, t0 + (t1 - t0) * s);
                let (sn, c, _) = sincos1(v / max(*r0, *r1), bd);
                let radial = sum2(c, e1, sn, e2);
                let (nr, nc) = ((t1 - t0) / slant, -(r1 - r0) / slant);
                (
                    sum3(origin, rho, &radial, t, w),
                    sum2(nr, &radial, nc, w),
                    true,
                )
            }
            Patch::Ball {
                centre,
                e1,
                e2,
                w,
                r,
            } => {
                let (sp, cp, _) = sincos1(u / r, bd);
                let (st, ct, _) = sincos1(v / r, bd);
                let one = |k: usize| (sp * ct) * e1[k] + (sp * st) * e2[k] + cp * w[k];
                let n = [one(0), one(1), one(2)];
                let p = [
                    centre[0] + r * n[0],
                    centre[1] + r * n[1],
                    centre[2] + r * n[2],
                ];
                (p, n, true)
            }
            Patch::Torus {
                centre,
                e1,
                e2,
                w,
                big,
                r,
                phi0,
            } => {
                let (st, ct, _) = sincos1(u / (big + r), bd);
                let (sp, cp, _) = sincos1(phi0 + v / r, bd);
                let radial = sum2(ct, e1, st, e2);
                let n = sum2(cp, &radial, sp, w);
                (sum3(centre, *big, &radial, *r, &n), n, true)
            }
            Patch::Wall {
                frame,
                q,
                side,
                t0,
                speed,
            } => {
                let t = clip(u / speed, 0.0, 1.0);
                let s = 1.0 - t;
                let a = s * s * q[0] + 2.0 * s * t * q[2] + t * t * q[4];
                let b = s * s * q[1] + 2.0 * s * t * q[3] + t * t * q[5];
                let (lx, ly) = left_of(q, t);
                (
                    frame.world(a, b, t0 + v),
                    frame.turn(-side * lx, -side * ly, 0.0),
                    true,
                )
            }
            Patch::Flipped { of, .. } => {
                let (p, n, valid) = of.at(u, v, bd);
                (p, [-n[0], -n[1], -n[2]], valid)
            }
            Patch::Oval { frame, a, b, t0 } => {
                let (s, c, _) = sincos1(u / a, bd);
                let (p, q) = (a * c, b * s);
                let (n, m) = off_oval(p, q, *a, *b);
                (frame.world(p, q, t0 + v), frame.turn(n, m, 0.0), true)
            }
            Patch::Pipe {
                frame,
                a,
                b,
                r,
                speed,
                ..
            } => {
                let (s, c, _) = sincos1(u / speed, bd);
                let (p, q) = (a * c, b * s);
                let (n, m) = off_oval(p, q, *a, *b);
                let (out, up, _) = sincos1(v / r, bd);
                let (n, m) = (out * n, out * m);
                (
                    frame.world(p + r * n, q + r * m, r * up),
                    frame.turn(n, m, up),
                    true,
                )
            }
        }
    }

    /// `Patch.inside`: whether the disc of the parameters round (u, v) is all on the patch (1), off it (-1), or both (0).
    #[inline]
    fn inside(&self, u: f64, v: f64, reach: f64, bd: &Bounds) -> i8 {
        match self {
            Patch::Flat { lo, shape, .. } => {
                let d = shape.sd(u + lo[0], v + lo[1], bd);
                if d <= -reach {
                    1
                } else if d >= reach {
                    -1
                } else {
                    0
                }
            }
            Patch::Flipped { of, within } => {
                let found = of.inside(u, v, reach, bd);
                let Some((lo, hi)) = within else {
                    return found;
                };
                let p = of.at(u, v, bd).0;
                let (mut out, mut room) = (f64::NEG_INFINITY, f64::INFINITY);
                for k in 0..3 {
                    out = max(out, max(lo[k] - p[k], p[k] - hi[k]));
                    room = min(room, min(p[k] - lo[k], hi[k] - p[k]));
                }
                if out > reach {
                    -1
                } else if room >= reach {
                    found
                } else {
                    found.min(0)
                }
            }
            _ => 1,
        }
    }

    /// `oracle._bend`: how far a cell strays from the flat cell through its middle, and from the flat pieces between
    /// its corners (NaN where that isn't bounded).
    #[inline]
    fn bend(&self, su: f64, sv: f64) -> [f64; 2] {
        match self {
            Patch::Flat { .. } => [0.0; 2],
            Patch::Round { r, .. } => {
                let sag = su * su / (8.0 * r);
                [sag, sag]
            }
            Patch::Cone { r0, r1, t0, t1, .. } => {
                let sag = sv * sv / (8.0 * max(*r0, *r1));
                [if t0 == t1 { 0.0 } else { sag }, sag]
            }
            Patch::Torus { big, r, .. } => {
                let outer = big + r;
                let bow = su * su / (8.0 * outer) + su * sv / (4.0 * outer) + sv * sv / (8.0 * r);
                [bow, bow]
            }
            Patch::Ball { r, .. } => {
                let bow = (su + sv) * (su + sv) / (8.0 * r);
                [bow, bow]
            }
            Patch::Wall { .. } => [f64::NAN; 2],
            Patch::Flipped { of, .. } => of.bend(su, sv),
            Patch::Oval { a, .. } => {
                let sag = su * su / (8.0 * a);
                [sag, sag]
            }
            Patch::Pipe {
                r,
                bow: [along, across],
                ..
            } => {
                let bow = su * su * along / 8.0 + su * sv * across / 4.0 + sv * sv / (8.0 * r);
                [bow, bow]
            }
        }
    }
}

impl Reader<'_> {
    fn patch(&mut self, deep: usize) -> Patch {
        match self.int() {
            0 => Patch::Flat {
                origin: self.some(),
                e1: self.some(),
                e2: self.some(),
                normal: self.some(),
                lo: self.some(),
                shape: self.shape(),
            },
            1 => Patch::Round {
                centre: self.some(),
                e1: self.some(),
                e2: self.some(),
                w: self.some(),
                r: self.float(),
                start: self.float(),
                t0: self.float(),
                sign: self.float(),
            },
            2 => Patch::Cone {
                origin: self.some(),
                e1: self.some(),
                e2: self.some(),
                w: self.some(),
                r0: self.float(),
                r1: self.float(),
                t0: self.float(),
                t1: self.float(),
                slant: self.float(),
            },
            3 => Patch::Ball {
                centre: self.some(),
                e1: self.some(),
                e2: self.some(),
                w: self.some(),
                r: self.float(),
            },
            4 => Patch::Torus {
                centre: self.some(),
                e1: self.some(),
                e2: self.some(),
                w: self.some(),
                big: self.float(),
                r: self.float(),
                phi0: self.float(),
            },
            5 => Patch::Wall {
                frame: self.frame(),
                q: self.some(),
                side: self.float(),
                t0: self.float(),
                speed: self.float(),
            },
            6 if deep < 8 => {
                let boxed = self.int() != 0;
                let within = boxed.then(|| (self.some(), self.some()));
                Patch::Flipped {
                    of: Box::new(self.patch(deep + 1)),
                    within,
                }
            }
            7 => Patch::Oval {
                frame: self.frame(),
                a: self.float(),
                b: self.float(),
                t0: self.float(),
            },
            8 => Patch::Pipe {
                frame: self.frame(),
                a: self.float(),
                b: self.float(),
                r: self.float(),
                speed: self.float(),
                bow: self.some(),
            },
            _ => {
                self.bad = true;
                Patch::Ball {
                    centre: [0.0; 3],
                    e1: [0.0; 3],
                    e2: [0.0; 3],
                    w: [0.0; 3],
                    r: 1.0,
                }
            }
        }
    }
}

guarded! {
/// The pieces of a part's surface, read from what `forge_checks.compiled` wrote; null where they can't be read.
#[no_mangle]
pub unsafe extern "C" fn fsol_patches(
    ints: *const i64,
    ni: usize,
    floats: *const f64,
    nf: usize,
) -> *mut Vec<Patch_> {
    let mut from = Reader {
        ints: slice::from_raw_parts(ints, ni),
        floats: slice::from_raw_parts(floats, nf),
        i: 0,
        f: 0,
        bad: false,
    };
    let mut found = Vec::new();
    for _ in 0..from.count() {
        found.push(Patch_(from.patch(0)));
        if from.bad {
            return std::ptr::null_mut();
        }
    }
    if from.bad || from.i != ni || from.f != nf {
        return std::ptr::null_mut();
    }
    Box::into_raw(Box::new(found))
}
}

/// One piece (opaque to the caller).
pub struct Patch_(Patch);

guarded! {
#[no_mangle]
pub unsafe extern "C" fn fsol_patches_free(patches: *mut Vec<Patch_>) {
    if !patches.is_null() {
        drop(Box::from_raw(patches));
    }
}
}

guarded! {
/// Whether each cell is on its piece: `Patch.inside` of the `which`-th at its middle, by half its diagonal (`reach`,
/// written too).
#[no_mangle]
pub unsafe extern "C" fn fsol_cells_on(
    patches: *const Vec<Patch_>,
    which: *const i64,
    u: *const f64,
    v: *const f64,
    size_u: *const f64,
    size_v: *const f64,
    n: usize,
    reach: *mut f64,
    out: *mut i8,
) {
    let (patches, bd) = (&*patches, bounds());
    let which = slice::from_raw_parts(which, n);
    let (u, v) = (slice::from_raw_parts(u, n), slice::from_raw_parts(v, n));
    let su = slice::from_raw_parts(size_u, n);
    let sv = slice::from_raw_parts(size_v, n);
    let reach = slice::from_raw_parts_mut(reach, n);
    let out = slice::from_raw_parts_mut(out, n);
    for k in 0..n {
        reach[k] = hypot2(su[k], sv[k]) / 2.0;
        out[k] = patches[which[k] as usize]
            .0
            .inside(u[k], v[k], reach[k], &bd);
    }
}
}

guarded! {
/// Each cell's middle: its point, outward normal and whether it is on its piece; its four corners; and its bend.
#[no_mangle]
pub unsafe extern "C" fn fsol_cells_at(
    patches: *const Vec<Patch_>,
    which: *const i64,
    u: *const f64,
    v: *const f64,
    size_u: *const f64,
    size_v: *const f64,
    n: usize,
    at: *mut f64,
    normals: *mut f64,
    valid: *mut u8,
    corners: *mut f64,
    bend: *mut f64,
) {
    let (patches, bd) = (&*patches, bounds());
    let which = slice::from_raw_parts(which, n);
    let (u, v) = (slice::from_raw_parts(u, n), slice::from_raw_parts(v, n));
    let su = slice::from_raw_parts(size_u, n);
    let sv = slice::from_raw_parts(size_v, n);
    let at = slice::from_raw_parts_mut(at.cast::<V3>(), n);
    let normals = slice::from_raw_parts_mut(normals.cast::<V3>(), n);
    let valid = slice::from_raw_parts_mut(valid, n);
    let corners = slice::from_raw_parts_mut(corners.cast::<[V3; 4]>(), n);
    let bend = slice::from_raw_parts_mut(bend.cast::<[f64; 2]>(), n);
    for k in 0..n {
        let patch = &patches[which[k] as usize].0;
        let (p, m, on) = patch.at(u[k], v[k], &bd);
        (at[k], normals[k], valid[k]) = (p, m, u8::from(on));
        let (hu, hv) = (su[k] / 2.0, sv[k] / 2.0);
        corners[k] = [
            patch.at(u[k] - hu, v[k] - hv, &bd).0,
            patch.at(u[k] + hu, v[k] - hv, &bd).0,
            patch.at(u[k] + hu, v[k] + hv, &bd).0,
            patch.at(u[k] - hu, v[k] + hv, &bd).0,
        ];
        bend[k] = patch.bend(su[k], sv[k]);
    }
}
}

/// A cell of the surface: its middle, corners, outward normal, how far it reaches from its middle, and its bend.
struct Cell<'a> {
    centre: &'a V3,
    corners: &'a [V3; 4],
    normal: &'a V3,
    reach: f64,
    bend: [f64; 2],
}

impl Solid {
    /// `oracle._apart`: whether the solid's surface surely misses the cell.
    #[inline]
    fn apart(&self, cell: &Cell, bd: &Bounds) -> bool {
        match self {
            Solid::Turned {
                frame,
                section,
                revolved: true,
                ..
            } => apart_revolved(
                frame,
                &|r, z| section.sd(r, z, bd),
                &|r, z| {
                    let (_, _, _, g_r, g_z) = section.nearest(r, z, bd);
                    (g_r, g_z)
                },
                cell,
            ),
            // A disc's, what of it is this side of the axis.
            Solid::Torus {
                frame,
                big,
                r: tube,
                ..
            } => apart_revolved(
                frame,
                &|r, z| hypot2(r - big, z) - tube,
                &|r, z| {
                    let length = hypot2(r - big, z);
                    let some = if length > 0.0 { length } else { 1.0 };
                    (if length > 0.0 { (r - big) / some } else { 1.0 }, z / some)
                },
                cell,
            ),
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                letters: true,
            } => {
                let (a, b, c) = frame.local(cell.centre);
                let across = shape.sd(a, b, bd);
                if across > cell.reach + ON {
                    return true;
                }
                if !(across < -cell.reach - ON) {
                    return false;
                }
                let (mut low, mut high) = (c, c);
                for q in cell.corners {
                    let h = frame.local(q).2;
                    (low, high) = (min(low, h), max(high, h));
                }
                [t0, t1]
                    .iter()
                    .all(|&&t| low - t - cell.bend[1] > ON || high - t + cell.bend[1] < -ON)
            }
            Solid::Complement(_) => false,
            // `ovals.Pipe.apart`.
            Solid::Pipe { a, b, r, .. } => {
                let (gap, reach) = (self.sd(cell.centre, bd), cell.reach);
                let along = flattened(&self.normal(cell.centre, bd), cell.normal);
                let room = 1.0 / (a / (b * b)) - (max(gap, 0.0) + r + reach);
                let curve = if room > 0.0 {
                    1.0 / room
                } else {
                    f64::INFINITY
                };
                let least = gap - norm(&along) * reach - cell.bend[0] - curve * reach * reach / 2.0;
                gap > ON && least > ON || gap + reach < -ON
            }
            _ => {
                let g = self.sd(cell.centre, bd);
                if g > ON {
                    let slope = self.normal(cell.centre, bd);
                    let along = flattened(&slope, cell.normal);
                    g - norm(&along) * cell.reach - cell.bend[0] > ON
                } else {
                    let mut deepest = f64::NEG_INFINITY;
                    for q in cell.corners {
                        deepest = max(deepest, self.sd(q, bd));
                    }
                    deepest + cell.bend[1] < -ON && g + cell.bend[1] < -ON
                }
            }
        }
    }
}

/// A way less its part along a unit normal.
#[inline(always)]
fn flattened(way: &V3, normal: &V3) -> V3 {
    let d = dot(way, normal);
    [
        way[0] - d * normal[0],
        way[1] - d * normal[1],
        way[2] - d * normal[2],
    ]
}

/// `oracle._apart_revolved`: `sd` the outline's signed distance, `slope` its gradient.
#[inline]
fn apart_revolved(
    frame: &Frame,
    sd: &dyn Fn(f64, f64) -> f64,
    slope: &dyn Fn(f64, f64) -> (f64, f64),
    cell: &Cell,
) -> bool {
    let (rho, z, ca, cb) = polar(frame, cell.centre);
    let g = sd(rho, z);
    let (reach, bend) = (cell.reach, cell.bend[0]);
    if g > ON {
        let (g_r, g_z) = slope(rho, z);
        let out = frame.turn(ca, cb, 0.0);
        let gradient = sum2(g_r, &out, g_z, &frame.w);
        let along = flattened(&gradient, cell.normal);
        let curl = if g_r < 0.0 {
            if rho > reach {
                reach * reach / (2.0 * (rho - reach))
            } else {
                f64::INFINITY
            }
        } else {
            0.0
        };
        return g - norm(&along) * reach - bend + g_r * curl > ON;
    }
    if !(g < -ON) {
        return false;
    }
    let up = flattened(&frame.w, cell.normal);
    let rise = norm(&up) * reach + bend;
    let mut deepest = f64::NEG_INFINITY;
    for r in [max(rho - reach, 0.0), rho + reach] {
        for dz in [-rise, rise] {
            deepest = max(deepest, sd(r, z + dz));
        }
    }
    deepest < -ON
}

guarded! {
/// `oracle._near_other`: whether another solid's surface than its own (`owners`) comes within reach of each cell, other
/// than lying on it all over (1), and whether it lies on one covered already (2). `out` holds 1 for each cell asked only
/// the second.
#[no_mangle]
pub unsafe extern "C" fn fsol_near_other(
    part: *const Part_,
    centres: *const f64,
    corners: *const f64,
    normals: *const f64,
    reach: *const f64,
    owners: *const i64,
    bend: *const f64,
    n: usize,
    out: *mut i8,
) {
    let part = &*part;
    let (centres, normals) = (points(centres, n), points(normals, n));
    let corners = slice::from_raw_parts(corners.cast::<[V3; 4]>(), n);
    let reach = slice::from_raw_parts(reach, n);
    let owners = slice::from_raw_parts(owners, n);
    let bend = slice::from_raw_parts(bend.cast::<[f64; 2]>(), n);
    let out = slice::from_raw_parts_mut(out, n);
    shared(n, [out], |first, [out]| {
        let bd = bounds();
        for (at, o) in out.iter_mut().enumerate() {
            let k = first + at;
            let cell = Cell {
                centre: &centres[k],
                corners: &corners[k],
                normal: &normals[k],
                reach: reach[k],
                bend: bend[k],
            };
            *o = near_other(part, &cell, owners[k], *o != 0, &bd);
        }
    });
}
}

#[inline]
fn near_other(part: &Part_, cell: &Cell, owner: i64, by: bool, bd: &Bounds) -> i8 {
    let known = cell.bend[0].is_finite() && cell.bend[1].is_finite();
    let own = part.ranks.get(&owner).copied().unwrap_or(part.leaves.len());
    let mut near = by;
    if near && own == 0 {
        return 1;
    }
    for step in &part.steps {
        if outside2(cell.centre, &step.node.lo, &step.node.hi) > cell.reach * cell.reach {
            continue;
        }
        for &k in &step.leaves {
            let leaf = &part.leaves[k];
            let covers = leaf.covers && leaf.rank < own;
            if leaf.id == owner
                || (near && !covers)
                || outside2(cell.centre, &leaf.lo, &leaf.hi)
                    > cell.reach * cell.reach * (1.0 + 1e-9)
            {
                continue;
            }
            let d = leaf.solid.sd(cell.centre, bd);
            if !(d.abs() <= if near { ON } else { cell.reach }) {
                continue;
            }
            let plain = match &leaf.solid {
                Solid::Complement(of) => of,
                other => other,
            };
            if known && plain.apart(cell, bd) {
                continue;
            }
            if d.abs() <= ON && lies_on(&leaf.solid, plain, cell, bd) {
                if covers {
                    return 2;
                }
                continue;
            }
            near = true;
        }
    }
    i8::from(near)
}

/// Whether a surface the cell's middle is on lies on the whole cell.
#[inline]
fn lies_on(leaf: &Solid, plain: &Solid, cell: &Cell, bd: &Bounds) -> bool {
    if !cell.corners.iter().all(|q| leaf.sd(q, bd).abs() <= ON) {
        return false;
    }
    if !(dot(&leaf.normal(cell.centre, bd), cell.normal).abs() >= 1.0 - 1e-9) {
        return false;
    }
    if let Solid::Prism {
        frame,
        shape,
        letters: true,
        ..
    } = plain
    {
        let (a, b, _) = frame.local(cell.centre);
        return shape.sd(a, b, bd) < -cell.reach;
    }
    true
}

guarded! {
/// Whether the part's surface is at each point, seen from [`OFF`] either side of it along its normal: 1 where it faces
/// along the normal, -1 against it, 0 where it isn't there, 2 where the steps' first-order models must say
/// (`oracle._sides`).
#[no_mangle]
pub unsafe extern "C" fn fsol_faces(
    part: *const Part_,
    p: *const f64,
    normals: *const f64,
    n: usize,
    out: *mut i8,
) {
    let out = slice::from_raw_parts_mut(out, n);
    let part = &*part;
    let (at, normals) = (points(p, n), points(normals, n));
    shared(n, [out], |first, [out]| {
        let bd = bounds();
        for (o, (q, m)) in out
            .iter_mut()
            .zip(at[first..].iter().zip(&normals[first..]))
        {
            let ahead = [q[0] + OFF * m[0], q[1] + OFF * m[1], q[2] + OFF * m[2]];
            let behind = [q[0] - OFF * m[0], q[1] - OFF * m[1], q[2] - OFF * m[2]];
            *o = match (part.side(&ahead, &bd), part.side(&behind, &bd)) {
                (3, _) | (_, 3) => 2,
                (-1, 1) => 1,
                (1, -1) => -1,
                _ => 0,
            };
        }
    });
}
}

impl Part_ {
    /// `Oracle.classify`: in, out, on, or not known (2: between the two forms); 3 where the Python must say.
    #[inline]
    fn side(&self, p: &V3, bd: &Bounds) -> i8 {
        let [inner, outer] = self.sides(p, bd);
        if inner == 3 || outer == 3 {
            3
        } else if outer == -1 && inner != 2 {
            -1
        } else if inner == 1 && outer != 2 {
            1
        } else if inner == outer {
            inner
        } else {
            2
        }
    }
}

// ----------------------------------------------------------------------
// A point on the steps' surfaces, settled by their first-order models (oracle._Settle, shapes.Locals, oracle.probes)
// ----------------------------------------------------------------------
/// A box this near a point is asked about it, squared.
const REACH2: f64 = (2.0 * ON) * (2.0 * ON);
/// Two normals this near one line (cosine) are one plane through the point (`oracle._THROUGH`).
const THROUGH: f64 = 1e-12;

#[derive(Clone, Copy, PartialEq)]
enum Where {
    Inside,
    Outside,
    Surface,
    Singular,
    /// On a letter's surface: the Python's to say.
    Asked,
}

/// A solid near a point, to first order.
struct Model {
    at: Where,
    normals: Vec<V3>,
    inverted: bool,
}

impl Model {
    /// Whether the solid holds the points just off this one along a way.
    #[inline]
    fn holds(&self, way: &V3) -> bool {
        match self.at {
            Where::Inside => true,
            Where::Surface => self.normals.iter().all(|n| dot(way, n) < 0.0) != self.inverted,
            _ => false,
        }
    }
}

impl Shape {
    /// `Shape2D.facet_normals`: the outward normal of each piece of the edge within `ON` of a point.
    fn facets(&self, a: f64, b: f64, bd: &Bounds) -> Vec<(f64, f64)> {
        let mut found = Vec::new();
        for piece in &self.pieces {
            let (d, _, _, na, nb) = piece.edge(a, b, bd);
            if d <= ON {
                found.push((na, nb));
            }
        }
        found
    }
}

impl Solid {
    /// `Solid.locals`.
    fn model(&self, p: &V3, bd: &Bounds) -> Model {
        let inverted = matches!(self, Solid::Complement(_));
        let sd = match self {
            Solid::Complement(of) => {
                let mut inner = of.model(p, bd);
                inner.at = match inner.at {
                    Where::Inside => Where::Outside,
                    Where::Outside => Where::Inside,
                    other => other,
                };
                inner.inverted = !inner.inverted;
                return inner;
            }
            _ => self.sd(p, bd),
        };
        let mut found = Model {
            at: if sd < -ON {
                Where::Inside
            } else if sd > ON {
                Where::Outside
            } else {
                Where::Surface
            },
            normals: Vec::new(),
            inverted,
        };
        if found.at != Where::Surface {
            return found;
        }
        match self {
            Solid::Prism { letters: true, .. } => {
                found.at = Where::Asked;
                return found;
            }
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                ..
            } => {
                let (a, b, c) = frame.local(p);
                if !(c < t0 - ON || c > t1 + ON) {
                    for (na, nb) in shape.facets(a, b, bd) {
                        found.normals.push(sum2(na, &frame.u, nb, &frame.v));
                    }
                }
                if shape.sd(a, b, bd) <= ON {
                    let w = &frame.w;
                    if (c - t0).abs() <= ON {
                        found.normals.push([-w[0], -w[1], -w[2]]);
                    }
                    if (c - t1).abs() <= ON {
                        found.normals.push(*w);
                    }
                }
            }
            Solid::Turned {
                frame,
                section,
                revolved,
                apexes,
                ..
            } => {
                let (rho, c, ca, cb) = polar(frame, p);
                if apexes.iter().any(|z| hypot2(rho, c - z) <= ON) {
                    found.at = Where::Singular;
                    return found;
                }
                let across = sum2(ca, &frame.u, cb, &frame.v);
                for (nr, nc) in section.facets(rho, c, bd) {
                    if *revolved {
                        found.normals.push(sum2(nr, &across, nc, &frame.w));
                    } else if !(nr < 0.0 && nc.abs() < 1.0) {
                        // (the far half of a cone's section is no facet of it)
                        let n = sum2(nr, &across, nc, &frame.w);
                        found.normals.push(over(n, norm(&n)));
                    }
                }
            }
            Solid::Torus { frame, big, r, .. } => {
                if *big != 0.0 && big <= r {
                    let (a, b, _) = frame.local(p);
                    if hypot2(a, b) <= ON {
                        found.at = Where::Singular;
                        return found;
                    }
                }
                found.normals.push(self.normal(p, bd));
            }
            _ => found.normals.push(self.normal(p, bd)),
        }
        if found.normals.is_empty() {
            found.at = Where::Singular;
        }
        found
    }
}

/// `oracle.probes`' unit vector and cross product.
#[inline(always)]
fn unit3(a: V3) -> V3 {
    over(a, norm(&a))
}

#[inline(always)]
fn cross3(a: &V3, b: &V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

/// `oracle.probes`: one way inside every cell the planes through a point, with these normals, make round it.
fn probes(normals: &[V3], bd: &Bounds) -> Vec<V3> {
    let mut circles: Vec<V3> = Vec::new();
    for n in normals {
        let u = unit3(*n);
        if !circles.iter().any(|c| dot(c, &u).abs() > 1.0 - THROUGH) {
            circles.push(u);
        }
    }
    if circles.is_empty() {
        return vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    }
    if let [c] = circles[..] {
        return vec![c, [-c[0], -c[1], -c[2]]];
    }
    let mut found = Vec::new();
    for i in 0..circles.len() {
        for j in i + 1..circles.len() {
            let w = unit3(cross3(&circles[i], &circles[j]));
            for corner in [w, [-w[0], -w[1], -w[2]]] {
                let mut step = 2e-3;
                let mut tangents: Vec<V3> = Vec::new();
                for (k, c) in circles.iter().enumerate() {
                    let d = dot(c, &corner);
                    if k == i || k == j || d.abs() <= THROUGH {
                        let t = unit3(cross3(&corner, c));
                        tangents.push(t);
                        tangents.push([-t[0], -t[1], -t[2]]);
                    } else {
                        step = min(step, asin1(min(d.abs(), 1.0)));
                    }
                }
                let step = 0.5 * step;
                let e1 = tangents[0];
                let e2 = cross3(&corner, &e1);
                let mut angles: Vec<f64> = tangents
                    .iter()
                    .map(|t| modulo(atan2_1(dot(t, &e2), dot(t, &e1)), 2.0 * PI))
                    .collect();
                angles.sort_by(f64::total_cmp);
                let (out, near, _) = sincos1(step, bd);
                for k in 0..angles.len() {
                    let last = k + 1 == angles.len();
                    let a1 = if last {
                        angles[0] + 2.0 * PI
                    } else {
                        angles[k + 1] + 0.0
                    };
                    let (sm, cm, _) = sincos1((angles[k] + a1) / 2.0, bd);
                    let b = sum2(cm, &e1, sm, &e2);
                    found.push(sum2(near, &corner, out, &b));
                }
            }
        }
    }
    found
}

impl Part_ {
    /// The first-order models of the solids of each step near a point, in order: the step, and its leaves'.
    fn models(&self, p: &V3, bd: &Bounds) -> Vec<(usize, Vec<Model>)> {
        self.steps
            .iter()
            .enumerate()
            .filter(|(_, step)| !(outside2(p, &step.node.lo, &step.node.hi) > REACH2))
            .map(|(k, step)| {
                let of = step.leaves.iter();
                (k, of.map(|&l| self.leaves[l].solid.model(p, bd)).collect())
            })
            .collect()
    }

    /// Whether a step's solid holds the points just off a point along a way, from its leaves' models there (in order).
    fn toward(node: &Node, models: &mut slice::Iter<Model>, way: &V3) -> bool {
        match &node.of {
            Of::Leaf(_) => models.next().is_some_and(|m| m.holds(way)),
            Of::Union(parts) => {
                let mut found = false;
                for part in parts {
                    found |= Self::toward(part, models, way);
                }
                found
            }
            Of::Inter(parts) => {
                let mut found = true;
                for part in parts {
                    found &= Self::toward(part, models, way);
                }
                found
            }
            Of::Minus(two) => {
                let whole = Self::toward(&two.0, models, way);
                let taken = Self::toward(&two.1, models, way);
                whole && !taken
            }
        }
    }

    /// A point's side of a form from the models of its steps: every cell of ways round it replayed
    /// (`oracle._Settle.many`: each on one line or two of normals by one way in each cell, a corner by `probes`).
    fn settled(&self, models: &[(usize, Vec<Model>)], form: i64) -> i8 {
        let bd = bounds();
        let mine = || {
            models.iter().filter(|(k, _)| {
                let f = self.steps[*k].form;
                f == 0 || f == form
            })
        };
        let mut normals: Vec<V3> = Vec::new();
        for (_, leaves) in mine() {
            for model in leaves {
                match model.at {
                    Where::Asked => return 3,
                    Where::Surface => normals.extend(&model.normals),
                    _ => {}
                }
            }
        }
        if mine().any(|(_, leaves)| leaves.iter().any(|m| m.at == Where::Singular)) {
            return 2;
        }
        let ways = match in_two(&normals) {
            Some(ways) => ways.to_vec(),
            None => probes(&normals, &bd),
        };
        let (mut all, mut any) = (true, false);
        for way in &ways {
            let mut held = false;
            for (k, leaves) in mine() {
                let step = &self.steps[*k];
                let here = Self::toward(&step.node, &mut leaves.iter(), way);
                held = if step.adds { held | here } else { held & !here };
            }
            all &= held;
            any |= held;
        }
        if all {
            1
        } else if any {
            0
        } else {
            -1
        }
    }
}

/// One way in each cell round a point whose normals lie along one line or two (`oracle._Settle._plain`); None where
/// they don't.
fn in_two(normals: &[V3]) -> Option<[V3; 4]> {
    let normed: Vec<V3> = normals.iter().map(|n| over(*n, norm(n))).collect();
    let first = normed.first().copied().unwrap_or([0.0; 3]);
    let on = |n: &V3, line: &V3| dot(n, line).abs() > 1.0 - THROUGH;
    let second = normed.iter().find(|n| !on(n, &first));
    let minus = |a: &V3| [-a[0], -a[1], -a[2]];
    let Some(second) = second else {
        return Some([first, minus(&first), first, minus(&first)]);
    };
    if !normed.iter().all(|n| on(n, &first) || on(n, second)) {
        return None;
    }
    let of = |a: f64, b: f64| {
        [
            a * first[0] + b * second[0],
            a * first[1] + b * second[1],
            a * first[2] + b * second[2],
        ]
    };
    Some([of(1.0, 1.0), of(1.0, -1.0), of(-1.0, 1.0), of(-1.0, -1.0)])
}

// ----------------------------------------------------------------------
// Shared among threads
// ----------------------------------------------------------------------
use std::sync::atomic::{AtomicUsize, Ordering};

static THREADS: AtomicUsize = AtomicUsize::new(1);
/// Fewer points than this a thread aren't worth another.
const EACH: usize = 512;

/// How many threads each question is shared among from now on (1 at first); returns how many before.
#[no_mangle]
pub extern "C" fn fsol_threads(n: usize) -> usize {
    THREADS.swap(n.clamp(1, 256), Ordering::Relaxed)
}

/// `work` on each share of `out`'s arrays (each `n` long), with where the share starts: on as many threads as are
/// allowed. Each point's answer is its own, so it is the same however they are shared.
pub(crate) fn shared<T: Send, const K: usize>(
    n: usize,
    out: [&mut [T]; K],
    work: impl Fn(usize, [&mut [T]; K]) + Sync,
) {
    let threads = THREADS.load(Ordering::Relaxed).min(n / EACH).max(1);
    if threads == 1 {
        work(0, out);
        return;
    }
    let each = n.div_ceil(threads);
    std::thread::scope(|scope| {
        let mut rest = out;
        let mut first = 0;
        while first < n {
            let size = each.min(n - first);
            let mut mine: [&mut [T]; K] = std::array::from_fn(|_| Default::default());
            for (slot, whole) in mine.iter_mut().zip(rest.iter_mut()) {
                let (head, tail) = std::mem::take(whole).split_at_mut(size);
                *slot = head;
                *whole = tail;
            }
            let work = &work;
            if first + size < n {
                scope.spawn(move || work(first, mine));
            } else {
                work(first, mine);
            }
            first += size;
        }
    });
}

/// What `work` gathers of each stretch of `0..n`, on as many threads as are allowed, in the stretches' order.
pub(crate) fn gathered<T: Send>(
    n: usize,
    work: impl Fn(std::ops::Range<usize>, &mut Vec<T>) + Sync,
) -> Vec<T> {
    let threads = THREADS.load(Ordering::Relaxed).min(n / EACH).max(1);
    let each = n.div_ceil(threads).max(1);
    let mut found: Vec<Vec<T>> = (0..threads).map(|_| Vec::new()).collect();
    std::thread::scope(|scope| {
        for (k, mine) in found.iter_mut().enumerate() {
            let (first, last) = ((k * each).min(n), ((k + 1) * each).min(n));
            let work = &work;
            if k + 1 < threads {
                scope.spawn(move || work(first..last, mine));
            } else {
                work(first..last, mine);
            }
        }
    });
    found.into_iter().flatten().collect()
}

guarded! {
/// `Resolution.at`: the least radius anywhere within reach of each point, of `radius` and the finer boxes' (`lo`, `hi`,
/// `radii`, `boxes` of them) that come that near.
#[no_mangle]
pub unsafe extern "C" fn fsol_radii(
    p: *const f64,
    reach: *const f64,
    n: usize,
    lo: *const f64,
    hi: *const f64,
    radii: *const f64,
    boxes: usize,
    radius: f64,
    out: *mut f64,
) {
    let (p, reach) = (points(p, n), slice::from_raw_parts(reach, n));
    let (lo, hi) = (points(lo, boxes), points(hi, boxes));
    let radii = slice::from_raw_parts(radii, boxes);
    shared(n, [slice::from_raw_parts_mut(out, n)], |first, [out]| {
        for (k, o) in out.iter_mut().enumerate() {
            let (q, near) = (&p[first + k], reach[first + k]);
            let mut found = radius;
            for b in 0..boxes {
                if (0..3).all(|a| q[a] >= lo[b][a] - near && q[a] <= hi[b][a] + near) {
                    found = min(found, radii[b]);
                }
            }
            *o = found;
        }
    });
}
}

// ----------------------------------------------------------------------
// Where lines and circles meet the solids' surfaces
// ----------------------------------------------------------------------
/// `shapes`' `_MEET`, `_POLISH`, `_EXACT`, `_NEWTON`, `_STEEP`, `_ROUND` and `_ROUND_NEAR`.
const MEET: f64 = 1e-6;
const POLISH: f64 = 1e-4;
const EXACT: f64 = 1e-12;
const NEWTON: usize = 3;
const STEEP: f64 = 1e-3;
/// `ovals._FINE`: how short a stretch of a line is halved to before its middle is polished onto a pipe.
const FINE: f64 = 5e-5;
const ROUND: usize = 16;
const ROUND_NEAR: f64 = 1e-4;

/// `shapes._quadratic`: the real roots of `qa t^2 + qb t + qc`, those there are.
#[inline]
fn quadratic(qa: f64, qb: f64, qc: f64, found: &mut Vec<f64>) {
    let mut keep = |t: f64| {
        if t.is_finite() {
            found.push(t);
        }
    };
    if qa == 0.0 {
        keep(-qc / qb);
        return;
    }
    let disc = qb * qb - 4.0 * qa * qc;
    let graze = disc < 0.0 && disc >= -1e-12 * (qb * qb + (4.0 * qa * qc).abs());
    let root = (if graze { 0.0 } else { disc }).sqrt();
    let q = -0.5 * (qb + if qb >= 0.0 { root } else { -root });
    keep(q / qa);
    keep(qc / q);
}

/// `shapes._plane`: where `offset + t rate` is 0.
#[inline]
fn plane(offset: f64, rate: f64, found: &mut Vec<f64>) {
    let t = -offset / rate;
    if t.is_finite() {
        found.push(t);
    }
}

fn horner(c: &[f64], s: f64) -> f64 {
    let mut out = 0.0 + c[0];
    for k in &c[1..] {
        out = out * s + k;
    }
    out
}

fn sign(x: f64) -> f64 {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        x
    }
}

/// `linear.real_roots` of one polynomial whose first coefficient isn't 0: its real roots, NaN where fewer than its
/// degree.
fn real_roots(c: &[f64]) -> Vec<f64> {
    const TOUCH: f64 = 1e-6;
    let degree = c.len() - 1;
    if degree == 1 {
        return vec![-c[1] / c[0]];
    }
    let derivative = |c: &[f64]| -> Vec<f64> {
        let n = c.len() - 1;
        (0..n).map(|k| c[k] * (n - k) as f64).collect()
    };
    let first = derivative(c);
    let turns = real_roots(&first);
    let lead = c[0].abs();
    let mut bound = 0.0f64;
    for k in &c[1..] {
        bound = max(bound, k.abs() / lead);
    }
    let bound = 1.0 + bound;
    let mut inner: Vec<f64> = turns
        .iter()
        .map(|&t| {
            if t.is_nan() {
                bound
            } else {
                clip(t, -bound, bound)
            }
        })
        .collect();
    inner.sort_by(f64::total_cmp);
    let mut edges = vec![-bound];
    edges.extend(&inner);
    edges.push(bound);
    let mut simple = Vec::new();
    for pair in edges.windows(2) {
        let (lo, hi) = (pair[0], pair[1]);
        let (flo, fhi) = (horner(c, lo), horner(c, hi));
        let mut root = f64::NAN;
        if lo.is_finite() && hi.is_finite() && lo < hi && sign(flo) * sign(fhi) < 0.0 {
            let (mut a, mut b, mut fa) = (lo, hi, flo);
            for _ in 0..200 {
                let m = a + (b - a) * 0.5;
                if !(m > a && m < b) {
                    break;
                }
                let fm = horner(c, m);
                if fm == 0.0 {
                    (a, b) = (m, m);
                } else if sign(fm) == sign(fa) {
                    (a, fa) = (m, fm);
                } else {
                    b = m;
                }
            }
            root = a + (b - a) * 0.5;
        }
        simple.push(root);
    }
    let second = derivative(&first);
    let mut doubles = Vec::new();
    for &s in &turns {
        let reach = TOUCH * (1.0 + s.abs());
        let f = horner(c, s);
        if s.is_finite() && f.abs() <= horner(&second, s).abs() * 0.5 * reach * reach {
            for t in &mut simple {
                if (*t - s).abs() <= reach {
                    *t = f64::NAN;
                }
            }
            doubles.push(s);
            doubles.push(s);
        }
    }
    let mut every: Vec<f64> = simple
        .into_iter()
        .chain(doubles)
        .filter(|t| !t.is_nan())
        .collect();
    every.sort_by(f64::total_cmp);
    every.resize(degree.max(every.len()), f64::NAN);
    every.truncate(degree);
    every
}

impl Ink {
    /// `Ink.meets`: where a line meets the edge.
    fn meets(&self, a: f64, b: f64, da: f64, db: f64, found: &mut Vec<f64>) {
        let speed = hypot2(da, db);
        if !(speed > 0.0) {
            return;
        }
        let mut most = 0.0f64;
        for s in &self.edges {
            for h in s.hull {
                most = max(most, h.abs());
            }
        }
        let slack = 1e-12 * (1.0 + most);
        let (nx, ny) = (-db / speed, da / speed);
        for s in &self.edges {
            let h = &s.hull;
            let (cx, cy) = (0.5 * (h[0] + h[2]), 0.5 * (h[1] + h[3]));
            let (hx, hy) = (0.5 * (h[2] - h[0]) + MEET, 0.5 * (h[3] - h[1]) + MEET);
            let off = nx * (cx - a) + ny * (cy - b);
            if !(off.abs() <= nx.abs() * hx + ny.abs() * hy + slack) {
                continue;
            }
            let q = &s.p;
            let (ax, ay) = (q[0] - 2.0 * q[2] + q[4], q[1] - 2.0 * q[3] + q[5]);
            let (bx, by) = (2.0 * (q[2] - q[0]), 2.0 * (q[3] - q[1]));
            let ka = ax * db - ay * da;
            let kb = bx * db - by * da;
            let kc = (q[0] - a) * db - (q[1] - b) * da;
            // letters._roots2
            let disc = kb * kb - 4.0 * ka * kc;
            let root = if disc >= 0.0 { disc.sqrt() } else { f64::NAN };
            let k = -0.5 * (kb + if kb >= 0.0 { root } else { -root });
            let flat = ka == 0.0;
            let r1 = if flat { -kc / kb } else { k / ka };
            let r2 = if flat { f64::NAN } else { kc / k };
            for root in [r1, r2] {
                if !root.is_finite() {
                    continue;
                }
                let px = (ax * root + bx) * root + q[0];
                let py = (ay * root + by) * root + q[1];
                let t = ((px - a) * da + (py - b) * db) / (da * da + db * db);
                let apart = hypot2(a + t * da - px, b + t * db - py);
                if t.is_finite() && (-1e-9..=1.0 + 1e-9).contains(&root) && apart <= MEET / 2.0 {
                    found.push(t);
                }
            }
        }
    }
}

impl Solid {
    /// `Solid._candidates`: every place a line may meet the surface.
    fn candidates(&self, o: &V3, d: &V3, bd: &Bounds, found: &mut Vec<f64>) {
        match self {
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                ..
            } => {
                let (a, b, c) = frame.local(o);
                let (da, db, dc) = (dot(d, &frame.u), dot(d, &frame.v), dot(d, &frame.w));
                plane(c - t0, dc, found);
                plane(c - t1, dc, found);
                for piece in &shape.pieces {
                    match *piece {
                        Piece::Seg { x0, y0, dx, dy, .. } => {
                            let (nx, ny) = (dy, -dx);
                            plane((a - x0) * nx + (b - y0) * ny, da * nx + db * ny, found);
                        }
                        Piece::Arc { cx, cy, r, .. } => {
                            let (ra, rb) = (a - cx, b - cy);
                            quadratic(
                                da * da + db * db,
                                2.0 * (ra * da + rb * db),
                                ra * ra + rb * rb - r * r,
                                found,
                            );
                        }
                        Piece::Oval { a: long, b: wide } => {
                            let (x, y, dx, dy) = (a / long, b / wide, da / long, db / wide);
                            quadratic(
                                dx * dx + dy * dy,
                                2.0 * (x * dx + y * dy),
                                x * x + y * y - 1.0,
                                found,
                            );
                        }
                    }
                }
            }
            Solid::Turned {
                frame,
                section,
                revolved,
                ends,
                ..
            } => {
                let (a, b, c) = frame.local(o);
                let (da, db, dc) = (dot(d, &frame.u), dot(d, &frame.v), dot(d, &frame.w));
                if !revolved {
                    let [t0, t1, r0, r1] = *ends;
                    plane(c - t0, dc, found);
                    plane(c - t1, dc, found);
                    let k = (r1 - r0) / (t1 - t0);
                    let r = r0 + (c - t0) * k;
                    quadratic(
                        da * da + db * db - (k * dc) * (k * dc),
                        2.0 * (a * da + b * db - r * k * dc),
                        a * a + b * b - r * r,
                        found,
                    );
                    return;
                }
                let across2 = da * da + db * db;
                let across1 = 2.0 * (a * da + b * db);
                let across0 = a * a + b * b;
                for piece in &section.pieces {
                    let Piece::Seg { x0, y0, dx, dy, .. } = *piece else {
                        continue;
                    };
                    let (a, b) = (dy, -dx);
                    if a == 0.0 {
                        plane(c - y0, dc, found);
                        continue;
                    }
                    let k = a * x0 + b * y0 - b * c;
                    let m = b * dc;
                    quadratic(
                        a * a * across2 - m * m,
                        a * a * across1 + 2.0 * k * m,
                        a * a * across0 - k * k,
                        found,
                    );
                }
            }
            Solid::Ball { centre, r } => {
                let e = less(o, centre);
                quadratic(dot(d, d), 2.0 * dot(&e, d), dot(&e, &e) - r * r, found);
            }
            Solid::Torus { frame, big, r, .. } => {
                let (a, b, c) = frame.local(o);
                let (da, db, dc) = (dot(d, &frame.u), dot(d, &frame.v), dot(d, &frame.w));
                let shift = a * da + b * db + c * dc;
                let (a, b, c) = (a - shift * da, b - shift * db, c - shift * dc);
                let big2 = big * big;
                let g = a * a + b * b + c * c + big2 - r * r;
                let flat2 = da * da + db * db;
                let c2 = 2.0 * g - 4.0 * big2 * flat2;
                let c1 = -8.0 * big2 * (a * da + b * db);
                let c0 = g * g - 4.0 * big2 * (a * a + b * b);
                for mut s in real_roots(&[1.0, 0.0, c2, c1, c0]) {
                    for _ in 0..3 {
                        let f = ((s * s + c2) * s + c1) * s + c0;
                        let df = (4.0 * s * s + 2.0 * c2) * s + c1;
                        let better = s - f / df;
                        let then = ((better * better + c2) * better + c1) * better + c0;
                        if better.is_finite() && then.abs() < f.abs() {
                            s = better;
                        }
                    }
                    if (s - shift).is_finite() {
                        found.push(s - shift);
                    }
                }
            }
            Solid::Round { frame, r } => {
                let (a, b, _) = frame.local(o);
                let (da, db) = (dot(d, &frame.u), dot(d, &frame.v));
                quadratic(
                    da * da + db * db,
                    2.0 * (a * da + b * db),
                    a * a + b * b - r * r,
                    found,
                );
            }
            Solid::Halfspace { point, normal } => {
                plane(dot(&less(o, point), normal), dot(d, normal), found);
            }
            Solid::Complement(of) => of.candidates(o, d, bd, found),
            Solid::Pipe {
                r, middle, reach, ..
            } => {
                let to = less(middle, o);
                let at = dot(&to, d);
                let off2 = dot(&to, &to) - at * at;
                if !(off2 <= reach * reach) {
                    return;
                }
                let half = (reach * reach - max(off2, 0.0)).sqrt();
                let parts = max(4.0, (reach / r).ceil());
                let step = half / parts;
                let mut waiting: Vec<(f64, f64)> = (0..parts as usize)
                    .map(|k| (at - half + (2 * k + 1) as f64 * step, step))
                    .collect();
                while let Some((mid, wide)) = waiting.pop() {
                    let p = [o[0] + mid * d[0], o[1] + mid * d[1], o[2] + mid * d[2]];
                    if !(self.sd(&p, bd).abs() <= wide * (1.0 + 1e-9) + 1e-12) {
                        continue;
                    }
                    if wide <= FINE {
                        found.push(mid);
                        continue;
                    }
                    let wide = wide / 2.0;
                    waiting.extend([(mid - wide, wide), (mid + wide, wide)]);
                }
            }
        }
    }

    /// `Solid.crossings`: where a line meets the surface.
    fn crossings(&self, o: &V3, d: &V3, bd: &Bounds, room: &mut Vec<f64>, found: &mut Vec<f64>) {
        if let Solid::Prism {
            frame,
            shape,
            t0,
            t1,
            letters: true,
        } = self
        {
            return letters_crossings(frame, shape, [*t0, *t1], o, d, bd, found);
        }
        room.clear();
        self.candidates(o, d, bd, room);
        let at = |t: f64| [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
        for &t in room.iter() {
            let gap = self.sd(&at(t), bd);
            let (mut best, mut best_gap) = (t, gap);
            if gap.abs() > EXACT && gap.abs() <= POLISH {
                let (mut tried, mut off) = (t, gap);
                for _ in 0..NEWTON {
                    if !(off.abs() > EXACT) {
                        break;
                    }
                    let rate = dot(&self.normal(&at(tried), bd), d);
                    if !(rate.abs() >= STEEP) {
                        break;
                    }
                    tried -= off / rate;
                    off = self.sd(&at(tried), bd);
                    if off.abs() < best_gap.abs() {
                        (best, best_gap) = (tried, off);
                    }
                }
            }
            if best_gap.abs() <= MEET {
                found.push(best);
            }
        }
    }

    /// `Solid._implicit`: each smooth piece's surface carried on past its edges, as a polynomial of the point: its value
    /// there, and its degree.
    fn implicit(&self, p: &V3, found: &mut Vec<(f64, usize)>) {
        match self {
            Solid::Prism {
                frame,
                shape,
                t0,
                t1,
                ..
            } => {
                let (a, b, c) = frame.local(p);
                found.push((c - t0, 1));
                found.push((c - t1, 1));
                if let Outline::Letters(ink) = &shape.outline {
                    for s in &ink.edges {
                        found.push(s.implicit(a, b));
                    }
                }
                for piece in &shape.pieces {
                    found.push(match *piece {
                        Piece::Seg { x0, y0, dx, dy, .. } => (dy * (a - x0) - dx * (b - y0), 1),
                        Piece::Arc { cx, cy, r, .. } => {
                            ((a - cx) * (a - cx) + (b - cy) * (b - cy) - r * r, 2)
                        }
                        Piece::Oval { a: long, b: wide } => {
                            let (x, y) = (a / long, b / wide);
                            (x * x + y * y - 1.0, 2)
                        }
                    });
                }
            }
            Solid::Turned {
                frame,
                section,
                revolved,
                ends,
                ..
            } => {
                let (a, b, c) = frame.local(p);
                if !revolved {
                    let [t0, t1, r0, r1] = *ends;
                    let r = r0 + (c - t0) * (r1 - r0) / (t1 - t0);
                    found.push((c - t0, 1));
                    found.push((c - t1, 1));
                    found.push((a * a + b * b - r * r, 2));
                    return;
                }
                for piece in &section.pieces {
                    let Piece::Seg { x0, y0, dx, dy, .. } = *piece else {
                        continue;
                    };
                    let (e, f) = (dy, -dx);
                    let k = e * x0 + f * y0;
                    found.push(if e == 0.0 {
                        (c - y0, 1)
                    } else {
                        (e * e * (a * a + b * b) - (k - f * c) * (k - f * c), 2)
                    });
                }
            }
            Solid::Ball { centre, r } => {
                let d = less(p, centre);
                found.push((dot(&d, &d) - r * r, 2));
            }
            Solid::Torus { frame, big, r, .. } => {
                let (a, b, c) = frame.local(p);
                if *big == 0.0 {
                    found.push((a * a + b * b + c * c - r * r, 2));
                    return;
                }
                let big2 = big * big;
                let g = a * a + b * b + c * c + big2 - r * r;
                found.push((g * g - 4.0 * big2 * (a * a + b * b), 4));
            }
            Solid::Round { frame, r } => {
                let (a, b, _) = frame.local(p);
                found.push((a * a + b * b - r * r, 2));
            }
            Solid::Halfspace { point, normal } => {
                found.push((dot(&less(p, point), normal), 1));
            }
            Solid::Complement(of) => of.implicit(p, found),
            // (asked by halving: `circle`)
            Solid::Pipe { .. } => {}
        }
    }
}

impl Stretch {
    /// `Ink.implicit`'s of one stretch.
    fn implicit(&self, a: f64, b: f64) -> (f64, usize) {
        let [x0, y0, x1, y1, x2, y2] = self.p;
        let chord = (x2 - x0) * (x2 - x0) + (y2 - y0) * (y2 - y0);
        let area = (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0);
        if area.abs() <= 1e-12 * chord {
            return ((y2 - y0) * (a - x0) - (x2 - x0) * (b - y0), 1);
        }
        let l0 = ((x1 - a) * (y2 - b) - (y1 - b) * (x2 - a)) / area;
        let l1 = ((x2 - a) * (y0 - b) - (y2 - b) * (x0 - a)) / area;
        let l2 = ((x0 - a) * (y1 - b) - (y0 - b) * (x1 - a)) / area;
        (l1 * l1 - 4.0 * l0 * l2, 2)
    }
}

/// `LetterPrism.crossings`.
fn letters_crossings(
    frame: &Frame,
    shape: &Shape,
    ends: [f64; 2],
    o: &V3,
    d: &V3,
    bd: &Bounds,
    found: &mut Vec<f64>,
) {
    let Outline::Letters(ink) = &shape.outline else {
        return;
    };
    let (a, b, c) = frame.local(o);
    let (da, db, dc) = (dot(d, &frame.u), dot(d, &frame.v), dot(d, &frame.w));
    let (mut lo, mut hi) = ([f64::INFINITY; 2], [f64::NEG_INFINITY; 2]);
    for s in &ink.edges {
        lo = [min(lo[0], s.hull[0]), min(lo[1], s.hull[1])];
        hi = [max(hi[0], s.hull[2]), max(hi[1], s.hull[3])];
    }
    let mut some = Vec::new();
    for t in ends {
        plane(c - t, dc, &mut some);
    }
    for &t in &some {
        let (pa, pb) = (a + t * da, b + t * db);
        // (a place off the letters' box is off them by the same measure as any)
        if pa < lo[0] - MEET || pa > hi[0] + MEET || pb < lo[1] - MEET || pb > hi[1] + MEET {
            continue;
        }
        if ink.winding(pa, pb) != 0 || !(ink.nearest(pa, pb, bd).0 > MEET) {
            found.push(t);
        }
    }
    some.clear();
    ink.meets(a, b, da, db, &mut some);
    for t in some {
        let height = c + t * dc;
        if height >= ends[0] - MEET && height <= ends[1] + MEET {
            found.push(t);
        }
    }
}

/// How much larger than it is a box is taken to be, where a segment is asked whether it reaches it.
const PAD: f64 = 1e-6;

/// Whether a segment `reach` long (its length and `PAD`) may reach a box grown by `PAD` (`tree.reached`).
#[inline]
fn reached(lo: &V3, hi: &V3, o: &V3, d: &V3, reach: f64) -> bool {
    let (mut enter, mut leave) = (f64::NEG_INFINITY, f64::INFINITY);
    for a in 0..3 {
        let (lo, hi) = (lo[a] - PAD, hi[a] + PAD);
        let (near, far) = if d[a] == 0.0 {
            if lo <= o[a] && o[a] <= hi {
                (f64::NEG_INFINITY, f64::INFINITY)
            } else {
                (f64::INFINITY, f64::NEG_INFINITY)
            }
        } else {
            let (t1, t2) = ((lo - o[a]) / d[a], (hi - o[a]) / d[a]);
            (min(t1, t2), max(t1, t2))
        };
        enter = max(enter, near);
        leave = min(leave, far);
    }
    leave >= enter && leave >= 0.0 && enter <= reach
}

impl Part_ {
    /// The steps whose boxes a segment may reach (`Tree.along`, its boxes grown by 1e-6): in order, each once.
    fn along(&self, o: &V3, d: &V3, length: f64, waiting: &mut Vec<usize>, found: &mut Vec<usize>) {
        found.clear();
        if self.tree.is_empty() {
            return;
        }
        let reach = length + PAD;
        waiting.clear();
        waiting.push(0);
        while let Some(k) = waiting.pop() {
            let b = &self.tree[k];
            if !reached(&b.lo, &b.hi, o, d, reach) {
                continue;
            }
            if b.left < 0 {
                found.extend(&self.order[b.start..b.start + b.count]);
            } else {
                waiting.push(b.left as usize);
                waiting.push(b.right as usize);
            }
        }
        found.sort_unstable();
        found.dedup();
    }
}

/// What a question whose answers aren't as many as its points found: how many for each, and all of them in order.
pub struct Places {
    counts: Vec<i64>,
    at: Vec<f64>,
}

guarded! {
/// `oracle._places`: every place each segment meets a surface of a solid of a step near it, in order along it; those
/// nearer the one before than twice `ON` left out.
#[no_mangle]
pub unsafe extern "C" fn fsol_places(
    part: *const Part_,
    origins: *const f64,
    directions: *const f64,
    lengths: *const f64,
    n: usize,
) -> *mut Places {
    let part = &*part;
    let (origins, directions) = (points(origins, n), points(directions, n));
    let lengths = slice::from_raw_parts(lengths, n);
    let mut each: Vec<Vec<f64>> = vec![Vec::new(); n];
    shared(n, [&mut each[..]], |first, [each]| {
        let bd = bounds();
        let mut held = Held::default();
        for (k, out) in each.iter_mut().enumerate() {
            let (o, d) = (&origins[first + k], &directions[first + k]);
            part.places(o, d, lengths[first + k], &bd, &mut held);
            out.extend(&held.found);
        }
    });
    let mut all = Places {
        counts: Vec::with_capacity(n),
        at: Vec::with_capacity(each.iter().map(Vec::len).sum()),
    };
    for some in &each {
        all.counts.push(some.len() as i64);
        all.at.extend(some);
    }
    Box::into_raw(Box::new(all))
}
}

impl Part_ {
    /// Whether the part is air at a point (1), isn't (0), or the Python must say (2), as `Oracle.classify` has it.
    fn air(&self, p: &V3, bd: &Bounds) -> i8 {
        let [inner, outer] = self.sides(p, bd);
        if inner == 3 || outer == 3 {
            2
        } else {
            i8::from(outer == -1 && inner != 2)
        }
    }

    /// The distances along a segment at which it meets a surface of a solid of a step near it, in order: those nearer
    /// the one before than twice `ON` left out (`oracle._places`).
    fn places(&self, o: &V3, d: &V3, length: f64, bd: &Bounds, held: &mut Held) {
        self.along(o, d, length, &mut held.waiting, &mut held.steps);
        held.found.clear();
        for &s in &held.steps {
            let step = &self.steps[s];
            for (&l, (lo, hi)) in step.leaves.iter().zip(&step.within) {
                if reached(lo, hi, o, d, length + PAD) {
                    let solid = &self.leaves[l].solid;
                    solid.crossings(o, d, bd, &mut held.room, &mut held.found);
                }
            }
        }
        held.found.retain(|&t| t >= 0.0 && t <= length);
        held.found
            .sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal)); // as NumPy: a nought is a nought
        let mut last = f64::NEG_INFINITY;
        held.found.retain(|&t| {
            let apart = t - last > 2.0 * ON;
            last = t;
            apart
        });
    }
}

/// What finding a segment's places is worked out in, kept from one to the next.
#[derive(Default)]
struct Held {
    waiting: Vec<usize>,
    steps: Vec<usize>,
    room: Vec<f64>,
    found: Vec<f64>,
}

guarded! {
/// Whether the part is air all along each segment (`oracle._clear`): in the middle of every piece of it between the
/// places it meets a surface, and at every such place. 1 it is, 0 it isn't, 2 where the Python must say. A segment's
/// first piece that is no air settles it, the rest not asked.
#[no_mangle]
pub unsafe extern "C" fn fsol_air(
    part: *const Part_,
    origins: *const f64,
    directions: *const f64,
    lengths: *const f64,
    n: usize,
    out: *mut i8,
) {
    let part = &*part;
    let (origins, directions) = (points(origins, n), points(directions, n));
    let lengths = slice::from_raw_parts(lengths, n);
    shared(n, [slice::from_raw_parts_mut(out, n)], |first, [out]| {
        let bd = bounds();
        let mut held = Held::default();
        for (k, out) in out.iter_mut().enumerate() {
            let (o, d) = (&origins[first + k], &directions[first + k]);
            let length = lengths[first + k];
            part.places(o, d, length, &bd, &mut held);
            let at = |t: f64| [o[0] + t * d[0], o[1] + t * d[1], o[2] + t * d[2]];
            let ends = held.found.iter().copied().chain([length]);
            let mut before = 0.0;
            let mut asked = false;
            *out = 1;
            let middles = ends.map(|t| {
                let middle = (before + t) / 2.0;
                before = t;
                middle
            });
            for t in middles.chain(held.found.iter().copied()) {
                match part.air(&at(t), &bd) {
                    0 => {
                        *out = 0;
                        break;
                    }
                    2 => asked = true,
                    _ => {}
                }
            }
            if asked && *out == 1 {
                *out = 2;
            }
        }
    });
}
}

guarded! {
/// How many places were found in all.
#[no_mangle]
pub unsafe extern "C" fn fsol_places_many(places: *const Places) -> usize {
    (*places).at.len()
}
}

guarded! {
/// The places, handed over (how many of each, and where) and let go of.
#[no_mangle]
pub unsafe extern "C" fn fsol_places_take(places: *mut Places, counts: *mut i64, at: *mut f64) {
    let found = Box::from_raw(places);
    slice::from_raw_parts_mut(counts, found.counts.len()).copy_from_slice(&found.counts);
    slice::from_raw_parts_mut(at, found.at.len()).copy_from_slice(&found.at);
}
}

// ----------------------------------------------------------------------
// A circle (oracle._around, Solid.circle_crossings, vector.roots)
// ----------------------------------------------------------------------
/// The sum of a row as this module's Python twin adds it: left to right up to eight terms (`linear.SHORT`), else
/// NumPy's pairwise sum (of 128 terms or fewer).
fn summed(row: &[f64]) -> f64 {
    let n = row.len();
    if n <= 8 {
        let mut s = row[0];
        for x in &row[1..] {
            s += x;
        }
        return s;
    }
    let mut r: [f64; 8] = std::array::from_fn(|k| row[k]);
    let whole = n - n % 8;
    let mut i = 8;
    while i < whole {
        for (k, s) in r.iter_mut().enumerate() {
            *s += row[i + k];
        }
        i += 8;
    }
    let mut s = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for x in &row[whole..] {
        s += x;
    }
    s
}

/// `vector.roots`: a polynomial's complex roots, highest degree first, by Aberth and Ehrlich's iteration.
fn roots(re: &[f64], im: &[f64], bd: &Bounds) -> Vec<(f64, f64)> {
    let nonzero = |k: &usize| re[*k] != 0.0 || im[*k] != 0.0;
    let Some(first) = (0..re.len()).find(nonzero) else {
        return Vec::new();
    };
    let last = (0..re.len()).rev().find(nonzero).unwrap_or(first);
    let zeros = re.len() - 1 - last;
    let (re, im) = (&re[first..=last], &im[first..=last]);
    let n = re.len() - 1;
    if n == 0 {
        return vec![(0.0, 0.0); zeros];
    }
    let d = re[0] * re[0] + im[0] * im[0];
    let mut a: Vec<(f64, f64)> = re
        .iter()
        .zip(im)
        .map(|(r, i)| ((r * re[0] + i * im[0]) / d, (i * re[0] - r * im[0]) / d))
        .collect();
    a[0] = (1.0, 0.0);
    let mut most = f64::NEG_INFINITY;
    for (k, term) in a.iter().enumerate().skip(1) {
        let mut mag = hypot2(term.0, term.1);
        if k == n {
            mag *= 0.5;
        }
        let power = if mag > 0.0 {
            exp1(log1(mag) / k as f64)
        } else {
            0.0
        };
        most = max(most, power);
    }
    let radius = 2.0 * most;
    if radius == 0.0 {
        return vec![(0.0, 0.0); n + zeros];
    }
    let mut z: Vec<(f64, f64)> = (0..n)
        .map(|k| {
            let (s, c, _) = sincos1((2.0 * PI) * k as f64 / n as f64 + 0.4, bd);
            (radius * c, radius * s)
        })
        .collect();
    let mut still = vec![true; n];
    let (mut row_r, mut row_i) = (vec![0.0; n], vec![0.0; n]);
    for _ in 0..200 {
        let before = z.clone();
        for j in 0..n {
            let (zr, zi) = before[j];
            let (mut p, mut q) = (a[0], (0.0, 0.0));
            for c in &a[1..] {
                q = (q.0 * zr - q.1 * zi + p.0, q.0 * zi + q.1 * zr + p.1);
                p = (p.0 * zr - p.1 * zi + c.0, p.0 * zi + p.1 * zr + c.1);
            }
            let qq = q.0 * q.0 + q.1 * q.1;
            let nr = (p.0 * q.0 + p.1 * q.1) / qq;
            let ni = (p.1 * q.0 - p.0 * q.1) / qq;
            for k in 0..n {
                let (dr, di) = (zr - before[k].0, zi - before[k].1);
                let dd = if k == j { 1.0 } else { dr * dr + di * di };
                row_r[k] = if k == j { 0.0 } else { dr / dd };
                row_i[k] = if k == j { 0.0 } else { -di / dd };
            }
            let (sr, si) = (summed(&row_r), summed(&row_i));
            let br = 1.0 - (nr * sr - ni * si);
            let bi = -(nr * si + ni * sr);
            let bb = br * br + bi * bi;
            let mut wr = (nr * br + ni * bi) / bb;
            let mut wi = (ni * br - nr * bi) / bb;
            if !(wr.is_finite() && wi.is_finite() && still[j]) {
                (wr, wi) = (0.0, 0.0);
            }
            z[j] = (zr - wr, zi - wi);
            let small = hypot2(wr, wi) <= 4.0 * f64::EPSILON * hypot2(z[j].0, z[j].1);
            if small || (p.0 == 0.0 && p.1 == 0.0) {
                still[j] = false;
            }
        }
        if !still.iter().any(|&s| s) {
            break;
        }
    }
    z.extend(std::iter::repeat_n((0.0, 0.0), zeros));
    z
}

impl Solid {
    /// `Solid.circle_crossings`: where the circle `centre + radius (cos a u + sin a v)` meets the surface.
    fn circle(&self, centre: &V3, u: &V3, v: &V3, radius: f64, bd: &Bounds, found: &mut Vec<f64>) {
        let at = |s: f64, c: f64| -> V3 {
            std::array::from_fn(|k| centre[k] + radius * (c * u[k] + s * v[k]))
        };
        let plain = match self {
            Solid::Complement(of) => of,
            other => other,
        };
        if let Solid::Pipe { r, .. } = plain {
            return self.round_pipe(*r, &at, u, v, radius, bd, found);
        }
        let table: Vec<(f64, f64)> = (0..ROUND)
            .map(|k| {
                let (s, c, _) = sincos1(2.0 * PI * k as f64 / ROUND as f64, bd);
                (s, c)
            })
            .collect();
        let mut values: Vec<Vec<(f64, usize)>> = Vec::with_capacity(ROUND);
        for &(s, c) in &table {
            let mut row = Vec::new();
            self.implicit(&at(s, c), &mut row);
            values.push(row);
        }
        for k in 0..values[0].len() {
            let d = values[0][k].1 as i64;
            let (mut cr, mut ci) = (Vec::new(), Vec::new());
            for m in (-d..=d).rev() {
                let m = m.rem_euclid(ROUND as i64) as usize;
                let part = |sine: bool| {
                    let row: Vec<f64> = (0..ROUND)
                        .map(|j| {
                            let (s, c) = table[(m * j) % ROUND];
                            (if sine { s } else { c }) * values[j][k].0
                        })
                        .collect();
                    summed(&row)
                };
                cr.push(part(false) / ROUND as f64);
                ci.push(-part(true) / ROUND as f64);
            }
            let mut scale = f64::NEG_INFINITY;
            for (r, i) in cr.iter().zip(&ci) {
                scale = max(scale, hypot2(*r, *i));
            }
            if scale == 0.0 {
                continue;
            }
            cr.iter_mut().for_each(|x| *x /= scale);
            ci.iter_mut().for_each(|x| *x /= scale);
            let powers: Vec<f64> = (-d..=d).rev().map(|p| p as f64).collect();
            for (re, im) in roots(&cr, &ci, bd) {
                if !((hypot2(re, im) - 1.0).abs() <= ROUND_NEAR) {
                    continue;
                }
                let mut a = atan2_1(im, re);
                for _ in 0..3 {
                    let sc: Vec<(f64, f64)> = powers
                        .iter()
                        .map(|p| {
                            let (s, c, _) = sincos1(a * p, bd);
                            (s, c)
                        })
                        .collect();
                    let of = |term: &dyn Fn(usize) -> f64| {
                        summed(&(0..powers.len()).map(term).collect::<Vec<f64>>())
                    };
                    let f = of(&|q| sc[q].1 * cr[q]) - of(&|q| sc[q].0 * ci[q]);
                    let df = -(of(&|q| sc[q].0 * (powers[q] * cr[q]))
                        + of(&|q| sc[q].1 * (powers[q] * ci[q])));
                    let better = a - f / df;
                    if better.is_finite() {
                        a = better;
                    }
                }
                let a = modulo(a, 2.0 * PI);
                let (s, c, _) = sincos1(a, bd);
                if self.sd(&at(s, c), bd).abs() <= MEET {
                    found.push(a);
                }
            }
        }
    }
}

impl Solid {
    /// `ovals.Pipe.circle_crossings`: a pipe's, by halving.
    #[allow(clippy::too_many_arguments)]
    fn round_pipe(
        &self,
        r: f64,
        at: &dyn Fn(f64, f64) -> V3,
        u: &V3,
        v: &V3,
        radius: f64,
        bd: &Bounds,
        found: &mut Vec<f64>,
    ) {
        let place = |a: f64| {
            let (s, c, _) = sincos1(a, bd);
            (at(s, c), s, c)
        };
        let parts = max(8.0, (2.0 * PI * radius / r).ceil());
        let mut wide = PI / parts;
        let mut mid: Vec<f64> = (0..parts as usize)
            .map(|k| (2.0 * k as f64 + 1.0) * wide)
            .collect();
        while !mid.is_empty() {
            mid.retain(|&a| self.sd(&place(a).0, bd).abs() <= radius * wide * (1.0 + 1e-9) + 1e-12);
            if radius * wide <= FINE {
                break;
            }
            wide /= 2.0;
            mid = mid.iter().flat_map(|&a| [a - wide, a + wide]).collect();
        }
        let most = 4.0 * FINE / radius;
        for a in &mut mid {
            for _ in 0..3 {
                let (p, s, c) = place(*a);
                let way: V3 = std::array::from_fn(|k| -s * u[k] + c * v[k]);
                let rate = dot(&self.normal(&p, bd), &way) * radius;
                let step = if rate.abs() > 1e-3 * radius {
                    self.sd(&p, bd) / rate
                } else {
                    0.0
                };
                *a -= clip(step, -most, most);
            }
        }
        mid.retain(|&a| self.sd(&place(a).0, bd).abs() <= 1e-6);
        found.extend(mid.iter().map(|&a| modulo(a, 2.0 * PI)));
    }
}

guarded! {
/// `oracle._around`: every place a circle meets the surface of a solid of a step near it, in order round it; those
/// nearer the one before than twice `ON` round it left out. How many there are is returned, `most` of them written.
#[no_mangle]
pub unsafe extern "C" fn fsol_around(
    part: *const Part_,
    centre: *const f64,
    u: *const f64,
    v: *const f64,
    radius: f64,
    out: *mut f64,
    most: usize,
) -> usize {
    let (part, bd) = (&*part, bounds());
    let (centre, u, v) = (&points(centre, 1)[0], &points(u, 1)[0], &points(v, 1)[0]);
    let reach = radius + 1e-6;
    let mut near: Vec<usize> = part
        .steps
        .iter()
        .filter(|s| !(outside2(centre, &s.node.lo, &s.node.hi) > reach * reach))
        .flat_map(|s| s.leaves.iter().copied())
        .collect();
    near.sort_unstable();
    near.dedup();
    let mut found = Vec::new();
    for l in near {
        part.leaves[l]
            .solid
            .circle(centre, u, v, radius, &bd, &mut found);
    }
    found.sort_by(f64::total_cmp);
    let out = slice::from_raw_parts_mut(out, most);
    let (mut last, mut many) = (f64::NEG_INFINITY, 0);
    for &a in &found {
        if a - last > 2.0 * ON / radius {
            if many < most {
                out[many] = a;
            }
            many += 1;
        }
        last = a;
    }
    many
}
}
