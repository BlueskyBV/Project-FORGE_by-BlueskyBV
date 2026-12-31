//! How many through-holes the spec's own shape has: `forge_checks.euler`'s count, compiled (V2-stage4b-0d1.md, 15).
//!
//! The Python says what is counted and why it is right; this does the same, a cell at a time. The sides and the steps
//! made of them come written by the Python (`euler._Sides`), which numbers each surface once.

use std::collections::HashMap;

use super::super::{bounds, hypot2, sincos1, Bounds};
use super::*;

#[path = "edges.rs"]
mod edges;

const ROOM: f64 = 1e-9;
const ONE: f64 = 1e-8;
const SMALLEST: f64 = 1e-7;
const AT_ONCE: usize = 40_000;
const MANY: usize = 60_000;
const FINE: f64 = 0.02;
const SIDES: usize = 10;
const CORNERED: usize = 6;
const APART: f64 = 0.005;
const LEAST: f64 = 1e-6;
const STEPS: usize = 12;
const CUT: f64 = 0.4871;
const NEAR: f64 = 0.0015;
const WIDE: f64 = 8.0;
const MOST_WAYS: usize = 24;
const ANY: f64 = 2.0;
const FAN: f64 = 0.98;
/// The number that stands for a frame's axis among the sides turned round it.
const AXIS: usize = usize::MAX;
const TRIED: [V3; 9] = [
    [0.0, 0.0, 0.0],
    [0.9, 0.3, -0.7],
    [-0.8, 0.6, 0.2],
    [0.4, -0.9, 0.5],
    [-0.3, -0.5, -0.8],
    [0.7, 0.8, 0.9],
    [-0.9, -0.2, 0.6],
    [0.1, 0.7, -0.4],
    [0.5, -0.6, -0.1],
];

fn cross(a: &V3, b: &V3) -> V3 {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

fn scaled(a: &V3, k: f64) -> V3 {
    [a[0] * k, a[1] * k, a[2] * k]
}

fn plus(a: &V3, b: &V3) -> V3 {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

/// The volume three ways make.
fn square(rows: &[V3; 3]) -> f64 {
    dot(&cross(&rows[0], &rows[1]), &rows[2])
}

/// Where three planes `n x = d` meet.
fn meeting(n: &[V3; 3], d: &V3) -> V3 {
    let of = square(n);
    let (a, b, c) = (
        cross(&n[1], &n[2]),
        cross(&n[2], &n[0]),
        cross(&n[0], &n[1]),
    );
    std::array::from_fn(|k| (d[0] * a[k] + d[1] * b[k] + d[2] * c[k]) / of)
}

fn greatest(v: &V3) -> f64 {
    max(max(v[0], v[1]), v[2])
}

// ----------------------------------------------------------------------
// Sides
// ----------------------------------------------------------------------
enum Side {
    Flat {
        n: V3,
        d: f64,
    },
    Turned {
        frame: Frame,
        nr: f64,
        nz: f64,
        c: f64,
    },
    Sphere {
        solid: Solid,
        centre: V3,
        r: f64,
    },
    Ring {
        solid: Solid,
    },
    Smooth {
        solid: Solid,
        most: f64,
    },
    Oval {
        frame: Frame,
        shape: Shape,
        bend: f64,
    },
    Outline {
        frame: Frame,
        shape: Shape,
    },
}

/// A way a side may face in a cell (not unit), and how far from it any of them is.
type Way = (V3, f64);

/// How far a cell reaches from its middle square to a unit way.
fn across(half: &V3, way: &V3) -> f64 {
    let (a, b, c) = (half[0] * way[0], half[1] * way[1], half[2] * way[2]);
    let least = min(
        min((a + b + c).abs(), (a + b - c).abs()),
        min((a - b + c).abs(), (b + c - a).abs()),
    );
    max(dot(half, half) - least * least, 0.0).sqrt()
}

/// How far apart two unit ways are, at most, whose angle's sine is this.
fn chord(sine: f64) -> f64 {
    if sine < 1.0 {
        (2.0 * (1.0 - (1.0 - sine * sine).sqrt())).sqrt() + 1e-12
    } else {
        ANY
    }
}

fn abs3(a: &V3) -> V3 {
    [a[0].abs(), a[1].abs(), a[2].abs()]
}

impl Side {
    fn flat(&self) -> bool {
        matches!(self, Side::Flat { .. })
    }

    fn outline(&self) -> bool {
        matches!(self, Side::Outline { .. })
    }

    fn gap(&self, p: &V3, bd: &Bounds) -> f64 {
        match self {
            Side::Flat { n, d } => dot(p, n) - d,
            Side::Turned { frame, nr, nz, c } => {
                let (rho, z, _, _) = polar(frame, p);
                nr * rho + nz * z - c
            }
            Side::Sphere { solid, .. } | Side::Ring { solid } | Side::Smooth { solid, .. } => {
                solid.sd(p, bd)
            }
            Side::Oval { frame, shape, .. } | Side::Outline { frame, shape } => {
                let (a, b, _) = frame.local(p);
                shape.sd(a, b, bd)
            }
        }
    }

    fn reach(&self, half: &V3) -> f64 {
        match self {
            Side::Flat { n, .. } => dot(half, &abs3(n)),
            Side::Turned { frame, nr, nz, .. } => {
                let w = abs3(&frame.w);
                nr * across(half, &w) + nz.abs() * dot(half, &w)
            }
            Side::Oval { frame, .. } | Side::Outline { frame, .. } => across(half, &frame.w),
            _ => norm(half),
        }
    }

    /// Every way it may face within `half` a cell of its middle, put in `out`.
    fn ways(&self, p: &V3, half: &V3, bd: &Bounds, out: &mut Vec<Way>) {
        match self {
            Side::Flat { n, .. } => out.push((*n, 0.0)),
            Side::Turned { frame, nr, nz, .. } => {
                let (rho, _, x, y) = polar(frame, p);
                let s = across(half, &frame.w) / if rho > 0.0 { rho } else { 1e-300 };
                let mut put = |a: f64, b: f64| out.push((frame.turn(nr * a, nr * b, *nz), 0.0));
                if s < FAN {
                    let c = (1.0 - s * s).sqrt();
                    put(x * c - y * s, y * c + x * s);
                    put(x * c + y * s, y * c - x * s);
                    put(x / c, y / c);
                } else {
                    let far = (4.0 - 2.0 * 2f64.sqrt()).sqrt();
                    let h = 0.5f64.sqrt();
                    for (u, v) in [
                        (1.0, 0.0),
                        (h, h),
                        (0.0, 1.0),
                        (-h, h),
                        (-1.0, 0.0),
                        (-h, -h),
                        (0.0, -1.0),
                        (h, -h),
                    ] {
                        put(far * u, far * v);
                    }
                }
            }
            Side::Sphere { centre, .. } => {
                let d = less(p, centre);
                let far = norm(&d);
                let safe = if far > 0.0 { far } else { 1e-300 };
                out.push((over(d, safe), chord(norm(half) / safe)));
            }
            Side::Ring { solid } => {
                let Solid::Torus { frame, big, .. } = solid else {
                    return;
                };
                let (rho, z, ca, cb) = polar(frame, p);
                let reach = norm(half);
                let (out_, up) = (rho - big, z);
                let far = hypot2(out_, up);
                let safe = if far > 0.0 { far } else { 1e-300 };
                let (o, u) = (out_ / safe, up / safe);
                let tube = chord(reach / safe);
                let round = chord(reach / if rho > 0.0 { rho } else { 1e-300 });
                let lean = min(o.abs() + tube, 1.0);
                let (spread, about) = (tube + lean * round, tube + lean);
                if about < spread {
                    out.push((scaled(&frame.w, u), about));
                } else {
                    out.push((frame.turn(o * ca, o * cb, u), spread));
                }
            }
            Side::Smooth { solid, most } => {
                let turn = 2.2 * most * norm(half);
                out.push((solid.normal(p, bd), if turn < 0.4 { turn } else { ANY }));
            }
            Side::Oval { frame, shape, bend } => {
                let (a, b, _) = frame.local(p);
                let (_, _, _, n, m) = shape.edge(a, b, bd);
                let turn = 2.2 * bend * self.reach(half);
                out.push((frame.turn(n, m, 0.0), if turn < 0.4 { turn } else { ANY }));
            }
            Side::Outline { frame, shape } => {
                let Outline::Letters(ink) = &shape.outline else {
                    return;
                };
                let (a, b, _) = frame.local(p);
                let reach = across(half, &frame.w) + ROOM;
                for s in &ink.edges {
                    let gx = max(max(s.hull[0] - a, a - s.hull[2]), 0.0);
                    let gy = max(max(s.hull[1] - b, b - s.hull[3]), 0.0);
                    if !(hypot2(gx, gy) <= reach) {
                        continue;
                    }
                    let (far, t) = to_quad(&s.p, a, b, bd);
                    if !(far <= reach) {
                        continue;
                    }
                    let q = &s.p;
                    let d0 = [2.0 * (q[2] - q[0]), 2.0 * (q[3] - q[1])];
                    let d1 = [2.0 * (q[4] - q[2]), 2.0 * (q[5] - q[3])];
                    let go = [d0[0] + t * (d1[0] - d0[0]), d0[1] + t * (d1[1] - d0[1])];
                    let long = max((go[0] * go[0] + go[1] * go[1]).sqrt(), 1e-300);
                    let go = [go[0] / long, go[1] / long];
                    let pace = min(d0[0] * go[0] + d0[1] * go[1], d1[0] * go[0] + d1[1] * go[1]);
                    let along = if pace > 0.0 { 2.0 * reach / pace } else { 1.0 };
                    let end = |at: f64| {
                        let (x, y) = left_of(q, at);
                        frame.turn(-s.side * x, -s.side * y, 0.0)
                    };
                    let first = end(max(t - along, 0.0));
                    let last = end(min(t + along, 1.0));
                    // A straight one may miss the cell, near as it comes to its farthest corner.
                    if !(norm(&less(&first, &last)) > 1e-12) {
                        let past = dot(&first, &less(p, &frame.world(q[0], q[1], 0.0))).abs();
                        if !(past <= dot(&abs3(&first), half) + ROOM) {
                            continue;
                        }
                    }
                    out.push((first, 0.0));
                    out.push((last, 0.0));
                }
            }
        }
    }

    /// How much, at most, cutting a cell along each axis helps tell which way it faces.
    fn turns(&self) -> V3 {
        let square_to = |w: &V3| w.map(|x| max(1.0 - x * x, 0.0).sqrt());
        match self {
            Side::Flat { n, .. } => abs3(n),
            Side::Turned { frame, nz, .. } => {
                let s = square_to(&frame.w);
                std::array::from_fn(|k| s[k] + nz.abs() * frame.w[k].abs())
            }
            Side::Outline { frame, .. } => square_to(&frame.w),
            _ => [1.0; 3],
        }
    }

    /// One of the ways it faces in a cell, and how far from it any other of them is.
    fn one(&self, p: &V3, half: &V3, bd: &Bounds, room: &mut Vec<Way>) -> Way {
        room.clear();
        self.ways(p, half, bd, room);
        let Some(&(way, _)) = room.first() else {
            return ([0.0; 3], ANY);
        };
        let off = room
            .iter()
            .fold(0.0, |far, (w, off)| max(far, norm(&less(w, &way)) + off));
        (way, off)
    }
}

/// Whether a frame's axis runs along a way.
fn along(frame: &Frame, way: &V3) -> bool {
    (dot(&frame.w, way).abs() - 1.0).abs() <= ONE
}

/// Where a side's middle is along a way, and how far from there it reaches.
fn support(a: &Side, way: &V3) -> Option<(f64, f64)> {
    match a {
        Side::Sphere { centre, r, .. } => Some((dot(centre, way), *r)),
        Side::Ring {
            solid: Solid::Torus { frame, big, r, .. },
        } => {
            let up = dot(&frame.w, way);
            Some((
                dot(&frame.origin, way),
                big.abs() * max(1.0 - up * up, 0.0).sqrt() + r,
            ))
        }
        Side::Smooth {
            solid: Solid::Pipe { frame, a, b, r, .. },
            ..
        } => {
            let (x, y) = (a * dot(&frame.u, way), b * dot(&frame.v, way));
            Some((dot(&frame.origin, way), (x * x + y * y).sqrt() + r))
        }
        _ => None,
    }
}

/// The least and the most that a side's gap is within another, as near as is told (never within them).
fn between(a: &Side, b: &Side, bd: &Bounds) -> (f64, f64) {
    let none = (f64::NEG_INFINITY, f64::INFINITY);
    match b {
        Side::Flat { n, d } => {
            if let Side::Turned { frame, nz, c, .. } = a {
                let up = dot(n, &frame.w);
                let at = dot(&frame.origin, n) - d;
                return (
                    if (up + nz).abs() <= ONE {
                        at - c
                    } else {
                        none.0
                    },
                    if (up - nz).abs() <= ONE {
                        at + c
                    } else {
                        none.1
                    },
                );
            }
            support(a, n).map_or(none, |(at, far)| (at - far - d, at + far - d))
        }
        Side::Turned { frame, nr, nz, c } => {
            let from = |x: &V3| {
                let to = less(x, &frame.origin);
                let up = dot(&to, &frame.w);
                (norm(&less(&to, &scaled(&frame.w, up))), up)
            };
            match a {
                Side::Sphere { centre, r, .. } => {
                    let (rho, up) = from(centre);
                    let middle = nr * rho + nz * up - c;
                    (middle - r, middle + r)
                }
                Side::Turned {
                    frame: mine,
                    nz: rise,
                    c: r,
                    ..
                } if *rise == 0.0 && *nz == 0.0 && along(mine, &frame.w) => {
                    let (rho, _) = from(&mine.origin);
                    (rho - r - c, rho + r - c)
                }
                Side::Ring {
                    solid:
                        Solid::Torus {
                            frame: mine,
                            big,
                            r,
                            ..
                        },
                } if along(mine, &frame.w) => {
                    let (rho, up) = from(&mine.origin);
                    if rho > ONE {
                        return none;
                    }
                    let middle = nr * big + nz * up - c;
                    (middle - r, middle + r)
                }
                Side::Smooth {
                    solid:
                        Solid::Pipe {
                            frame: mine,
                            a: long,
                            b: wide,
                            r,
                            ..
                        },
                    ..
                } => {
                    let (mut least, mut most) = (f64::INFINITY, f64::NEG_INFINITY);
                    for k in 0..24 {
                        let (s, co, _) = sincos1(2.0 * PI * k as f64 / 24.0 + 0.1, bd);
                        let gap = b.gap(&mine.world(long * co, wide * s, 0.0), bd);
                        least = min(least, gap);
                        most = max(most, gap);
                    }
                    if most - least <= ONE {
                        (least - r, most + r)
                    } else {
                        none
                    }
                }
                _ => none,
            }
        }
        Side::Sphere { centre, r, .. } => match a {
            Side::Sphere {
                centre: mine, r: s, ..
            } => {
                let off = norm(&less(mine, centre));
                (off - s - r, off + s - r)
            }
            Side::Ring {
                solid: Solid::Torus {
                    frame, big, r: s, ..
                },
            } => {
                let to = less(centre, &frame.origin);
                let up = dot(&to, &frame.w);
                if norm(&less(&to, &scaled(&frame.w, up))) > ONE {
                    return none;
                }
                let off = hypot2(*big, up);
                (off - s - r, off + s - r)
            }
            _ => none,
        },
        _ => none,
    }
}

// ----------------------------------------------------------------------
// The part, as a sum of sides
// ----------------------------------------------------------------------
#[derive(Clone, PartialEq, Eq, Hash)]
enum Made {
    /// Inside a side (or outside it: `!number`).
    Side(i64),
    All(Vec<Made>),
    Any(Vec<Made>),
    Known(bool),
}

fn side_of(n: i64) -> usize {
    (if n >= 0 { n } else { !n }) as usize
}

/// All (`any` false) or any of several, what is known of them left out.
fn joined(parts: impl Iterator<Item = Made>, any: bool) -> Made {
    let mut left = Vec::new();
    for p in parts {
        match p {
            Made::Known(x) if x == any => return Made::Known(any),
            Made::Known(_) => {}
            Made::All(more) if !any => left.extend(more),
            Made::Any(more) if any => left.extend(more),
            p => left.push(p),
        }
    }
    match left.len() {
        0 => Made::Known(!any),
        1 => left.swap_remove(0),
        _ if any => Made::Any(left),
        _ => Made::All(left),
    }
}

impl Made {
    /// The shape where some sides are known: 1 inside, -1 outside.
    fn known(&self, side: &[i8]) -> Made {
        match self {
            Made::Known(x) => Made::Known(*x),
            Made::Side(n) => match side[side_of(*n)] {
                0 => Made::Side(*n),
                x => Made::Known((x > 0) == (*n >= 0)),
            },
            Made::All(parts) => joined(parts.iter().map(|p| p.known(side)), false),
            Made::Any(parts) => joined(parts.iter().map(|p| p.known(side)), true),
        }
    }

    fn named(&self, out: &mut Vec<usize>) {
        match self {
            Made::Known(_) => {}
            Made::Side(n) => out.push(side_of(*n)),
            Made::All(parts) | Made::Any(parts) => parts.iter().for_each(|p| p.named(out)),
        }
    }

    /// Whether it holds a place, of every way of being in and out of the sides named (`k`-th of them inside in the ways
    /// whose number has that bit).
    fn tried(&self, names: &[usize], out: &mut [bool]) {
        match self {
            Made::Known(x) => out.fill(*x),
            Made::Side(n) => {
                let k = names.binary_search(&side_of(*n)).unwrap_or(0);
                for (i, x) in out.iter_mut().enumerate() {
                    *x = ((i >> k) & 1 == 1) == (*n >= 0);
                }
            }
            Made::All(parts) | Made::Any(parts) => {
                let any = matches!(self, Made::Any(_));
                out.fill(!any);
                let mut one = vec![false; out.len()];
                for p in parts {
                    p.tried(names, &mut one);
                    for (x, y) in out.iter_mut().zip(&one) {
                        *x = if any { *x | y } else { *x & y };
                    }
                }
            }
        }
    }
}

/// Whether all is material before the steps, and each step after: whether it adds, and what.
#[derive(Clone, PartialEq, Eq, Hash)]
struct Sum {
    base: bool,
    each: Vec<(bool, Made)>,
}

impl Sum {
    fn left(&self, side: &[i8]) -> Sum {
        let mut found = Sum {
            base: self.base,
            each: Vec::new(),
        };
        for (adds, made) in &self.each {
            match made.known(side) {
                Made::Known(true) => {
                    found = Sum {
                        base: *adds,
                        each: Vec::new(),
                    }
                }
                Made::Known(false) => {}
                now if !found.each.is_empty() || found.base != *adds => {
                    found.each.push((*adds, now));
                }
                _ => {}
            }
        }
        found
    }
}

/// What holds of two or three sides in a cell alone, each by its number and whether inside it (`forge_checks.euler.Here`).
#[derive(Clone, PartialEq, Eq, Hash)]
struct Here {
    one: bool,
    of: Vec<(usize, bool)>,
}

/// The sides the part depends on, each with whether it is inside them (1), outside (-1) or either (0); or, it depending on
/// none, whether all is material; or neither is told.
#[derive(Clone)]
enum Faces {
    Of(Vec<(usize, i8)>),
    All(bool),
    Untold,
}

/// How many times each of several rows add up to nought, the most of them 1.
fn balanced(rows: &[Vec<f64>], size: usize) -> Option<Vec<f64>> {
    let count = rows.len();
    let mut left: Vec<(Vec<f64>, Vec<f64>)> = (0..count)
        .map(|i| {
            (
                rows[i][..size].to_vec(),
                (0..count).map(|j| f64::from(i == j)).collect(),
            )
        })
        .collect();
    let mut done = 0;
    for k in 0..size {
        if done >= count {
            break;
        }
        let mut most = done;
        for i in done + 1..count {
            if left[i].0[k].abs() > left[most].0[k].abs() {
                most = i;
            }
        }
        if left[most].0[k].abs() <= ONE {
            continue;
        }
        left.swap(done, most);
        let (row, of) = left[done].clone();
        for (mine, times) in &mut left[done + 1..] {
            let share = mine[k] / row[k];
            mine.iter_mut().zip(&row).for_each(|(x, y)| *x -= share * y);
            times.iter_mut().zip(&of).for_each(|(x, y)| *x -= share * y);
        }
        done += 1;
    }
    if done != count - 1 {
        return None;
    }
    let times = &left[count - 1].1;
    let size = times.iter().fold(0.0, |m, x| max(m, x.abs()));
    let least = times.iter().fold(f64::INFINITY, |m, x| min(m, x.abs()));
    (least > 1e-7 * size).then(|| times.iter().map(|x| x / size).collect())
}

/// Every way of picking `count` of `n` things, in order.
fn picks(n: usize, count: usize, mut each: impl FnMut(&[usize])) {
    if count > n {
        return;
    }
    let mut at: Vec<usize> = (0..count).collect();
    loop {
        each(&at);
        let Some(k) = (0..count).rev().find(|&k| at[k] != k + n - count) else {
            return;
        };
        at[k] += 1;
        for j in k + 1..count {
            at[j] = at[j - 1] + 1;
        }
    }
}

// ----------------------------------------------------------------------
// The count
// ----------------------------------------------------------------------
#[derive(Clone, Copy)]
struct Cell {
    lo: V3,
    hi: V3,
    times: i64,
    sum: usize,
}

impl Cell {
    fn middle(&self) -> V3 {
        std::array::from_fn(|k| (self.lo[k] + self.hi[k]) / 2.0)
    }

    fn half(&self) -> V3 {
        std::array::from_fn(|k| (self.hi[k] - self.lo[k]) / 2.0)
    }

    fn free(&self) -> [bool; 3] {
        std::array::from_fn(|k| self.hi[k] > self.lo[k])
    }

    fn size(&self) -> usize {
        self.free().iter().filter(|x| **x).count()
    }

    fn key(&self) -> [u64; 7] {
        let bits = |x: f64| (x + 0.0).to_bits();
        [
            bits(self.lo[0]),
            bits(self.lo[1]),
            bits(self.lo[2]),
            bits(self.hi[0]),
            bits(self.hi[1]),
            bits(self.hi[2]),
            self.sum as u64,
        ]
    }
}

/// Why a count wasn't told, and where.
enum Untold {
    Corner(V3),
    TooFine,
    Meets(V3),
    Touch(V3),
}

/// What the part is in some cells, and what is worked out of it once.
struct Known {
    sum: Sum,
    names: Vec<usize>,
    can: Option<Vec<bool>>,
    faces: Option<Faces>,
    more: HashMap<Vec<Here>, Faces>,
    /// Where the planes it depends on all meet, where that makes a corner.
    corner: Option<Option<V3>>,
}

struct Count<'a> {
    sides: &'a [Side],
    turns: Vec<V3>,
    near: f64,
    most: usize,
    total: i64,
    looked: usize,
    left: [Vec<Cell>; 4],
    known: Vec<Known>,
    numbers: HashMap<Sum, usize>,
    folded: HashMap<(usize, u64, u64), usize>,
    marks: Vec<[(u64, u64); 2]>,
    bd: Bounds,
    /// Room for a cell's work.
    status: Vec<i8>,
    ways: Vec<Way>,
}

fn mixed(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

impl<'a> Count<'a> {
    fn new(sides: &'a [Side], size: f64, most: usize) -> Self {
        let mut state = 20_261_230u64;
        Count {
            sides,
            turns: sides.iter().map(Side::turns).collect(),
            near: NEAR * size,
            most,
            total: 0,
            looked: 0,
            left: Default::default(),
            known: Vec::new(),
            numbers: HashMap::new(),
            folded: HashMap::new(),
            marks: sides
                .iter()
                .map(|_| {
                    [
                        (mixed(&mut state), mixed(&mut state)),
                        (mixed(&mut state), mixed(&mut state)),
                    ]
                })
                .collect(),
            bd: bounds(),
            status: vec![0; sides.len()],
            ways: Vec::new(),
        }
    }

    fn number(&mut self, sum: Sum) -> usize {
        if let Some(&found) = self.numbers.get(&sum) {
            return found;
        }
        let mut names = Vec::new();
        sum.each.iter().for_each(|(_, made)| made.named(&mut names));
        names.sort_unstable();
        names.dedup();
        self.known.push(Known {
            sum: sum.clone(),
            names,
            can: None,
            faces: None,
            more: HashMap::new(),
            corner: None,
        });
        self.numbers.insert(sum, self.known.len() - 1);
        self.known.len() - 1
    }

    /// Counts a cell wholly in the material or out of it, or keeps it, with what the part is there.
    fn add(&mut self, cell: &Cell) {
        let (middle, half) = (cell.middle(), cell.half());
        let mut key = (cell.sum, 0u64, 0u64);
        for &n in &self.known[cell.sum].names {
            let side = &self.sides[n];
            let (gap, reach) = (side.gap(&middle, &self.bd), side.reach(&half) + ROOM);
            let s = if gap < -reach {
                1
            } else if gap > reach {
                -1
            } else {
                0
            };
            self.status[n] = s;
            if s != 0 {
                let mark = self.marks[n][usize::from(s > 0)];
                key.1 = key.1.wrapping_add(mark.0);
                key.2 = key.2.wrapping_add(mark.1);
            }
        }
        let sum = match self.folded.get(&key) {
            Some(&found) => found,
            None => {
                let left = self.known[cell.sum].sum.left(&self.status);
                let found = self.number(left);
                self.folded.insert(key, found);
                found
            }
        };
        let size = cell.size();
        let known = &self.known[sum];
        if known.names.is_empty() {
            if known.sum.base {
                self.total += if size.is_multiple_of(2) {
                    cell.times
                } else {
                    -cell.times
                };
            }
        } else {
            self.left[size].push(Cell { sum, ..*cell });
        }
    }

    fn run(&mut self) -> Result<i64, Untold> {
        for size in (0..4).rev() {
            while !self.left[size].is_empty() {
                let cells = once(std::mem::take(&mut self.left[size]));
                self.looked += cells.len();
                if self.looked > self.most {
                    return Err(Untold::TooFine);
                }
                for some in cells.chunks(AT_ONCE) {
                    self.look(some)?;
                }
            }
        }
        Ok(self.total)
    }

    /// Which ways of being in and out of its sides there are places of (`forge_checks.euler._can_be`).
    fn can_be(&self, names: &[usize]) -> Vec<bool> {
        let count = 1usize << names.len();
        let mut can = vec![true; count];
        let bit = |n: usize| names.binary_search(&n).ok();
        let mut families: Vec<Vec<(usize, Vec<f64>)>> = vec![names
            .iter()
            .filter_map(|&n| match &self.sides[n] {
                Side::Flat { n: way, d } => Some((n, vec![way[0], way[1], way[2], -d])),
                _ => None,
            })
            .collect()];
        let mut turned: Vec<usize> = names
            .iter()
            .copied()
            .filter(|&n| matches!(self.sides[n], Side::Turned { .. }))
            .collect();
        while let Some(&first) = turned.first() {
            let Side::Turned { frame, .. } = &self.sides[first] else {
                break;
            };
            let (mut family, mut rest) = (Vec::new(), Vec::new());
            for &n in &turned {
                let Side::Turned {
                    frame: mine,
                    nr,
                    nz,
                    c,
                } = &self.sides[n]
                else {
                    continue;
                };
                let same = dot(&mine.w, &frame.w);
                let to = less(&mine.origin, &frame.origin);
                let up = dot(&to, &frame.w);
                if (same.abs() - 1.0).abs() > ONE || norm(&less(&to, &scaled(&frame.w, up))) > ONE {
                    rest.push(n);
                } else {
                    family.push((n, vec![*nr, same * nz, -c - same * nz * up]));
                }
            }
            for &n in names {
                if let Side::Flat { n: way, d } = &self.sides[n] {
                    let same = dot(way, &frame.w);
                    if (same.abs() - 1.0).abs() <= ONE {
                        family.push((n, vec![0.0, same, dot(&frame.origin, way) - d]));
                    }
                }
            }
            family.push((AXIS, vec![1.0, 0.0, 0.0]));
            families.push(family);
            if rest.len() == turned.len() {
                break;
            }
            turned = rest;
        }
        for family in &families {
            let Some(size) = family.first().map(|(_, row)| row.len() - 1) else {
                continue;
            };
            for many in 2..=size + 1 {
                picks(family.len(), many, |at| {
                    let rows: Vec<Vec<f64>> = at.iter().map(|&k| family[k].1.clone()).collect();
                    let Some(times) = balanced(&rows, size) else {
                        return;
                    };
                    let mut number = 0.0;
                    for (k, row) in times.iter().zip(&rows) {
                        number += k * row[size];
                    }
                    if number.abs() <= 10.0 * ONE {
                        number = 0.0;
                    }
                    // Whether the gap, so many times, is more than nought: outside, or inside where it is taken away.
                    let more = |i: usize| {
                        at.iter().zip(&times).map(move |(&k, &t)| {
                            let inside = bit(family[k].0).is_some_and(|b| (i >> b) & 1 == 1);
                            inside != (t > 0.0)
                        })
                    };
                    for (i, x) in can.iter_mut().enumerate() {
                        if (number <= 0.0 && more(i).all(|m| m))
                            || (number >= 0.0 && more(i).all(|m| !m))
                        {
                            *x = false;
                        }
                    }
                });
            }
        }
        for (i, &a) in names.iter().enumerate() {
            for (j, &b) in names.iter().enumerate() {
                if i == j {
                    continue;
                }
                let (least, most) = between(&self.sides[a], &self.sides[b], &self.bd);
                if most > ONE && least < -ONE {
                    continue;
                }
                for (s, x) in can.iter_mut().enumerate() {
                    let (in_a, in_b) = ((s >> i) & 1 == 1, (s >> j) & 1 == 1);
                    if in_a && ((most <= ONE && !in_b) || (least >= -ONE && in_b)) {
                        *x = false;
                    }
                }
            }
        }
        can
    }

    /// `forge_checks.euler._faces`.
    fn faces_of(&mut self, number: usize, here: &[Here]) -> Faces {
        if self.known[number].names.len() > SIDES {
            return Faces::Untold;
        }
        if self.known[number].can.is_none() {
            let names = self.known[number].names.clone();
            self.known[number].can = Some(self.can_be(&names));
        }
        let known = &self.known[number];
        let names = &known.names;
        let bit = |n: usize| names.binary_search(&n).unwrap_or(0);
        let mut can = known.can.clone().unwrap_or_default();
        for each in here.iter().filter(|h| !h.one) {
            for (i, x) in can.iter_mut().enumerate() {
                if each
                    .of
                    .iter()
                    .all(|&(n, inside)| ((i >> bit(n)) & 1 == 1) == inside)
                {
                    *x = false;
                }
            }
        }
        let count = can.len();
        let mut held = vec![known.sum.base; count];
        let mut now = vec![false; count];
        for (adds, made) in &known.sum.each {
            made.tried(names, &mut now);
            for (x, y) in held.iter_mut().zip(&now) {
                *x = if *adds { *x | y } else { *x & !y };
            }
        }
        let mut found = Vec::new();
        for (k, &n) in names.iter().enumerate() {
            let alike: Vec<(usize, usize)> = here
                .iter()
                .filter(|h| h.one && h.of[0].0 == n)
                .map(|h| (bit(h.of[1].0), bit(h.of[2].0)))
                .collect();
            let (mut only_in, mut only_out) = (false, false);
            for i in (0..count).filter(|i| (i >> k) & 1 == 1) {
                let other = i & !(1 << k);
                if can[i] && can[other] && alike.iter().all(|&(a, b)| (i >> a) & 1 == (i >> b) & 1)
                {
                    only_in |= held[i] && !held[other];
                    only_out |= held[other] && !held[i];
                }
            }
            if only_in || only_out {
                found.push((
                    n,
                    if only_in && only_out {
                        0
                    } else if only_in {
                        1
                    } else {
                        -1
                    },
                ));
            }
        }
        if !found.is_empty() {
            return Faces::Of(found);
        }
        let mut alike = held.iter().zip(&can).filter(|(_, c)| **c).map(|(h, _)| *h);
        match alike.next() {
            Some(first) if alike.all(|x| x == first) => Faces::All(first),
            _ => Faces::Untold,
        }
    }

    fn faces(&mut self, number: usize) -> Faces {
        if let Some(found) = &self.known[number].faces {
            return found.clone();
        }
        let found = self.faces_of(number, &[]);
        self.known[number].faces = Some(found.clone());
        found
    }

    fn faces_here(&mut self, number: usize, here: Vec<Here>) -> Faces {
        if let Some(found) = self.known[number].more.get(&here) {
            return found.clone();
        }
        let found = self.faces_of(number, &here);
        self.known[number].more.insert(here, found.clone());
        found
    }

    /// Counts cells, or adds those to count instead of them.
    fn look(&mut self, cells: &[Cell]) -> Result<(), Untold> {
        let mut left = Vec::new();
        for cell in cells {
            if cell.size() == 0 {
                return Err(Untold::Corner(cell.lo));
            }
            if !self.settled(cell) {
                left.push(*cell);
            }
        }
        if left.is_empty() {
            return Ok(());
        }
        let size = |c: &Cell| greatest(&c.half());
        let least = left.iter().map(size).fold(f64::INFINITY, min);
        if self.looked > MANY || least < FINE * self.near {
            self.touching(&left)?;
        }
        if least < SMALLEST {
            let at = left.iter().find(|c| size(c) == least).map(Cell::middle);
            return Err(Untold::Meets(at.unwrap_or_default()));
        }
        for cell in &left {
            self.cut(cell);
        }
        Ok(())
    }

    fn settled(&mut self, cell: &Cell) -> bool {
        let found = self.faces(cell.sum);
        let of = match &found {
            Faces::Untold => return false,
            Faces::All(_) => return self.told(cell, &found),
            Faces::Of(of) => of,
        };
        let sure = of.iter().all(|f| f.1 != 0);
        if sure && self.told(cell, &found) {
            return true;
        }
        let size = greatest(&cell.half());
        if of.len() >= 2 {
            let many = self.known[cell.sum].names.len() > 2 && (of.len() > 2 || !sure);
            for (within, beside) in [(WIDE * self.near, true), (self.near, false)] {
                if size < within && (many || beside) {
                    let here = if beside {
                        self.beside(cell)
                    } else {
                        self.here(cell)
                    };
                    if here.is_empty() {
                        continue;
                    }
                    let more = self.faces_here(cell.sum, here);
                    let one_way = match &more {
                        Faces::Untold => false,
                        Faces::All(_) => true,
                        Faces::Of(of) => of.iter().all(|f| f.1 != 0),
                    };
                    if one_way && self.told(cell, &more) {
                        return true;
                    }
                }
            }
        }
        cell.size() == 3 && self.corner(cell, of)
    }

    /// Counts a cell whose material goes one way, by the sides it depends on there; whether it does.
    fn told(&mut self, cell: &Cell, found: &Faces) -> bool {
        match found {
            Faces::Untold => false,
            Faces::All(material) => {
                if *material {
                    self.total += if cell.size().is_multiple_of(2) {
                        cell.times
                    } else {
                        -cell.times
                    };
                }
                true
            }
            Faces::Of(of) => match self.one_way(cell, of) {
                Some(way) => {
                    self.leave(cell, &way);
                    true
                }
                None => false,
            },
        }
    }

    /// A way every side of the part faces along in a cell, where one is found.
    fn one_way(&mut self, cell: &Cell, of: &[(usize, i8)]) -> Option<V3> {
        let (middle, half) = (cell.middle(), cell.half());
        let free = cell.free().map(f64::from);
        let mut ways = std::mem::take(&mut self.ways);
        ways.clear();
        for &(n, sign) in of {
            let from = ways.len();
            self.sides[n].ways(&middle, &half, &self.bd, &mut ways);
            for way in &mut ways[from..] {
                let v: V3 = std::array::from_fn(|k| f64::from(sign) * way.0[k] * free[k]);
                let size = norm(&v);
                *way = if size > 1e-9 {
                    (over(v, size), way.1 / size)
                } else {
                    (v, 1.0)
                };
            }
        }
        let found = facing(&ways, &free);
        self.ways = ways;
        found
    }

    /// Adds the faces, edges and corner a cell is left by, going one way, each counted against.
    fn leave(&mut self, cell: &Cell, way: &V3) {
        let free = cell.free();
        for pick in 1..8 {
            let gone = |k: usize| (pick >> k) & 1 == 1;
            if (0..3).any(|k| gone(k) && !free[k]) {
                continue;
            }
            let mut face = Cell {
                times: -cell.times,
                ..*cell
            };
            for k in (0..3).filter(|&k| gone(k)) {
                let end = if way[k] >= 0.0 {
                    cell.hi[k]
                } else {
                    cell.lo[k]
                };
                (face.lo[k], face.hi[k]) = (end, end);
            }
            self.add(&face);
        }
    }

    /// Adds a cell cut in two along the axis that helps most, and the face between.
    fn cut(&mut self, cell: &Cell) {
        let half = cell.half();
        let mut helps = [1e-3; 3];
        let mut more = |n: usize| {
            for k in 0..3 {
                helps[k] = max(helps[k], self.turns[n][k] + 1e-3);
            }
        };
        match &self.known[cell.sum].faces {
            Some(Faces::Of(of)) if of.iter().all(|f| f.1 != 0) => of.iter().for_each(|f| more(f.0)),
            _ => self.known[cell.sum].names.iter().for_each(|&n| more(n)),
        }
        let mut axis = 0;
        for k in 1..3 {
            if half[k] * helps[k] > half[axis] * helps[axis] {
                axis = k;
            }
        }
        let at = cell.lo[axis] + CUT * (cell.hi[axis] - cell.lo[axis]);
        let (mut below, mut above, mut between) = (*cell, *cell, *cell);
        below.hi[axis] = at;
        above.lo[axis] = at;
        (between.lo[axis], between.hi[axis]) = (at, at);
        for each in [below, above, between] {
            self.add(&each);
        }
    }

    /// `forge_checks.euler._beside`: which of a cell's sides run beside another all over it.
    fn beside(&mut self, cell: &Cell) -> Vec<Here> {
        let (middle, half) = (cell.middle(), cell.half());
        let long = norm(&half);
        let mut room = std::mem::take(&mut self.ways);
        let of: Vec<(usize, f64, Way)> = self.known[cell.sum]
            .names
            .iter()
            .filter(|&&n| !self.sides[n].outline())
            .map(|&n| {
                let side = &self.sides[n];
                (
                    n,
                    side.gap(&middle, &self.bd),
                    side.one(&middle, &half, &self.bd, &mut room),
                )
            })
            .collect();
        self.ways = room;
        let mut found = Vec::new();
        for (i, (a, p, (u, r))) in of.iter().enumerate() {
            for (b, q, (v, s)) in &of[i + 1..] {
                for turn in [1.0, -1.0] {
                    let apart = p - turn * q;
                    let most = (norm(&less(u, &scaled(v, turn))) + r + s) * long + ROOM;
                    if apart > most {
                        found.push(Here {
                            one: false,
                            of: vec![(*a, true), (*b, turn < 0.0)],
                        });
                    }
                    if apart < -most {
                        found.push(Here {
                            one: false,
                            of: vec![(*a, false), (*b, turn > 0.0)],
                        });
                    }
                }
            }
        }
        found
    }

    /// `forge_checks.euler._here`: what holds of a cell's sides there alone.
    fn here(&mut self, cell: &Cell) -> Vec<Here> {
        let (middle, half) = (cell.middle(), cell.half());
        let names = &self.known[cell.sum].names;
        let curved: Vec<usize> = names
            .iter()
            .copied()
            .filter(|&n| !self.sides[n].flat())
            .collect();
        let mut found = Vec::new();
        for &k in names {
            let Side::Flat { n: way, .. } = &self.sides[k] else {
                continue;
            };
            if curved.len() < 2 {
                break;
            }
            let gaps: Vec<[f64; TRIED.len()]> = {
                let places = TRIED.map(|t| {
                    let x: V3 = std::array::from_fn(|a| middle[a] + t[a] * half[a]);
                    let gap = self.sides[k].gap(&x, &self.bd);
                    less(&x, &scaled(way, gap))
                });
                curved
                    .iter()
                    .map(|&n| places.map(|x| self.sides[n].gap(&x, &self.bd)))
                    .collect()
            };
            for i in 0..curved.len() {
                for j in i + 1..curved.len() {
                    if gaps[i]
                        .iter()
                        .zip(&gaps[j])
                        .all(|(p, q)| (p - q).abs() <= ONE)
                    {
                        found.push(Here {
                            one: true,
                            of: vec![(k, true), (curved[i], true), (curved[j], true)],
                        });
                    }
                }
            }
        }
        let mut room = std::mem::take(&mut self.ways);
        let of: Vec<(usize, Way)> = names
            .iter()
            .filter(|&&n| !self.sides[n].outline())
            .map(|&n| (n, self.sides[n].one(&middle, &half, &self.bd, &mut room)))
            .collect();
        self.ways = room;
        for i in 0..of.len() {
            for j in i + 1..of.len() {
                for k in j + 1..of.len() {
                    let three = [&of[i], &of[j], &of[k]];
                    if three.iter().any(|t| !self.sides[t.0].flat()) {
                        self.through_one(three, &middle, &half, &mut found);
                    }
                }
            }
        }
        found
    }

    /// `forge_checks.euler._through_one`: three sides through one line.
    fn through_one(
        &self,
        three: [&(usize, Way); 3],
        middle: &V3,
        half: &V3,
        found: &mut Vec<Here>,
    ) {
        let [(na, (a, sa)), (nb, (b, sb)), (nc, (c, sc))] = three;
        let line = cross(a, b);
        let size = norm(&line);
        if !(size > 0.05 && max(max(*sa, *sb), *sc) < 0.2) {
            return;
        }
        let gap = |n: usize, x: &V3| self.sides[n].gap(x, &self.bd);
        let (u, w) = (
            over(cross(b, &line), size * size),
            over(cross(a, &line), size * size),
        );
        for share in [0.0, 0.8, -0.8] {
            let mut x = plus(middle, &scaled(&line, share * norm(half) / size));
            let (mut p, mut q) = (0.0, 0.0);
            for _ in 0..14 {
                (p, q) = (gap(*na, &x), gap(*nb, &x));
                if max(p.abs(), q.abs()) <= 1e-13 {
                    break;
                }
                x = std::array::from_fn(|k| x[k] - (p * u[k] - q * w[k]));
            }
            if !(max(p.abs(), q.abs()) <= ONE && gap(*nc, &x).abs() <= 3.0 * ONE) {
                return;
            }
        }
        let k = dot(&cross(c, b), &line) / (size * size);
        let m = dot(&cross(a, c), &line) / (size * size);
        let off = k.abs() * sa + m.abs() * sb + sc;
        if !(4.0 * off < size * min(min(k.abs(), m.abs()), 1.0)) || k == 0.0 || m == 0.0 {
            return;
        }
        let one = [(*na, k < 0.0), (*nb, m < 0.0), (*nc, true)];
        found.push(Here {
            one: false,
            of: one.to_vec(),
        });
        found.push(Here {
            one: false,
            of: one.iter().map(|&(n, inside)| (n, !inside)).collect(),
        });
    }

    /// Counts a cell that a corner of the part is in, where the sides it depends on all meet in one point; whether one is.
    fn corner(&mut self, cell: &Cell, of: &[(usize, i8)]) -> bool {
        let Some(at) = self.cornered(cell, of) else {
            return false;
        };
        if of.len() > 3 && !of.iter().all(|f| self.sides[f.0].flat()) {
            let (air, material) = self.round_it(cell, &at, of);
            if !(air && material) {
                // (No corner of the part's: not told, or all of it alike.)
                return air != material && self.told(cell, &Faces::All(material));
            }
        }
        self.total += cell.times;
        for which in 1..27usize {
            let mut face = Cell {
                times: -cell.times,
                ..*cell
            };
            for (k, end) in [which % 3, which / 3 % 3, which / 9]
                .into_iter()
                .enumerate()
            {
                match end {
                    1 => face.hi[k] = cell.lo[k],
                    2 => face.lo[k] = cell.hi[k],
                    _ => {}
                }
            }
            self.add(&face);
        }
        true
    }

    /// `forge_checks.euler._round_it`: whether there is air round a place several sides meet in, and material; neither where
    /// that isn't told.
    fn round_it(&mut self, cell: &Cell, at: &V3, of: &[(usize, i8)]) -> (bool, bool) {
        let names = self.known[cell.sum].names.clone();
        let mut by = Vec::new();
        self.status.fill(0);
        for &n in &names {
            let gap = self.sides[n].gap(at, &self.bd);
            if gap.abs() <= ONE {
                by.push((n, 1i8));
            } else {
                self.status[n] = if gap < 0.0 { 1 } else { -1 };
            }
        }
        let same = by.len() == of.len() && by.iter().all(|b| of.iter().any(|f| f.0 == b.0));
        if !same && self.cornered(cell, &by).is_none() {
            return (false, false);
        }
        let mut room = Vec::new();
        let normals: Vec<V3> = by
            .iter()
            .map(|b| self.sides[b.0].one(at, &[0.0; 3], &self.bd, &mut room).0)
            .collect();
        let (mut air, mut material) = (false, false);
        for row in round_a_point(&normals, &self.bd) {
            for (k, b) in by.iter().enumerate() {
                self.status[b.0] = if (row >> k) & 1 == 1 { 1 } else { -1 };
            }
            if self.known[cell.sum].sum.left(&self.status).base {
                material = true;
            } else {
                air = true;
            }
        }
        (air, material)
    }

    /// `forge_checks.euler._corners`: where some sides all meet in a cell, square enough to each other.
    fn cornered(&mut self, cell: &Cell, of: &[(usize, i8)]) -> Option<V3> {
        let flat = of.iter().filter(|f| self.sides[f.0].flat()).count();
        if of.len() < 3 || (flat != of.len() && of.len() > CORNERED) {
            return None;
        }
        if flat == of.len() {
            if self.known[cell.sum].corner.is_none() {
                self.known[cell.sum].corner = Some(self.planes_meet(of));
            }
            let at = self.known[cell.sum].corner.flatten()?;
            return (0..3)
                .all(|k| at[k] > cell.lo[k] + ROOM && at[k] < cell.hi[k] - ROOM)
                .then_some(at);
        }
        let (middle, half) = (cell.middle(), cell.half());
        let mut room = std::mem::take(&mut self.ways);
        let each: Vec<(usize, Way)> = of
            .iter()
            .map(|f| {
                let side = &self.sides[f.0];
                (f.0, side.one(&middle, &half, &self.bd, &mut room))
            })
            .collect();
        self.ways = room;
        let mut threes = Vec::new();
        picks(each.len(), 3, |at| {
            let three = [&each[at[0]], &each[at[1]], &each[at[2]]];
            let size = square(&three.map(|t| t.1 .0)).abs();
            let spread = max(max(three[0].1 .1, three[1].1 .1), three[2].1 .1);
            threes.push((three, size, size > APART && spread < 0.05 * size));
        });
        let mut best: Option<usize> = None;
        for (k, t) in threes.iter().enumerate() {
            if t.2 && best.is_none_or(|b| t.1 > threes[b].1) {
                best = Some(k);
            }
        }
        let best = best?;
        let three = threes[best].0;
        let n = three.map(|t| t.1 .0);
        let mut x = middle;
        for _ in 0..12 {
            let gaps = three.map(|t| self.sides[t.0].gap(&x, &self.bd));
            x = less(&x, &meeting(&n, &gaps));
        }
        let held = each
            .iter()
            .all(|t| self.sides[t.0].gap(&x, &self.bd).abs() <= ONE)
            && (0..3).all(|k| (x[k] - middle[k]).abs() < half[k] - 10.0 * ONE)
            && threes.iter().filter(|t| !t.2).all(|t| {
                let mut held = Vec::new();
                self.through_one(t.0, &middle, &half, &mut held);
                !held.is_empty()
            });
        held.then_some(x)
    }

    /// Where any number of planes all meet in one point.
    fn planes_meet(&self, of: &[(usize, i8)]) -> Option<V3> {
        let planes: Vec<(V3, f64)> = of
            .iter()
            .filter_map(|f| match &self.sides[f.0] {
                Side::Flat { n, d } => Some((*n, *d)),
                _ => None,
            })
            .collect();
        let mut most = ([[0.0; 3]; 3], [0.0; 3], -1.0);
        picks(planes.len(), 3, |at| {
            let n = [planes[at[0]].0, planes[at[1]].0, planes[at[2]].0];
            let size = square(&n).abs();
            if size > most.2 {
                most = (n, [planes[at[0]].1, planes[at[1]].1, planes[at[2]].1], size);
            }
        });
        if most.2 < APART {
            return None;
        }
        let at = meeting(&most.0, &most.1);
        planes
            .iter()
            .all(|(n, d)| (dot(n, &at) - d).abs() <= ONE)
            .then_some(at)
    }

    /// Says so where two of the part's surfaces touch in one of the smallest of some cells.
    fn touching(&mut self, cells: &[Cell]) -> Result<(), Untold> {
        let mut order: Vec<usize> = (0..cells.len()).collect();
        let size: Vec<f64> = cells.iter().map(|c| greatest(&c.half())).collect();
        order.sort_by(|&a, &b| size[a].total_cmp(&size[b]));
        for &k in order.iter().take(12) {
            if !(size[k] < self.near) {
                continue;
            }
            let Faces::Of(of) = self.faces(cells[k].sum) else {
                continue;
            };
            let whole: Vec<(usize, i8)> = of
                .iter()
                .copied()
                .filter(|f| f.1 != 0 && !self.sides[f.0].outline())
                .collect();
            let (middle, half) = (cells[k].middle(), cells[k].half());
            for (i, &(a, s)) in whole.iter().enumerate() {
                for &(b, t) in &whole[i + 1..] {
                    let (one, other) = (&self.sides[a], &self.sides[b]);
                    if let Some(at) = touch(one, other, &middle, s == t, &self.bd) {
                        if (0..3).all(|k| (at[k] - middle[k]).abs() <= 2.0 * half[k] + ROOM) {
                            return Err(Untold::Touch(at));
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

/// `forge_checks.euler._round_a_point`: every way of being inside (its bit set) or outside some planes through one point
/// that there is a place of.
fn round_a_point(normals: &[V3], bd: &Bounds) -> Vec<u32> {
    let mut found = Vec::new();
    for (i, n) in normals.iter().enumerate() {
        for m in &normals[i + 1..] {
            let line = cross(n, m);
            let size = norm(&line);
            if size <= 1e-6 {
                continue;
            }
            for sign in [1.0, -1.0] {
                let ray = scaled(&line, sign / size);
                let e = over(*n, norm(n));
                let f = cross(&ray, &e);
                let on = |k: &V3| dot(k, &ray).abs() <= 1e-6;
                // Where each side through the line leaves it, and half way between each and the next.
                let mut turn: Vec<f64> = normals
                    .iter()
                    .filter(|k| on(k))
                    .flat_map(|k| {
                        let t = atan2_1(-dot(k, &e), dot(k, &f));
                        [modulo(t, 2.0 * PI), modulo(t + PI, 2.0 * PI)]
                    })
                    .collect();
                turn.sort_by(f64::total_cmp);
                for (k, t) in turn.iter().enumerate() {
                    let next = turn.get(k + 1).copied().unwrap_or(turn[0] + 2.0 * PI);
                    let (s, c, _) = sincos1((t + next) / 2.0, bd);
                    let way = plus(&scaled(&e, c), &scaled(&f, s));
                    let mut row = 0u32;
                    for (b, k) in normals.iter().enumerate() {
                        let inside = if on(k) { dot(k, &way) } else { dot(k, &ray) } < 0.0;
                        row |= u32::from(inside) << b;
                    }
                    if !found.contains(&row) {
                        found.push(row);
                    }
                }
            }
        }
    }
    found
}

/// `forge_checks.euler._touch`: where two sides touch near a place, facing against each other (`alike`: the part is
/// inside both or outside both).
fn touch(a: &Side, b: &Side, near: &V3, alike: bool, bd: &Bounds) -> Option<V3> {
    let mut room = Vec::new();
    let mut way = |side: &Side, x: &V3| -> V3 {
        room.clear();
        side.ways(x, &[0.0; 3], bd, &mut room);
        room.first().map_or([0.0; 3], |w: &Way| w.0)
    };
    let mut on = |mut x: V3| -> V3 {
        for _ in 0..3 {
            x = less(&x, &scaled(&way(a, &x), a.gap(&x, bd)));
        }
        x
    };
    let mut held = Vec::new();
    let mut grows = |x: &V3| -> V3 {
        held.clear();
        a.ways(x, &[0.0; 3], bd, &mut held);
        let n = held.first().map_or([0.0; 3], |w: &Way| w.0);
        held.clear();
        b.ways(x, &[0.0; 3], bd, &mut held);
        let m = held.first().map_or([0.0; 3], |w: &Way| w.0);
        less(&m, &scaled(&n, dot(&m, &n)))
    };
    let mut x = on(*near);
    let mut slope = grows(&x);
    for _ in 0..12 {
        let size = norm(&slope);
        if size <= 1e-9 {
            break;
        }
        let go = over(slope, size);
        let step = 1e-3 * min(1.0, 100.0 * size);
        let back = on(less(&x, &scaled(&go, step)));
        let rate = (size - dot(&grows(&back), &go)) / step;
        if !(rate.abs() > 1e-9 && size / rate.abs() <= 1.0) {
            return None;
        }
        x = on(less(&x, &scaled(&go, size / rate)));
        slope = grows(&x);
    }
    let touches = a.gap(&x, bd).abs() <= ONE && b.gap(&x, bd).abs() <= ONE && norm(&slope) <= 1e-6;
    (touches && (dot(&way(a, &x), &way(b, &x)) > 0.0) != alike).then_some(x)
}

/// A way that goes along each of some, more than by how far any it stands for is from it.
fn facing(ways: &[Way], free: &V3) -> Option<V3> {
    if ways.iter().any(|w| w.1 >= 1.0) {
        return None;
    }
    let mut v = [0.0; 3];
    for (way, _) in ways {
        v = plus(&v, way);
    }
    if ways.is_empty() {
        return Some(v);
    }
    for _ in 0..STEPS {
        let long = norm(&v);
        v = if long > 1e-9 {
            over(v, long)
        } else {
            over(*free, 3f64.sqrt())
        };
        let (mut least, mut first) = (f64::INFINITY, 0);
        for (k, (way, spread)) in ways.iter().enumerate() {
            let along = dot(way, &v) - spread;
            if along < least {
                (least, first) = (along, k);
            }
        }
        if least > LEAST {
            return Some(v);
        }
        // Towards the one it faces along the least, as far as that takes (the perceptron's step).
        v = plus(&v, &scaled(&ways[first].0, 0.02 - least));
    }
    narrow(ways, free)
}

/// `forge_checks.euler._narrow`: the same looked for whole, among the ways that go along none against it.
fn narrow(ways: &[Way], free: &V3) -> Option<V3> {
    let size = free[0] + free[1] + free[2];
    if ways.len() > MOST_WAYS || size < 2.0 {
        return None;
    }
    let mut middle = [0.0; 3];
    let mut try_edge = |edge: V3| {
        let long = norm(&edge);
        if !(long > 1e-9) {
            return;
        }
        let edge = over(edge, long);
        for sign in [1.0, -1.0] {
            let e = scaled(&edge, sign);
            if ways.iter().all(|(n, _)| dot(&e, n) >= -1e-9) {
                middle = plus(&middle, &e);
            }
        }
    };
    if size == 2.0 {
        let out: V3 = std::array::from_fn(|k| 1.0 - free[k]);
        for (n, _) in ways {
            try_edge(cross(n, &out));
        }
    } else {
        for (i, (n, _)) in ways.iter().enumerate() {
            for (m, _) in &ways[i + 1..] {
                try_edge(cross(n, m));
            }
        }
    }
    let long = norm(&middle);
    let v = over(middle, if long > 1e-9 { long } else { 1.0 });
    let least = ways
        .iter()
        .map(|(n, off)| dot(n, &v) - off)
        .fold(f64::INFINITY, min);
    (least > LEAST).then_some(v)
}

/// Each cell once, its times added up; none counted no times.
fn once(mut cells: Vec<Cell>) -> Vec<Cell> {
    cells.sort_unstable_by_key(Cell::key);
    let mut found: Vec<Cell> = Vec::with_capacity(cells.len());
    for cell in cells {
        match found.last_mut() {
            Some(last) if last.key() == cell.key() => last.times += cell.times,
            _ => found.push(cell),
        }
    }
    found.retain(|c| c.times != 0);
    found
}

// ----------------------------------------------------------------------
// What is handed over
// ----------------------------------------------------------------------
impl Reader<'_> {
    fn side(&mut self) -> Side {
        match self.int() {
            0 => Side::Flat {
                n: self.some(),
                d: self.float(),
            },
            1 => Side::Turned {
                frame: self.frame(),
                nr: self.float(),
                nz: self.float(),
                c: self.float(),
            },
            2 => {
                let solid = self.solid();
                let (centre, r) = match &solid {
                    Solid::Ball { centre, r } => (*centre, *r),
                    _ => {
                        self.bad = true;
                        ([0.0; 3], 1.0)
                    }
                };
                Side::Sphere { solid, centre, r }
            }
            3 => {
                let solid = self.solid();
                self.bad |= !matches!(solid, Solid::Torus { .. });
                Side::Ring { solid }
            }
            4 => {
                let solid = self.solid();
                self.bad |= !matches!(solid, Solid::Pipe { .. });
                Side::Smooth {
                    solid,
                    most: self.float(),
                }
            }
            5 => {
                let (frame, shape) = (self.frame(), self.shape());
                let bend = match shape.outline {
                    Outline::Oval(a, b) => a / (b * b),
                    _ => {
                        self.bad = true;
                        1.0
                    }
                };
                Side::Oval { frame, shape, bend }
            }
            6 => {
                let (frame, shape) = (self.frame(), self.shape());
                self.bad |= !matches!(shape.outline, Outline::Letters(_));
                Side::Outline { frame, shape }
            }
            _ => {
                self.bad = true;
                Side::Flat {
                    n: [0.0; 3],
                    d: 0.0,
                }
            }
        }
    }

    fn made(&mut self, sides: usize, deep: usize) -> Made {
        if deep > 200 || self.bad {
            self.bad = true;
            return Made::Known(false);
        }
        match self.int() {
            0 => {
                let n = self.int();
                self.bad |= side_of(n) >= sides;
                Made::Side(n)
            }
            kind @ (1 | 2) => {
                let many = self.count();
                let mut parts = Vec::new();
                for _ in 0..many {
                    parts.push(self.made(sides, deep + 1));
                    if self.bad {
                        break;
                    }
                }
                if kind == 1 {
                    Made::All(parts)
                } else {
                    Made::Any(parts)
                }
            }
            _ => Made::Known(self.int() != 0),
        }
    }
}

guarded! {
/// The Euler number of what some steps make within a box (`forge_checks.euler.euler`, one try of it): the sides and the
/// steps as it writes them, the box's ends, the part's size and the most cells to look at. Put in `found`: the number and
/// how many cells were looked at; in `at`, where it isn't told. 0 where it is told; 1, a corner of the cells lies on the
/// surface; 2, too many cells; 3, what meets there isn't told; 4, two surfaces touch there; -1, it can't be read.
#[no_mangle]
pub unsafe extern "C" fn feul_count(
    ints: *const i64,
    ni: usize,
    floats: *const f64,
    nf: usize,
    ends: *const f64,
    size: f64,
    most: usize,
    found: *mut i64,
    at: *mut f64,
) -> i64 {
    let mut from = Reader {
        ints: slice::from_raw_parts(ints, ni),
        floats: slice::from_raw_parts(floats, nf),
        i: 0,
        f: 0,
        bad: false,
    };
    let sides: Vec<Side> = (0..from.count()).map(|_| from.side()).collect();
    let each = (0..from.count())
        .map(|_| (from.int() != 0, from.made(sides.len(), 0)))
        .collect();
    if from.bad || from.i != ni || from.f != nf {
        return -1;
    }
    let ends = points(ends, 2);
    let mut count = Count::new(&sides, size, most);
    let all = Sum { base: false, each }.left(&vec![0; sides.len()]);
    let sum = count.number(all);
    count.add(&Cell {
        lo: ends[0],
        hi: ends[1],
        times: 1,
        sum,
    });
    let said = count.run();
    let found = slice::from_raw_parts_mut(found, 2);
    found[1] = count.looked as i64;
    let (code, place) = match said {
        Ok(total) => {
            found[0] = total;
            return 0;
        }
        Err(Untold::Corner(p)) => (1, p),
        Err(Untold::TooFine) => (2, [0.0; 3]),
        Err(Untold::Meets(p)) => (3, p),
        Err(Untold::Touch(p)) => (4, p),
    };
    slice::from_raw_parts_mut(at, 3).copy_from_slice(&place);
    code
}
}
