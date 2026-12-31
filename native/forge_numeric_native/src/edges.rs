//! The edges of the spec's own shape: `forge_checks.edges`, compiled (V2-stage4b-0d1.md, 16; V2-stage4b-0d2.md, 4).
//!
//! The Python says what is found and why none is missed; this does the same, a cell at a time. The sides (and a plane
//! across each corner of a letters' outline, after them) and the steps come written by the Python.

use std::collections::BTreeMap;

use super::super::super::asin1;
use super::*;

const SQUARE: f64 = 1e-6;
const TURNS: f64 = 0.3;
const WAYS: usize = 720;
const ROUND_IT: usize = 360;
const RINGS: [f64; 4] = [1.0, 0.1, 0.01, 0.001];
const CORNER: f64 = 0.005;
const TINY: f64 = 1e-3;
const BAND: f64 = 1e-6;
const ALONG: f64 = 4.0;
const OFF: f64 = 1e-3;
const LOOKED: usize = 4000;

/// Why the edges weren't told (`forge_checks.edges._WHY`), and where.
type Why = (i64, V3);

fn why(from: Untold) -> Why {
    match from {
        Untold::Corner(p) => (1, p),
        Untold::TooFine => (2, [0.0; 3]),
        Untold::Meets(p) => (3, p),
        Untold::Touch(p) => (4, p),
    }
}

#[derive(Clone)]
struct Corner {
    at: V3,
    sides: Vec<usize>,
}

/// How the part lies round an edge: which way it turns (0 smooth, 1 outside, 2 inside), its two faces' sides, the angle
/// between their normals, and whether each side's own way out is the material's.
type Turn = (i64, [usize; 2], f64, [bool; 2]);

#[derive(Clone)]
struct Edge {
    faces: [usize; 2],
    through: Vec<usize>,
    turn: i64,
    angle: f64,
    points: Vec<V3>,
    closed: bool,
    ends: Option<[usize; 2]>,
    out: [bool; 2],
}

fn apart(a: &V3, b: &V3) -> f64 {
    let d = less(a, b);
    max(max(d[0].abs(), d[1].abs()), d[2].abs())
}

/// Whether two places are one corner (`forge_checks.edges._Walk._same`).
fn same(a: &Corner, b: &Corner) -> bool {
    let within = |a: &Corner, b: &Corner| a.sides.iter().all(|n| b.sides.contains(n));
    apart(&a.at, &b.at)
        <= if within(a, b) || within(b, a) {
            1e-3
        } else {
            1e-6
        }
}

fn unit(a: &V3) -> V3 {
    over(*a, norm(a))
}

/// A way square to another.
fn aside_of(way: &V3) -> V3 {
    let mut k = 0;
    for j in 1..3 {
        if way[j].abs() < way[k].abs() {
            k = j;
        }
    }
    let axis: V3 = std::array::from_fn(|j| f64::from(j == k));
    unit(&cross(way, &axis))
}

impl Side {
    /// The way it faces at a place on it, or by it.
    fn facing(&self, p: &V3, bd: &Bounds) -> V3 {
        if let Side::Outline { frame, shape } = self {
            let (a, b, _) = frame.local(p);
            let (_, _, _, n, m) = shape.edge(a, b, bd);
            return frame.turn(n, m, 0.0);
        }
        let mut room = Vec::new();
        self.ways(p, &[0.0; 3], bd, &mut room);
        room.first().map_or([0.0; 3], |w: &Way| w.0)
    }
}

/// A place moved onto the curve two sides cross in, square to it: their normals nearly `u` and `v` there; and whether it
/// got there (`forge_checks.edges._onto`).
fn onto(a: &Side, b: &Side, u: &V3, v: &V3, mut x: V3, bd: &Bounds) -> (V3, bool) {
    let line = cross(u, v);
    let size = dot(&line, &line);
    let (p, q) = (over(cross(v, &line), size), over(cross(&line, u), size));
    let (mut g, mut h) = (a.gap(&x, bd), b.gap(&x, bd));
    for _ in 0..16 {
        if max(g.abs(), h.abs()) <= 1e-13 {
            break;
        }
        x = std::array::from_fn(|k| x[k] - (g * p[k] + h * q[k]));
        (g, h) = (a.gap(&x, bd), b.gap(&x, bd));
    }
    (x, max(g.abs(), h.abs()) <= 1e-9)
}

/// Whether two sides that touch at a place touch all along a line through it (`forge_checks.edges._along_a_line`).
fn along_a_line(a: &Side, b: &Side, at: &V3, bd: &Bounds) -> bool {
    let on = |mut x: V3| {
        for _ in 0..3 {
            x = less(&x, &scaled(&a.facing(&x, bd), a.gap(&x, bd)));
        }
        x
    };
    let turned = |x: &V3| {
        let (n, m) = (a.facing(x, bd), b.facing(x, bd));
        less(&m, &scaled(&n, dot(&m, &n)))
    };
    let n = a.facing(at, bd);
    let e = aside_of(&n);
    let f = cross(&n, &e);
    let by = |way: &V3| {
        let p = over(turned(&on(plus(at, &scaled(way, OFF)))), OFF);
        (dot(&e, &p), dot(&f, &p))
    };
    let ((s, t), (u, v)) = (by(&e), by(&f));
    let (first, then) = (max(s.abs(), t.abs()), max(u.abs(), v.abs()));
    let most = max(first, then);
    if most > 1e-9 && (s * v - t * u).abs() > 1e-5 * most * most {
        return false;
    }
    // Square to the way it turns the most.
    let line = if first >= then {
        plus(&scaled(&e, -t), &scaled(&f, s))
    } else {
        plus(&scaled(&e, -v), &scaled(&f, u))
    };
    let size = norm(&line);
    let way = if size > 1e-9 { over(line, size) } else { e };
    let y = on(plus(at, &scaled(&way, 10.0 * OFF)));
    b.gap(&y, bd).abs() <= 1e-9
}

/// Where a side touches the curve two more cross in without going through it (`forge_checks.edges._brushed`).
fn brushed(a: &Side, b: &Side, c: &Side, near: &V3, bd: &Bounds) -> Option<V3> {
    let on = |x: V3| onto(a, b, &a.facing(&x, bd), &b.facing(&x, bd), x, bd).0;
    let grows = |x: &V3| {
        let way = unit(&cross(&a.facing(x, bd), &b.facing(x, bd)));
        (dot(&c.facing(x, bd), &way), way)
    };
    let mut x = on(*near);
    for _ in 0..12 {
        let (slope, way) = grows(&x);
        if slope.abs() <= 1e-9 {
            break;
        }
        let step = 1e-3 * min(1.0, 100.0 * slope.abs());
        let rate = (slope - grows(&on(less(&x, &scaled(&way, step)))).0) / step;
        if !(rate.abs() > 1e-9 && (slope / rate).abs() <= 1.0) {
            return None;
        }
        x = on(less(&x, &scaled(&way, slope / rate)));
    }
    (grows(&x).0.abs() <= 1e-6 && c.gap(&x, bd).abs() <= BAND).then_some(x)
}

/// Whether sides that all go through a place all go on through a curve there (`forge_checks.edges._goes_on`).
fn goes_on(sides: &[&Side], at: &V3, far: f64, bd: &Bounds) -> bool {
    let ways: Vec<V3> = sides.iter().map(|s| s.facing(at, bd)).collect();
    let (a, b) = squarest(&ways);
    let line = cross(&ways[a], &ways[b]);
    let size = norm(&line);
    if !(size > 1e-2) {
        return false;
    }
    [far, -far].iter().all(|f| {
        let from = plus(at, &scaled(&line, f / size));
        let (y, _) = onto(sides[a], sides[b], &ways[a], &ways[b], from, bd);
        sides.iter().all(|s| s.gap(&y, bd).abs() <= 3.0 * ONE)
    })
}

/// The two of some ways the most square to each other (the first of them alike).
fn squarest(ways: &[V3]) -> (usize, usize) {
    let mut best = (0, 1, -1.0);
    for i in 0..ways.len() {
        for j in i + 1..ways.len() {
            let size = norm(&cross(&ways[i], &ways[j]));
            if size > best.2 {
                best = (i, j, size);
            }
        }
    }
    (best.0, best.1)
}

// ----------------------------------------------------------------------
// What meets in each cell
// ----------------------------------------------------------------------
/// `forge_checks.edges._Meets`.
struct Meets<'a> {
    count: Count<'a>,
    /// By a letters' outline's number, where it turns a corner (in its frame).
    folds: Vec<Vec<[f64; 2]>>,
    /// A place on some curve in each cell one goes through.
    curves: Vec<V3>,
    corners: Vec<Corner>,
    touches: Vec<Corner>,
}

impl<'a> Meets<'a> {
    fn fold(&self, n: usize) -> bool {
        !self.folds[n].is_empty()
    }

    fn run(&mut self) -> Result<(), Why> {
        while !self.count.left[3].is_empty() {
            let cells = std::mem::take(&mut self.count.left[3]);
            self.count.looked += cells.len();
            if self.count.looked > self.count.most {
                return Err(why(Untold::TooFine));
            }
            for cell in &cells {
                if self.look(cell)? {
                    continue;
                }
                if greatest(&cell.half()) < SMALLEST {
                    return Err(why(Untold::Meets(cell.middle())));
                }
                self.cut(cell);
            }
        }
        Ok(())
    }

    /// Adds a cell cut in two along the axis that helps most.
    fn cut(&mut self, cell: &Cell) {
        let half = cell.half();
        let mut helps = [1e-3; 3];
        for &n in &self.count.known[cell.sum].names {
            for (h, t) in helps.iter_mut().zip(&self.count.turns[n]) {
                *h = max(*h, t + 1e-3);
            }
        }
        let mut axis = 0;
        for k in 1..3 {
            if half[k] * helps[k] > half[axis] * helps[axis] {
                axis = k;
            }
        }
        let at = cell.lo[axis] + CUT * (cell.hi[axis] - cell.lo[axis]);
        let (mut below, mut above) = (*cell, *cell);
        below.hi[axis] = at;
        above.lo[axis] = at;
        self.count.add(&below);
        self.count.add(&above);
    }

    /// Whether what meets in a cell is told: a curve, a corner, or nothing.
    fn look(&mut self, cell: &Cell) -> Result<bool, Why> {
        let of = match self.count.faces(cell.sum) {
            Faces::Untold => return Ok(false),
            Faces::All(_) => return Ok(true),
            Faces::Of(of) => of,
        };
        let names: Vec<usize> = of.iter().map(|f| f.0).collect();
        if self.met(cell, &names)? {
            return Ok(true);
        }
        let size = greatest(&cell.half());
        for (within, beside) in [(WIDE * self.count.near, true), (self.count.near, false)] {
            if !(size < within) {
                continue;
            }
            let here = if beside {
                self.count.beside(cell)
            } else {
                self.count.here(cell)
            };
            if here.is_empty() {
                continue;
            }
            match self.count.faces_here(cell.sum, here) {
                Faces::Untold => {}
                Faces::All(_) => return Ok(true),
                Faces::Of(told) if told.len() < names.len() => {
                    let fewer: Vec<usize> = told.iter().map(|f| f.0).collect();
                    if self.met(cell, &fewer)? {
                        return Ok(true);
                    }
                }
                Faces::Of(_) => {}
            }
        }
        Ok(false)
    }

    /// `forge_checks.edges._Meets.meet`: whether a cell is told by the sides that may be the part's surface in it; what is
    /// in it kept.
    fn met(&mut self, cell: &Cell, names: &[usize]) -> Result<bool, Why> {
        let (middle, half) = (cell.middle(), cell.half());
        for &n in names {
            if self.fold(n) {
                let by = self.corners_by(&middle, &half, n);
                if by > 0 {
                    return Ok(by == 1 && self.at_corner(&middle, &half, n, names));
                }
            }
        }
        if names.len() < 2 {
            return Ok(true);
        }
        let sides: Vec<&Side> = names.iter().map(|&n| &self.count.sides[n]).collect();
        let bd = bounds();
        let long = norm(&half);
        let mut room = Vec::new();
        let one: Vec<Way> = sides
            .iter()
            .map(|s| s.one(&middle, &half, &bd, &mut room))
            .collect();
        let gaps: Vec<f64> = sides.iter().map(|s| s.gap(&middle, &bd)).collect();
        // For each two: whether they meet in the cell (1), don't (0), or it isn't told (2); how square; and where.
        let mut pairs: Vec<(usize, usize, i8, f64, V3)> = Vec::new();
        for i in 0..names.len() {
            for j in i + 1..names.len() {
                let ((u, r), (v, s)) = (&one[i], &one[j]);
                let far = |turn: f64| {
                    let most = (norm(&less(u, &scaled(v, turn))) + r + s) * long + ROOM;
                    (gaps[i] - turn * gaps[j]).abs() > most
                };
                let square = norm(&cross(u, v));
                let (state, at) = if far(1.0) || far(-1.0) {
                    (0, middle)
                } else if !(square > SQUARE && r + s < TURNS * square) {
                    (2, middle)
                } else {
                    let (x, held) = onto(sides[i], sides[j], u, v, middle, &bd);
                    let aside = 1.0 + 2.0 * (r + s) / square;
                    if norm(&less(&x, &middle)) > long * aside + ROOM {
                        (0, x)
                    } else {
                        (if held { 1 } else { 2 }, x)
                    }
                };
                pairs.push((i, j, state, square, at));
            }
        }
        if pairs.iter().all(|p| p.2 == 0) {
            return Ok(true);
        }
        let mut best: Option<usize> = None;
        for (k, p) in pairs.iter().enumerate() {
            if p.2 == 1 && best.is_none_or(|b| p.3 > pairs[b].3) {
                best = Some(k);
            }
        }
        if let Some(best) = best {
            let (i, j, _, _, at) = pairs[best];
            let kept = through(&sides, i, j, &one, &at, long, &bd);
            // Every other side of the part's in the cell meets none of them there.
            if pairs.iter().all(|p| (kept[p.0] && kept[p.1]) || p.2 == 0) {
                self.curves.push(at);
                return Ok(true);
            }
        }
        if names.len() > 2 && self.corner(&middle, &half, names, &one, &bd) {
            return Ok(true);
        }
        if !(greatest(&half) < self.count.near) {
            // (Cut smaller, no cell along such a line is told.)
            let asked = self.count.looked > LOOKED && !sides.iter().any(|s| s.outline());
            if let ([a, b], true) = (&sides[..], asked) {
                for alike in [true, false] {
                    let at = touch(a, b, &middle, alike, &bd);
                    if let Some(at) =
                        at.filter(|at| (0..3).all(|k| (at[k] - middle[k]).abs() <= half[k]))
                    {
                        if along_a_line(a, b, &at, &bd) {
                            return Err(why(Untold::Touch(at)));
                        }
                    }
                }
            }
            return Ok(false);
        }
        self.touched(&middle, &half, names, &bd)
    }

    /// How many corners of a letters' outline a cell may have the edge of.
    fn corners_by(&self, middle: &V3, half: &V3, n: usize) -> usize {
        let side = &self.count.sides[n];
        let Side::Outline { frame, .. } = side else {
            return 0;
        };
        let (a, b, _) = frame.local(middle);
        let reach = side.reach(half) + ROOM;
        self.folds[n]
            .iter()
            .filter(|q| hypot2(a - q[0], b - q[1]) <= reach)
            .count()
    }

    /// `forge_checks.edges._Meets._at_corner`.
    fn at_corner(&mut self, middle: &V3, half: &V3, n: usize, names: &[usize]) -> bool {
        let sides = self.count.sides;
        let side = &sides[n];
        let Side::Outline { frame, .. } = side else {
            return false;
        };
        let bd = bounds();
        let (a, b, z) = frame.local(middle);
        let mut nearest = [0.0; 2];
        let mut far = f64::INFINITY;
        for q in &self.folds[n] {
            let off = hypot2(a - q[0], b - q[1]);
            if off < far {
                (nearest, far) = (*q, off);
            }
        }
        let place = frame.world(nearest[0], nearest[1], z);
        let mut room = Vec::new();
        if names.len() < 2 {
            self.curves.push(place);
            return true;
        }
        side.ways(middle, half, &bd, &mut room);
        if room.len() != 4 {
            return false;
        }
        let mut ends: Vec<V3> = Vec::new();
        for &m in names.iter().filter(|&&m| m != n) {
            let other = &sides[m];
            let (way, spread) = other.one(middle, half, &bd, &mut room);
            let across = dot(&way, &frame.w);
            if other.outline() || across.abs() < SQUARE || spread > TURNS * across.abs() {
                return false;
            }
            let mut p = place;
            for _ in 0..20 {
                p = less(&p, &scaled(&frame.w, other.gap(&p, &bd) / across));
            }
            ends.push(p);
        }
        if ends.iter().any(|p| apart(p, &ends[0]) > ONE)
            || (0..3).any(|k| (ends[0][k] - middle[k]).abs() > half[k] + ONE)
        {
            return false;
        }
        self.corners.push(Corner {
            at: ends[0],
            sides: names.to_vec(),
        });
        true
    }

    /// `forge_checks.edges._Meets._corner`: whether all the sides given meet in one point in a cell, square enough for how
    /// much they turn there.
    fn corner(
        &mut self,
        middle: &V3,
        half: &V3,
        names: &[usize],
        one: &[Way],
        bd: &Bounds,
    ) -> bool {
        let sides = self.count.sides;
        let mut best = ([0usize; 3], -1.0);
        let mut least = f64::INFINITY;
        picks(names.len(), 3, |at| {
            let size = square(&[one[at[0]].0, one[at[1]].0, one[at[2]].0]).abs();
            least = min(least, size);
            if size > best.1 {
                best = ([at[0], at[1], at[2]], size);
            }
        });
        let (three, size) = best;
        let spread = three.iter().fold(0.0, |far, &k| max(far, one[k].1));
        let tiny = greatest(half) < TINY * self.count.near;
        if !(size > CORNER && spread < 0.05 * size) || !(least > CORNER || tiny) {
            return false;
        }
        let ways = three.map(|k| one[k].0);
        let mut x = *middle;
        for _ in 0..12 {
            let gaps = three.map(|k| sides[names[k]].gap(&x, bd));
            x = less(&x, &meeting(&ways, &gaps));
        }
        let held = names.iter().all(|&n| sides[n].gap(&x, bd).abs() <= ONE)
            && (0..3).all(|k| (x[k] - middle[k]).abs() <= half[k] + 10.0 * ONE);
        if held {
            self.corners.push(Corner {
                at: x,
                sides: names.to_vec(),
            });
        }
        held
    }

    /// `forge_checks.edges._Meets._touched`.
    fn touched(
        &mut self,
        middle: &V3,
        half: &V3,
        names: &[usize],
        bd: &Bounds,
    ) -> Result<bool, Why> {
        if names.iter().any(|&n| self.fold(n)) {
            return Ok(false);
        }
        let within = |at: &V3, many: f64, more: f64| {
            (0..3).all(|k| (at[k] - middle[k]).abs() <= many * half[k] + more)
        };
        for corner in &self.touches {
            if names.iter().all(|n| corner.sides.contains(n)) && within(&corner.at, 100.0, 0.0) {
                return Ok(within(&corner.at, 2.0, ROOM));
            }
        }
        let sides: Vec<&Side> = names.iter().map(|&n| &self.count.sides[n]).collect();
        let ways: Vec<V3> = sides.iter().map(|s| s.facing(middle, bd)).collect();
        let far = greatest(half);
        let good = |at: Option<V3>| {
            at.filter(|at| {
                within(at, 100.0, 0.0)
                    && sides.iter().all(|s| s.gap(at, bd).abs() <= BAND)
                    && !goes_on(&sides, at, far, bd)
            })
        };
        let mut found = None;
        'all: {
            for i in 0..sides.len() {
                for j in i + 1..sides.len() {
                    if norm(&cross(&ways[i], &ways[j])) <= 0.2 {
                        for alike in [true, false] {
                            found = good(touch(sides[i], sides[j], middle, alike, bd));
                            if found.is_some() {
                                break 'all;
                            }
                        }
                    }
                }
            }
            if sides.len() > 2 {
                let (i, j) = squarest(&ways);
                if norm(&cross(&ways[i], &ways[j])) > 0.05 {
                    for k in (0..sides.len()).filter(|&k| k != i && k != j) {
                        found = good(brushed(sides[i], sides[j], sides[k], middle, bd));
                        if found.is_some() {
                            break 'all;
                        }
                    }
                }
            }
        }
        let Some(at) = found else {
            return Ok(false);
        };
        if sides.len() == 2 && along_a_line(sides[0], sides[1], &at, bd) {
            return Err(why(Untold::Touch(at)));
        }
        let corner = Corner {
            at,
            sides: names.to_vec(),
        };
        self.touches.push(corner.clone());
        self.corners.push(corner);
        Ok(within(&at, 2.0, ROOM))
    }
}

/// Which sides go along the curve two cross in, through `x` and as far as the cell goes either way
/// (`forge_checks.edges._Meets._through`).
fn through(
    sides: &[&Side],
    i: usize,
    j: usize,
    one: &[Way],
    x: &V3,
    long: f64,
    bd: &Bounds,
) -> Vec<bool> {
    let (u, v) = (&one[i].0, &one[j].0);
    let way = unit(&cross(u, v));
    let mut held = vec![true; sides.len()];
    for share in [0.0, 0.8, -0.8] {
        let (y, _) = onto(
            sides[i],
            sides[j],
            u,
            v,
            plus(x, &scaled(&way, share * long)),
            bd,
        );
        for (k, side) in sides.iter().enumerate() {
            if k != i && k != j {
                held[k] &= side.gap(&y, bd).abs() <= 3.0 * ONE;
            }
        }
    }
    held
}

// ----------------------------------------------------------------------
// Following each curve
// ----------------------------------------------------------------------
impl Made {
    /// Whether it holds a place, by whether that is inside each side.
    fn holds(&self, inside: &[bool]) -> bool {
        match self {
            Made::Known(x) => *x,
            Made::Side(n) => inside[side_of(*n)] == (*n >= 0),
            Made::All(parts) => parts.iter().all(|p| p.holds(inside)),
            Made::Any(parts) => parts.iter().any(|p| p.holds(inside)),
        }
    }
}

/// A way out of a corner along a curve: a place a little along it, the surfaces through it, and the way it goes.
#[derive(Clone)]
struct Start {
    at: V3,
    key: Vec<usize>,
    way: V3,
}

/// A curve's cells' places, and which are left to be gone through.
struct Curve {
    key: Vec<usize>,
    at: Vec<V3>,
    left: Vec<bool>,
}

enum End {
    Corner(usize),
    /// It comes back to where it began.
    Back,
    /// It leaves the part's box.
    Gone,
}

/// `forge_checks.edges._Walk`.
struct Walk<'a> {
    sides: &'a [Side],
    /// How many of them the part is made of (the rest are planes across letters' corners).
    own: usize,
    made: &'a Sum,
    lo: V3,
    hi: V3,
    corners: Vec<Corner>,
    off: f64,
    bd: Bounds,
    /// The ways round an edge asked.
    round: Vec<(f64, f64)>,
}

fn turned(count: usize, from: f64, bd: &Bounds) -> Vec<(f64, f64)> {
    (0..count)
        .map(|k| {
            let (s, c, _) = sincos1(2.0 * PI * (k as f64 + from) / count as f64, bd);
            (c, s)
        })
        .collect()
}

impl<'a> Walk<'a> {
    fn new(
        sides: &'a [Side],
        own: usize,
        made: &'a Sum,
        lo: V3,
        hi: V3,
        corners: &[Corner],
    ) -> Self {
        let bd = bounds();
        let mut walk = Walk {
            sides,
            own,
            made,
            lo,
            hi,
            corners: Vec::new(),
            off: 1e-2,
            round: turned(WAYS, 0.5, &bd),
            bd,
        };
        for corner in corners {
            let exact = walk.exact(corner);
            match walk.corners.iter_mut().find(|held| same(held, &exact)) {
                Some(held) if exact.sides.len() > held.sides.len() => *held = exact,
                Some(_) => {}
                None => walk.corners.push(exact),
            }
        }
        for (k, one) in walk.corners.iter().enumerate() {
            for other in &walk.corners[k + 1..] {
                walk.off = min(walk.off, 0.1 * norm(&less(&one.at, &other.at)));
            }
        }
        walk
    }

    fn gap(&self, n: usize, x: &V3) -> f64 {
        self.sides[n].gap(x, &self.bd)
    }

    fn facing(&self, n: usize, x: &V3) -> V3 {
        self.sides[n].facing(x, &self.bd)
    }

    /// A corner, by the three of the surfaces through it that are the most square to each other, and all through it.
    fn exact(&self, corner: &Corner) -> Corner {
        let through = |at: &V3| -> Vec<usize> {
            (0..self.sides.len())
                .filter(|&n| self.gap(n, at).abs() <= BAND)
                .collect()
        };
        let sides = through(&corner.at);
        let ways: Vec<V3> = sides.iter().map(|&n| self.facing(n, &corner.at)).collect();
        let mut best = ([0usize; 3], -1.0);
        picks(sides.len(), 3, |at| {
            let size = square(&[ways[at[0]], ways[at[1]], ways[at[2]]]).abs();
            if size > best.1 {
                best = ([sides[at[0]], sides[at[1]], sides[at[2]]], size);
            }
        });
        if best.1 < 1e-3 {
            return Corner {
                at: corner.at,
                sides,
            };
        }
        let mut x = corner.at;
        for _ in 0..8 {
            let normals = best.0.map(|n| self.facing(n, &x));
            let gaps = best.0.map(|n| self.gap(n, &x));
            x = less(&x, &meeting(&normals, &gaps));
        }
        if norm(&less(&x, &corner.at)) <= 1e-3 {
            Corner {
                at: x,
                sides: through(&x),
            }
        } else {
            Corner {
                at: corner.at,
                sides,
            }
        }
    }

    fn edges(&mut self, places: &[V3]) -> Result<(Vec<Edge>, Vec<Corner>), Why> {
        // By all the surfaces along them.
        let mut by: BTreeMap<Vec<bool>, Vec<V3>> = BTreeMap::new();
        for at in places {
            let row = (0..self.sides.len())
                .map(|n| self.gap(n, at).abs() <= 3.0 * ONE)
                .collect();
            by.entry(row).or_default().push(*at);
        }
        let mut curves: Vec<Curve> = by
            .into_iter()
            .map(|(row, at)| Curve {
                key: (0..row.len()).filter(|&n| row[n]).collect(),
                left: vec![true; at.len()],
                at,
            })
            .collect();
        let mut found: Vec<Edge> = Vec::new();
        let mut starts: Vec<Vec<Start>> = (0..self.corners.len())
            .map(|k| self.starts(k))
            .collect::<Result<_, _>>()?;
        for k in 0..starts.len() {
            while let Some(start) = starts[k].pop() {
                if self.turn(&start.key, &start.at, 0.05 * self.off)?.is_none() {
                    continue;
                }
                let (gone, end) = self.follow(&start.key, &start.at, &start.way, false)?;
                let mut points = vec![self.corners[k].at];
                points.extend(gone);
                let End::Corner(end) = end else {
                    if self
                        .turn(&start.key, &points[points.len() / 2], 1e-5)?
                        .is_none()
                    {
                        continue; // (another runs beside it by the corner)
                    }
                    return Err((5, start.at));
                };
                points.push(self.corners[end].at);
                let Some(edge) = self.edge(&start.key, &points, false, Some([k, end]))? else {
                    continue; // (another runs beside it by the corner)
                };
                self.tick(&mut curves, &start.key, &points);
                // The way back along it from the other corner isn't another edge.
                let back = unit(&less(&points[points.len() - 2], &self.corners[end].at));
                let mut same: Option<(usize, f64)> = None;
                for (j, s) in starts[end].iter().enumerate() {
                    if start.key.iter().all(|&n| self.gap(n, &s.at).abs() <= 1e-7) {
                        let alike = dot(&s.way, &back);
                        if same.is_none_or(|b| alike > b.1) {
                            same = Some((j, alike));
                        }
                    }
                }
                if let Some((j, alike)) = same {
                    if alike > 0.9 {
                        starts[end].remove(j);
                    }
                }
                found.push(edge);
            }
        }
        for c in 0..curves.len() {
            for k in 0..curves[c].at.len() {
                curves[c].left[k] &= self.may(&curves[c].key, &curves[c].at[k]);
            }
            while let Some(k) = curves[c].left.iter().position(|x| *x) {
                curves[c].left[k] = false;
                let (key, at) = (curves[c].key.clone(), curves[c].at[k]);
                if self.turn(&key, &at, 1e-4)?.is_none() {
                    continue;
                }
                let way = self.way(self.pair(&key, &at), &at).2;
                let (points, end) = self.follow(&key, &at, &way, true)?;
                if !matches!(end, End::Back) {
                    return Err((6, at)); // (every edge that ends has been followed from its corners)
                }
                let mut round = points.clone();
                round.extend_from_slice(&points[..points.len().min(2)]);
                self.tick(&mut curves, &key, &round);
                let Some(edge) = self.edge(&key, &points, true, None)? else {
                    return Err((7, at));
                };
                found.push(edge);
            }
        }
        Ok(self.plain(found))
    }

    /// Whether being inside or outside a curve's surfaces, the others as they are there, makes the part material or air.
    fn may(&self, key: &[usize], at: &V3) -> bool {
        let mut inside = self.inside(at);
        let mut first = None;
        for which in 0..1usize << key.len() {
            for (k, &n) in key.iter().enumerate() {
                if n < inside.len() {
                    inside[n] = (which >> k) & 1 == 1;
                }
            }
            let held = self.held(&inside);
            if *first.get_or_insert(held) != held {
                return true;
            }
        }
        false
    }

    /// The edges, less the corners where only one goes through (`forge_checks.edges._Walk._plain`).
    fn plain(&self, found: Vec<Edge>) -> (Vec<Edge>, Vec<Corner>) {
        let mut by: Vec<(usize, Vec<usize>)> = Vec::new();
        for (k, edge) in found.iter().enumerate() {
            for end in edge.ends.iter().flatten() {
                match by.iter_mut().find(|b| b.0 == *end) {
                    Some(b) => b.1.push(k),
                    None => by.push((*end, vec![k])),
                }
            }
        }
        let mut kept: Vec<Option<Edge>> = found.into_iter().map(Some).collect();
        let mut name: Vec<usize> = (0..kept.len()).collect(); // what each has been joined into
        let now = |name: &[usize], mut k: usize| {
            while name[k] != k {
                k = name[k];
            }
            k
        };
        for (corner, both) in by {
            if both.len() != 2 {
                continue;
            }
            let (i, j) = (now(&name, both[0]), now(&name, both[1]));
            let (Some(a), Some(b)) = (kept[i].clone(), kept[j].clone()) else {
                continue;
            };
            if a.faces != b.faces || a.turn != b.turn {
                continue;
            }
            let (Some(p), Some(q)) = (a.ends, b.ends) else {
                continue;
            };
            if i == j {
                // (It comes back to where it began.)
                if p == [corner, corner] {
                    let mut points = a.points.clone();
                    points.pop();
                    kept[i] = Some(Edge {
                        points,
                        closed: true,
                        ends: None,
                        ..a
                    });
                }
                continue;
            }
            let (mut first, mut then) = (a.points.clone(), b.points.clone());
            if p[1] != corner {
                first.reverse();
            }
            if q[0] != corner {
                then.reverse();
            }
            let here = less(&first[first.len() - 1], &first[first.len() - 2]);
            let on = less(&then[1], &then[0]);
            if norm(&cross(&here, &on)) > 0.1 * norm(&here) * norm(&on) {
                continue;
            }
            let other =
                |ends: [usize; 2]| ends.into_iter().find(|&e| e != corner).unwrap_or(corner);
            first.extend_from_slice(&then[1..]);
            kept[i] = Some(Edge {
                points: first,
                through: a
                    .through
                    .iter()
                    .copied()
                    .filter(|n| b.through.contains(n))
                    .collect(),
                angle: max(a.angle, b.angle),
                ends: Some([other(p), other(q)]),
                ..a
            });
            kept[j] = None;
            name[j] = i;
        }
        let mut edges: Vec<Edge> = kept.into_iter().flatten().collect();
        let mut used: Vec<usize> = edges
            .iter()
            .flat_map(|e| e.ends.into_iter().flatten())
            .collect();
        used.sort_unstable();
        used.dedup();
        for edge in &mut edges {
            edge.ends = edge
                .ends
                .map(|ends| ends.map(|e| used.binary_search(&e).unwrap_or(0)));
        }
        let corners = used.iter().map(|&k| self.corners[k].clone()).collect();
        (edges, corners)
    }

    /// Each way out of a corner along a curve two of its sides cross in (`forge_checks.edges._Walk._starts`).
    fn starts(&self, k: usize) -> Result<Vec<Start>, Why> {
        let (corner, at) = (&self.corners[k], self.corners[k].at);
        let turn = turned(ROUND_IT, 0.13, &self.bd);
        let mut found: Vec<Start> = Vec::new();
        for (i, &a) in corner.sides.iter().enumerate() {
            for &b in &corner.sides[i + 1..] {
                let (mut one, mut other) = (&self.sides[a], &self.sides[b]);
                if one.outline() {
                    (one, other) = (other, one);
                }
                if one.outline() {
                    return Err((8, at));
                }
                let n = one.facing(&at, &self.bd);
                let e = aside_of(&n);
                let f = cross(&n, &e);
                let ring: Vec<(V3, f64)> = turn
                    .iter()
                    .map(|(c, s)| {
                        let mut x = plus(
                            &at,
                            &scaled(&plus(&scaled(&e, *c), &scaled(&f, *s)), self.off),
                        );
                        for _ in 0..4 {
                            x = less(
                                &x,
                                &scaled(&one.facing(&x, &self.bd), one.gap(&x, &self.bd)),
                            );
                        }
                        (x, other.gap(&x, &self.bd))
                    })
                    .filter(|r| r.1.abs() > 1e-11) // (one that only touches it has no side there but rounding's)
                    .collect();
                for (t, (from, p)) in ring.iter().enumerate() {
                    let (to, q) = &ring[(t + 1) % ring.len()];
                    if (*p < 0.0) == (*q < 0.0) {
                        continue;
                    }
                    let y = plus(from, &scaled(&less(to, from), p / (p - q)));
                    let (u, v) = (one.facing(&y, &self.bd), other.facing(&y, &self.bd));
                    let (y, held) = onto(one, other, &u, &v, y, &self.bd);
                    if !held {
                        return Err((9, at));
                    }
                    // (Farther along, too: a ring's tube that runs on another way is as near a little way off.)
                    let (u, v) = (one.facing(&y, &self.bd), other.facing(&y, &self.bd));
                    let on = plus(&at, &scaled(&less(&y, &at), ALONG));
                    let (on, far) = onto(one, other, &u, &v, on, &self.bd);
                    let key: Vec<usize> = corner
                        .sides
                        .iter()
                        .copied()
                        .filter(|&n| {
                            // (the two it is come to by, however near it was: on surfaces nearly along each other)
                            n == a
                                || n == b
                                || self.gap(n, &y).abs() <= 1e-10
                                    && !(far && self.gap(n, &on).abs() > 1e-10)
                        })
                        .collect();
                    // (Come to again round another of the surfaces along the same curve, a little nearer or farther.)
                    let through = |n: usize| {
                        self.gap(n, &y).abs() <= 1e-9 && !(far && self.gap(n, &on).abs() > 1e-9)
                    };
                    let again = |s: &Start| {
                        norm(&less(&s.at, &y)) <= 2e-2 * self.off
                            && s.key.iter().all(|&n| through(n))
                    };
                    if !found.iter().any(again) {
                        let way = unit(&less(&y, &at));
                        found.push(Start { at: y, key, way });
                    }
                }
            }
        }
        Ok(found)
    }

    /// The two of some sides along one curve that are the most square to each other.
    fn pair(&self, key: &[usize], x: &V3) -> (usize, usize) {
        if key.len() == 2 {
            return (key[0], key[1]);
        }
        let ways: Vec<V3> = key.iter().map(|&n| self.facing(n, x)).collect();
        let (a, b) = squarest(&ways);
        (key[a], key[b])
    }

    /// The normals of two sides along a curve, and the way it goes at a place on it.
    fn way(&self, pair: (usize, usize), x: &V3) -> (V3, V3, V3) {
        let (u, v) = (self.facing(pair.0, x), self.facing(pair.1, x));
        (u, v, unit(&cross(&u, &v)))
    }

    /// The places of a curve from one on, up to the corner it comes to (`forge_checks.edges._Walk._follow`).
    fn follow(
        &self,
        key: &[usize],
        start: &V3,
        way: &V3,
        back: bool,
    ) -> Result<(Vec<V3>, End), Why> {
        let mut stops: Vec<(V3, Option<usize>)> = self
            .corners
            .iter()
            .enumerate()
            .filter(|(_, c)| key.iter().all(|&n| self.gap(n, &c.at).abs() <= 2.0 * BAND))
            .map(|(k, c)| (c.at, Some(k)))
            .collect();
        if back {
            stops.push((*start, None));
        }
        let to = |stop: &(V3, Option<usize>)| stop.1.map_or(End::Back, End::Corner);
        let (mut x, mut points, mut now, mut step) = (*start, vec![*start], *way, self.off);
        let pair = self.pair(key, start);
        let (one, other) = (&self.sides[pair.0], &self.sides[pair.1]);
        // The first of the corners ahead along a way, no farther than `far`: of those as near the way as it turns lets
        // them be, where any is (another curve may run close beside it to a corner of its own); else of the others.
        let ahead = |x: &V3, way: &V3, least: f64, far: f64, asides: [&dyn Fn(f64) -> f64; 2]| {
            asides.iter().find_map(|aside| {
                let mut best: Option<(usize, f64)> = None;
                for (k, stop) in stops.iter().enumerate() {
                    let gone = less(&stop.0, x);
                    let along = dot(&gone, way);
                    let off = norm(&less(&gone, &scaled(way, along)));
                    if along > least
                        && along <= far
                        && off <= aside(along) + 2.0 * BAND
                        && best.is_none_or(|b| along < b.1)
                    {
                        best = Some((k, along));
                    }
                }
                best.map(|b| b.0)
            })
        };
        while points.len() < 100_000 {
            let (u, v, line) = self.way(pair, &x);
            now = if dot(&line, &now) > 0.0 {
                line
            } else {
                scaled(&line, -1.0)
            };
            let (y, held) = onto(one, other, &u, &v, plus(&x, &scaled(&now, step)), &self.bd);
            let gone = less(&y, &x);
            let long = norm(&gone);
            let (mut turned, mut straight) = (f64::INFINITY, 0.0);
            if held && long > 0.0 {
                turned = norm(&cross(&self.way(pair, &y).2, &now));
                straight = dot(&gone, &now) / long;
            }
            if !(held
                && long > 0.0
                && turned <= 0.06
                && straight >= 0.99
                && 0.5 * step < long
                && long < 1.5 * step)
            {
                // (Past a letter's corner its outline doesn't go on.)
                if let Some(k) = ahead(&x, &now, 1e-9, step, [&|a| 1e-3 * a, &|a| 0.03 * a]) {
                    return Ok((points, to(&stops[k])));
                }
                step /= 2.0;
                if step < 1e-9 {
                    return Err((10, x));
                }
                continue;
            }
            let least = if points.len() > 1 || !back {
                1e-9
            } else {
                0.5 * step
            };
            let near = [&(|_| 0.5 * turned * long) as &dyn Fn(f64) -> f64, &|_| {
                0.05 * long
            }];
            if let Some(k) = ahead(&x, &over(gone, long), least, 1.02 * long, near) {
                return Ok((points, to(&stops[k])));
            }
            if (0..3).any(|k| y[k] < self.lo[k] || y[k] > self.hi[k]) {
                return Ok((points, End::Gone));
            }
            points.push(y);
            x = y;
            if turned < 0.03 {
                step *= 1.6;
            }
        }
        Err((11, *start))
    }

    /// Ticks off the cells a curve followed goes through.
    fn tick(&self, curves: &mut [Curve], key: &[usize], points: &[V3]) {
        let ways: Vec<(V3, f64)> = points
            .windows(2)
            .map(|p| {
                let way = less(&p[1], &p[0]);
                let long = norm(&way);
                (over(way, long), long)
            })
            .collect();
        // How far each stretch may be from its chord, by how the chords turn beside it.
        let turns: Vec<f64> = ways
            .windows(2)
            .map(|w| norm(&less(&w[1].0, &w[0].0)))
            .collect();
        let slack: Vec<f64> = ways
            .iter()
            .enumerate()
            .map(|(k, (_, long))| {
                let before = turns.get(k.saturating_sub(1)).copied().unwrap_or(0.0);
                let after = turns.get(k).or(turns.last()).copied().unwrap_or(0.0);
                0.3 * long * max(before, after) + 1e-7
            })
            .collect();
        for curve in curves {
            if curve.key.iter().filter(|n| key.contains(n)).count() < 2 {
                continue;
            }
            for (at, left) in curve.at.iter().zip(&mut curve.left) {
                *left &=
                    !ways
                        .iter()
                        .zip(points)
                        .zip(&slack)
                        .any(|(((way, long), from), slack)| {
                            let to = less(at, from);
                            let along = dot(&to, way);
                            along >= -slack
                                && along <= long + slack
                                && norm(&less(&to, &scaled(way, along))) <= *slack
                        });
            }
        }
    }

    /// The edge along places followed; None: nowhere along them is there one (`forge_checks.edges._Walk._edge`).
    fn edge(
        &self,
        key: &[usize],
        points: &[V3],
        closed: bool,
        ends: Option<[usize; 2]>,
    ) -> Result<Option<Edge>, Why> {
        let count = points.len();
        let mut near = vec![count / 3, count / 2, 2 * count / 3];
        near.dedup();
        let mut told = Vec::new();
        for k in near {
            if !closed && !(0 < k && k < count - 1) {
                continue;
            }
            let most = if closed {
                1e-4
            } else {
                let off = |e: usize| norm(&less(&points[k], &points[e]));
                min(1e-4, 0.05 * min(off(0), off(count - 1)))
            };
            told.push(self.turn(key, &points[k], most)?);
        }
        if told.iter().all(Option::is_none) {
            return Ok(None);
        }
        let first = &told[0];
        let mut angle = 0.0;
        for t in &told {
            match (t, first) {
                (Some(t), Some(first)) if t.0 == first.0 && t.1 == first.1 => {
                    angle = max(angle, t.2)
                }
                _ => return Err((7, points[count / 2])),
            }
        }
        Ok(first.as_ref().map(|first| Edge {
            faces: first.1,
            through: key.to_vec(),
            turn: first.0,
            angle,
            points: points.to_vec(),
            closed,
            ends,
            out: first.3,
        }))
    }

    /// How the part lies round a place on a curve, no farther off than `most`; None: it is no edge there
    /// (`forge_checks.edges._Walk._turn`).
    fn turn(&self, key: &[usize], at: &V3, most: f64) -> Result<Option<Turn>, Why> {
        let way = self.way(self.pair(key, at), at).2;
        let across = aside_of(&way);
        let other = cross(&way, &across);
        let mut last = (0, Vec::new());
        for nearer in RINGS {
            // (where another surface comes by)
            let off = max(most * nearer, 1e-8);
            let ring: Vec<V3> = self
                .round
                .iter()
                .map(|(c, s)| {
                    plus(
                        at,
                        &scaled(&plus(&scaled(&across, *c), &scaled(&other, *s)), off),
                    )
                })
                .collect();
            let inside: Vec<bool> = ring.iter().map(|x| self.held(&self.inside(x))).collect();
            let turns: Vec<usize> = (0..WAYS)
                .filter(|&t| inside[t] != inside[(t + 1) % WAYS])
                .collect();
            if turns.is_empty() {
                return Ok(None);
            }
            let real: Vec<Option<usize>> = if turns.len() == 2 {
                turns
                    .iter()
                    .map(|&t| self.changes(&ring[t], &ring[(t + 1) % WAYS]))
                    .collect()
            } else {
                Vec::new()
            };
            if let [Some(a), Some(b)] = real[..] {
                if key.contains(&a) && key.contains(&b) {
                    let by = [
                        (a, ring[turns[0]], inside[turns[0]]),
                        (b, ring[turns[1]], inside[turns[1]]),
                    ];
                    return Ok(self.between(at, &way, &by));
                }
            }
            last = (turns.len(), real);
        }
        if last.0 != 2 {
            return Err((12, *at));
        }
        if last.1.iter().all(Option::is_some) {
            return Ok(None); // (its face there is another's, which has edges of its own)
        }
        Err((13, *at))
    }

    /// The surface the part changes at between two places near each other; None: that isn't told
    /// (`forge_checks.edges._Walk._changes`).
    fn changes(&self, from: &V3, to: &V3) -> Option<usize> {
        let mut inside = Vec::with_capacity(self.own);
        let mut crossed: Vec<(usize, f64)> = Vec::new();
        for n in 0..self.own {
            let (p, q) = (self.gap(n, from), self.gap(n, to));
            inside.push(p < 0.0);
            if (p < 0.0) != (q < 0.0) {
                crossed.push((n, p / (p - q)));
            }
        }
        crossed.sort_by(|a, b| a.1.total_cmp(&b.1));
        let mut real = Vec::new();
        for (n, _) in crossed {
            let before = self.held(&inside);
            inside[n] = !inside[n];
            if self.held(&inside) != before {
                real.push(n);
            }
        }
        match real[..] {
            [one] => Some(one),
            _ => None,
        }
    }

    /// Which way an edge turns between its two faces, each with a place just off the edge by it, and whether that is in the
    /// material (`forge_checks.edges._Walk._between`).
    fn between(&self, at: &V3, way: &V3, by: &[(usize, V3, bool); 2]) -> Option<Turn> {
        let each = by.map(|(n, place, held)| {
            let side = &self.sides[n];
            let to = less(&place, at);
            // (on its own side of a corner)
            let near = if side.outline() {
                plus(at, &scaled(&unit(&to), 1e-8))
            } else {
                *at
            };
            let out = (side.gap(&place, &self.bd) < 0.0) == held;
            let normal = scaled(&side.facing(&near, &self.bd), if out { 1.0 } else { -1.0 });
            let along = cross(way, &normal);
            let into = if dot(&along, &to) > 0.0 {
                along
            } else {
                scaled(&along, -1.0)
            };
            (out, normal, into)
        });
        let size = norm(&less(&each[0].1, &each[1].1));
        let angle = 2.0 * asin1(min(size / 2.0, 1.0));
        let (first, then) = if by[0].0 <= by[1].0 { (0, 1) } else { (1, 0) };
        let (two, out) = ([by[first].0, by[then].0], [each[first].0, each[then].0]);
        if angle < (0.01f64).to_radians() {
            // (One surface goes on past where another only touches it.)
            return (two[0] != two[1]).then_some((0, two, angle, out));
        }
        let turn = if dot(&each[0].2, &each[1].1) < 0.0 {
            1
        } else {
            2
        };
        Some((turn, two, angle, out))
    }

    fn inside(&self, x: &V3) -> Vec<bool> {
        (0..self.own).map(|n| self.gap(n, x) < 0.0).collect()
    }

    /// Whether a place is in the material, by the sides it is inside.
    fn held(&self, inside: &[bool]) -> bool {
        let mut held = self.made.base;
        for (adds, made) in &self.made.each {
            let now = made.holds(inside);
            held = if *adds { held | now } else { held & !now };
        }
        held
    }
}

// ----------------------------------------------------------------------
// What is handed over
// ----------------------------------------------------------------------
/// What was found, written: numbers and floats.
pub struct Found {
    ints: Vec<i64>,
    floats: Vec<f64>,
}

fn written(edges: &[Edge], corners: &[Corner]) -> Found {
    let mut found = Found {
        ints: vec![corners.len() as i64, edges.len() as i64],
        floats: Vec::new(),
    };
    for corner in corners {
        found.ints.push(corner.sides.len() as i64);
        found.ints.extend(corner.sides.iter().map(|&n| n as i64));
        found.floats.extend(corner.at);
    }
    for edge in edges {
        let ends = edge.ends.map_or([-1, -1], |e| e.map(|k| k as i64));
        found.ints.extend([
            edge.faces[0] as i64,
            edge.faces[1] as i64,
            edge.turn,
            i64::from(edge.closed),
            ends[0],
            ends[1],
            i64::from(edge.out[0]),
            i64::from(edge.out[1]),
            edge.points.len() as i64,
            edge.through.len() as i64,
        ]);
        found.ints.extend(edge.through.iter().map(|&n| n as i64));
        found.floats.push(edge.angle);
        found.floats.extend(edge.points.iter().flatten());
    }
    found
}

guarded! {
/// The edges of what some steps make within a box (`forge_checks.edges.edges`, one try of it): the sides, how many of
/// them are the part's own, the letters' outlines' corners, and the steps, as it writes them; the box the cells start
/// from, the part's own box, its size and the most cells to look at. What was found, to be taken by [`fedg_take`]; or
/// null, with why in `said` (0: none; -1: it can't be read) and where in `at`. In `said` after it, how many cells were
/// looked at.
#[no_mangle]
pub unsafe extern "C" fn fedg_find(
    ints: *const i64,
    ni: usize,
    floats: *const f64,
    nf: usize,
    ends: *const f64,
    size: f64,
    most: usize,
    said: *mut i64,
    at: *mut f64,
) -> *mut Found {
    let said = slice::from_raw_parts_mut(said, 2);
    let mut from = Reader {
        ints: slice::from_raw_parts(ints, ni),
        floats: slice::from_raw_parts(floats, nf),
        i: 0,
        f: 0,
        bad: false,
    };
    let sides: Vec<Side> = (0..from.count()).map(|_| from.side()).collect();
    let own = from.count();
    let mut folds = vec![Vec::new(); sides.len()];
    for _ in 0..from.count() {
        let n = from.count();
        let many = from.count();
        let at = (0..many).map(|_| from.some()).collect();
        if n < sides.len() {
            folds[n] = at;
        } else {
            from.bad = true;
        }
    }
    let each = (0..from.count())
        .map(|_| (from.int() != 0, from.made(own, 0)))
        .collect();
    if from.bad || from.i != ni || from.f != nf || own > sides.len() {
        said[0] = -1;
        return std::ptr::null_mut();
    }
    let ends = points(ends, 4);
    let made = Sum { base: false, each };
    let mut meets = Meets {
        count: Count::new(&sides, size, most),
        folds,
        curves: Vec::new(),
        corners: Vec::new(),
        touches: Vec::new(),
    };
    let sum = meets.count.number(made.left(&vec![0; sides.len()]));
    meets.count.add(&Cell {
        lo: ends[0],
        hi: ends[1],
        times: 1,
        sum,
    });
    let told = meets.run();
    said[1] = meets.count.looked as i64;
    let found = told.and_then(|()| {
        Walk::new(&sides, own, &made, ends[2], ends[3], &meets.corners).edges(&meets.curves)
    });
    match found {
        Ok((edges, corners)) => {
            said[0] = 0;
            Box::into_raw(Box::new(written(&edges, &corners)))
        }
        Err((code, place)) => {
            said[0] = code;
            slice::from_raw_parts_mut(at, 3).copy_from_slice(&place);
            std::ptr::null_mut()
        }
    }
}
}

guarded! {
/// How many numbers and floats were found.
#[no_mangle]
pub unsafe extern "C" fn fedg_many(found: *const Found, many: *mut i64) {
    let many = slice::from_raw_parts_mut(many, 2);
    (many[0], many[1]) = ((*found).ints.len() as i64, (*found).floats.len() as i64);
}
}

guarded! {
/// Writes them, and lets them go.
#[no_mangle]
pub unsafe extern "C" fn fedg_take(found: *mut Found, ints: *mut i64, floats: *mut f64) {
    let found = Box::from_raw(found);
    slice::from_raw_parts_mut(ints, found.ints.len()).copy_from_slice(&found.ints);
    slice::from_raw_parts_mut(floats, found.floats.len()).copy_from_slice(&found.floats);
}
}
