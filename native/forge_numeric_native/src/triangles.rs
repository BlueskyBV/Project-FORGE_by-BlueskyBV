//! The mesh judge's tree of boxes and its nearest triangles, compiled: `forge_checks.tree` and `.triangles`' hot paths,
//! bit for bit (V2-stage4b-0d1.md; ADR-0024, ADR-0037).
//!
//! The Python is the specification, and `tests/test_v2_checks_tree.py` holds the two to each other. What each answer
//! is doesn't depend on the way down the tree: the nearest triangle is the lowest-numbered of those as near as any,
//! of all whose boxes could hold one.

// `!(a <= b)` is NumPy's `~(a <= b)`: true where either isn't a number, as the Python has it.
#![allow(clippy::neg_cmp_op_on_partial_ord)]

use std::cmp::Ordering;
use std::slice;

use super::solids::{dot, gathered, less, norm, outside2, shared, V3};

/// `triangles._SLACK`: how far rounding may move a side's test of a point.
const SLACK: f64 = 16.0 / 9007199254740992.0;

/// A tree over a mesh's triangles, as the Python holds it (`tree.Tree`), and their corners and unit normals.
struct Searched<'a> {
    lo: &'a [V3],
    hi: &'a [V3],
    left: &'a [i64],
    right: &'a [i64],
    start: &'a [i64],
    count: &'a [i64],
    order: &'a [i64],
    box_lo: &'a [V3],
    box_hi: &'a [V3],
    corners: [&'a [V3]; 3],
    normal: &'a [V3],
}

/// The arrays at `at`: the tree's nine, of `nodes` nodes over `boxes` triangles, then the corners and the normals.
unsafe fn searched<'a>(at: *const usize, nodes: usize, boxes: usize) -> Searched<'a> {
    let at = slice::from_raw_parts(at, 13);
    let rows = |k: usize, n: usize| slice::from_raw_parts(at[k] as *const V3, n);
    let whole = |k: usize, n: usize| slice::from_raw_parts(at[k] as *const i64, n);
    Searched {
        lo: rows(0, nodes),
        hi: rows(1, nodes),
        left: whole(2, nodes),
        right: whole(3, nodes),
        start: whole(4, nodes),
        count: whole(5, nodes),
        order: whole(6, boxes),
        box_lo: rows(7, boxes),
        box_hi: rows(8, boxes),
        corners: [rows(9, boxes), rows(10, boxes), rows(11, boxes)],
        normal: rows(12, boxes),
    }
}

/// `triangles.closest_points`: the point of a triangle nearest `p`, and the feature it is on.
#[inline]
fn closest(p: &V3, corners: [&V3; 3], normal: &V3) -> (V3, i8) {
    let [a, b, c] = corners;
    let (mut best, mut q, mut region) = (f64::INFINITY, [0.0; 3], -1i8);
    // Its sides: each one's code, and its first and second corner's.
    for (start, end, side, first, second) in [(a, b, 3, 0, 1), (b, c, 4, 1, 2), (c, a, 5, 2, 0)] {
        let along = less(end, start);
        let length2 = dot(&along, &along);
        let s = if length2 > 0.0 {
            dot(&less(p, start), &along) / length2
        } else {
            0.0
        };
        let s = s.clamp(0.0, 1.0);
        let here = if s <= 0.0 {
            *start
        } else if s >= 1.0 {
            *end
        } else {
            [
                start[0] + s * along[0],
                start[1] + s * along[1],
                start[2] + s * along[2],
            ]
        };
        let gap = less(p, &here);
        let d2 = dot(&gap, &gap);
        if d2 < best {
            best = d2;
            q = here;
            region = if s <= 0.0 {
                first
            } else if s >= 1.0 {
                second
            } else {
                side
            };
        }
    }
    let height = dot(&less(p, a), normal);
    let foot = [
        p[0] - height * normal[0],
        p[1] - height * normal[1],
        p[2] - height * normal[2],
    ];
    let inside = dot(normal, normal) > 0.5
        && height * height <= best
        && [(a, b), (b, c), (c, a)].iter().all(|(start, end)| {
            let edge = less(end, start);
            let out = less(&foot, start);
            let side = [
                edge[1] * out[2] - edge[2] * out[1],
                edge[2] * out[0] - edge[0] * out[2],
                edge[0] * out[1] - edge[1] * out[0],
            ];
            let slack = SLACK * norm(&edge) * (norm(&out) + norm(&edge));
            dot(&side, normal) > slack
        });
    if inside {
        return (foot, 6);
    }
    (q, region)
}

/// What a nearest search finds of a point: its distance squared, the point on the triangle, the triangle, its feature.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct Found {
    d2: f64,
    point: V3,
    triangle: i64,
    region: i64,
}

impl Searched<'_> {
    /// The nearest triangle to a point, and of those as near the lowest-numbered: `slack` past the best so far, no box
    /// is left out (rounding may have a triangle's own distance less than its box's).
    fn nearest(&self, p: &V3, slack: f64, waiting: &mut Vec<(f64, usize)>) -> Found {
        let mut found = Found {
            d2: f64::INFINITY,
            point: [f64::NAN; 3],
            triangle: -1,
            region: -1,
        };
        let mut reach2 = f64::INFINITY;
        waiting.clear();
        waiting.push((0.0, 0));
        while let Some((bound, mut node)) = waiting.pop() {
            if bound > reach2 {
                continue;
            }
            // Down to a leaf by the nearer child, the other left waiting.
            while self.left[node] >= 0 {
                let (l, r) = (self.left[node] as usize, self.right[node] as usize);
                let dl = outside2(p, &self.lo[l], &self.hi[l]);
                let dr = outside2(p, &self.lo[r], &self.hi[r]);
                let (near, far, away) = if dl <= dr { (l, r, dr) } else { (r, l, dl) };
                if away <= reach2 {
                    waiting.push((away, far));
                }
                node = near;
            }
            let first = self.start[node] as usize;
            for &tri in &self.order[first..first + self.count[node] as usize] {
                let k = tri as usize;
                if outside2(p, &self.box_lo[k], &self.box_hi[k]) > reach2 {
                    continue;
                }
                let corners = [
                    &self.corners[0][k],
                    &self.corners[1][k],
                    &self.corners[2][k],
                ];
                let (point, region) = closest(p, corners, &self.normal[k]);
                let gap = less(p, &point);
                let d2 = dot(&gap, &gap);
                if d2 < found.d2 || (d2 == found.d2 && tri < found.triangle) {
                    found = Found {
                        d2,
                        point,
                        triangle: tri,
                        region: i64::from(region),
                    };
                    let reach = d2.sqrt() + slack;
                    reach2 = reach * reach;
                }
            }
        }
        found
    }

    /// Whether a triangle whose box is within `reach` of a point is within `tolerance` of it.
    fn near(&self, p: &V3, reach: f64, tolerance: f64, waiting: &mut Vec<usize>) -> bool {
        let reach2 = reach * reach;
        waiting.clear();
        waiting.push(0);
        while let Some(node) = waiting.pop() {
            if !(outside2(p, &self.lo[node], &self.hi[node]) <= reach2) {
                continue;
            }
            if self.left[node] >= 0 {
                waiting.push(self.right[node] as usize);
                waiting.push(self.left[node] as usize);
                continue;
            }
            let first = self.start[node] as usize;
            for &tri in &self.order[first..first + self.count[node] as usize] {
                let k = tri as usize;
                if !(outside2(p, &self.box_lo[k], &self.box_hi[k]) <= reach2) {
                    continue;
                }
                let corners = [
                    &self.corners[0][k],
                    &self.corners[1][k],
                    &self.corners[2][k],
                ];
                let (point, _) = closest(p, corners, &self.normal[k]);
                if norm(&less(p, &point)) <= tolerance {
                    return true;
                }
            }
        }
        false
    }
}

guarded! {
/// `tree.Tree.nearest`: each point's nearest triangle; `slack`, each point's.
#[no_mangle]
pub unsafe extern "C" fn ftri_nearest(
    at: *const usize,
    nodes: usize,
    boxes: usize,
    p: *const V3,
    slack: *const f64,
    n: usize,
    out: *mut Found,
) {
    let tree = searched(at, nodes, boxes);
    let (p, slack) = (slice::from_raw_parts(p, n), slice::from_raw_parts(slack, n));
    let out = slice::from_raw_parts_mut(out, n);
    shared(n, [out], |first, [out]| {
        let mut waiting = Vec::new();
        for (k, o) in out.iter_mut().enumerate() {
            *o = tree.nearest(&p[first + k], slack[first + k], &mut waiting);
        }
    });
}
}

guarded! {
/// `tree.Tree.near`: whether each point has a triangle within its tolerance, of those whose boxes are within its reach.
#[no_mangle]
pub unsafe extern "C" fn ftri_near(
    at: *const usize,
    nodes: usize,
    boxes: usize,
    p: *const V3,
    reach: *const f64,
    tolerance: *const f64,
    n: usize,
    out: *mut u8,
) {
    let tree = searched(at, nodes, boxes);
    let (p, reach) = (slice::from_raw_parts(p, n), slice::from_raw_parts(reach, n));
    let tolerance = slice::from_raw_parts(tolerance, n);
    let out = slice::from_raw_parts_mut(out, n);
    shared(n, [out], |first, [out]| {
        let mut waiting = Vec::new();
        for (k, o) in out.iter_mut().enumerate() {
            let i = first + k;
            *o = u8::from(tree.near(&p[i], reach[i], tolerance[i], &mut waiting));
        }
    });
}
}

guarded! {
/// `tree.Tree.build`: the tree over `n` boxes, its nodes written into arrays of room for `2 n` and how many there are
/// returned: a node's boxes are halved at the middle one along the longest spread of their centres, until it has `most`.
#[no_mangle]
pub unsafe extern "C" fn ftri_build(
    lo: *const V3,
    hi: *const V3,
    n: usize,
    most: usize,
    node_lo: *mut V3,
    node_hi: *mut V3,
    left: *mut i64,
    right: *mut i64,
    start: *mut i64,
    count: *mut i64,
    order: *mut i64,
) -> usize {
    let (lo, hi) = (slice::from_raw_parts(lo, n), slice::from_raw_parts(hi, n));
    let room = 2 * n;
    let node_lo = slice::from_raw_parts_mut(node_lo, room);
    let node_hi = slice::from_raw_parts_mut(node_hi, room);
    let (left, right) = (
        slice::from_raw_parts_mut(left, room),
        slice::from_raw_parts_mut(right, room),
    );
    let (start, count) = (
        slice::from_raw_parts_mut(start, room),
        slice::from_raw_parts_mut(count, room),
    );
    let order = slice::from_raw_parts_mut(order, n);
    let centre: Vec<V3> = (0..n)
        .map(|k| std::array::from_fn(|a| (lo[k][a] + hi[k][a]) * 0.5))
        .collect();
    for (k, o) in order.iter_mut().enumerate() {
        *o = k as i64;
    }
    let mut level = vec![(0usize, n)];
    let mut made = 0;
    while !level.is_empty() {
        // A level's nodes are numbered in turn; its nodes' children follow them, in their parents' order.
        let mut child = made + level.len();
        let mut below = Vec::new();
        for &(s, e) in &level {
            let (mut l, mut h) = ([f64::INFINITY; 3], [f64::NEG_INFINITY; 3]);
            let (mut cl, mut ch) = (l, h);
            for &k in &order[s..e] {
                let k = k as usize;
                for a in 0..3 {
                    l[a] = l[a].min(lo[k][a]);
                    h[a] = h[a].max(hi[k][a]);
                    cl[a] = cl[a].min(centre[k][a]);
                    ch[a] = ch[a].max(centre[k][a]);
                }
            }
            (node_lo[made], node_hi[made]) = (l, h);
            (start[made], count[made]) = (s as i64, (e - s) as i64);
            if e - s > most {
                let spread = less(&ch, &cl);
                let mut axis = 0;
                for a in 1..3 {
                    if spread[a] > spread[axis] {
                        axis = a;
                    }
                }
                let ranked = |x: &i64, y: &i64| {
                    let (kx, ky) = (centre[*x as usize][axis], centre[*y as usize][axis]);
                    kx.partial_cmp(&ky)
                        .unwrap_or(Ordering::Equal)
                        .then(x.cmp(y))
                };
                let middle = (s + e) / 2;
                let rows = &mut order[s..e];
                let (before, _, _) = rows.select_nth_unstable_by(middle - s, ranked);
                // A leaf's are left in order, as sorting them all leaves them.
                if before.len() <= most {
                    before.sort_unstable_by(ranked);
                }
                if e - middle <= most {
                    order[middle..e].sort_unstable_by(ranked);
                }
                (left[made], right[made]) = (child as i64, child as i64 + 1);
                child += 2;
                below.push((s, middle));
                below.push((middle, e));
            } else {
                (left[made], right[made]) = (-1, -1);
            }
            made += 1;
        }
        level = below;
    }
    made
}
}

/// Two to the minus fifty-third: half the gap past one (`predicates._EPSILON`).
const EPSILON: f64 = 1.0 / 9007199254740992.0;
/// `predicates._O3D_BOUND`, `predicates._O2D_BOUND`: how far, as a share of its terms' sizes, rounding may move a sign's.
const O3D: f64 = (7.0 + 56.0 * EPSILON) * EPSILON;
const O2D: f64 = (3.0 + 16.0 * EPSILON) * EPSILON;

type V2 = [f64; 2];

fn sure(determinant: f64, permanent: f64, bound: f64) -> Option<i8> {
    if determinant.abs() > bound * permanent || permanent == 0.0 {
        return Some(i8::from(determinant > 0.0) - i8::from(determinant < 0.0));
    }
    None
}

/// `predicates.orient3d_filtered`: which side of the plane through `a`, `b`, `c` a point is on; None where rounding may
/// have it wrong.
#[inline]
fn side(a: &V3, b: &V3, c: &V3, d: &V3) -> Option<i8> {
    let (ad, bd, cd) = (less(a, d), less(b, d), less(c, d));
    let (bc, cb) = (bd[0] * cd[1], cd[0] * bd[1]);
    let (ca, ac) = (cd[0] * ad[1], ad[0] * cd[1]);
    let (ab, ba) = (ad[0] * bd[1], bd[0] * ad[1]);
    let determinant = ad[2] * (bc - cb) + bd[2] * (ca - ac) + cd[2] * (ab - ba);
    let permanent = (bc.abs() + cb.abs()) * ad[2].abs()
        + (ca.abs() + ac.abs()) * bd[2].abs()
        + (ab.abs() + ba.abs()) * cd[2].abs();
    sure(determinant, permanent, O3D)
}

/// `predicates.orient2d_filtered`: which way `a`, `b`, `c` turn.
#[inline]
fn turn(a: &V2, b: &V2, c: &V2) -> Option<i8> {
    let left = (a[0] - c[0]) * (b[1] - c[1]);
    let right = (a[1] - c[1]) * (b[0] - c[0]);
    sure(left - right, left.abs() + right.abs(), O2D)
}

/// `intersect._sure_one_side`: the points surely strictly on one side of the plane through `a`, `b`, `c`.
fn one_side(a: &V3, b: &V3, c: &V3, points: &[&V3]) -> bool {
    let first = side(a, b, c, points[0]);
    matches!(first, Some(s) if s != 0) && points[1..].iter().all(|x| side(a, b, c, x) == first)
}

/// `intersect._axis_float`: the axis a triangle's normal is closest to.
fn axis_of(a: &V3, b: &V3, c: &V3) -> usize {
    let (p, q) = (less(b, a), less(c, a));
    let normal = [
        (p[1] * q[2] - p[2] * q[1]).abs(),
        (p[2] * q[0] - p[0] * q[2]).abs(),
        (p[0] * q[1] - p[1] * q[0]).abs(),
    ];
    let mut axis = 0;
    for k in 1..3 {
        if normal[k] > normal[axis] {
            axis = k;
        }
    }
    axis
}

fn flat(p: &V3, axis: usize) -> V2 {
    [p[(axis + 1) % 3], p[(axis + 2) % 3]]
}

/// `intersect._sure_parted_by`: seen in 2D, `own` surely strictly on one side of the line, `others` across it.
fn parted(p: &V2, q: &V2, own: &[&V2], others: &[&V2]) -> bool {
    let Some(first) = turn(p, q, own[0]) else {
        return false;
    };
    first != 0
        && own[1..].iter().all(|x| turn(p, q, x) == Some(first))
        && others.iter().all(|x| turn(p, q, x) == Some(-first))
}

/// `intersect._sure_apart_2d`: two triangles seen along an axis, a line through a side of one parting them.
fn apart_seen(one: [&V3; 3], other: [&V3; 3], axis: usize) -> bool {
    let (f, g) = (one.map(|x| flat(x, axis)), other.map(|x| flat(x, axis)));
    [(&f, &g), (&g, &f)].iter().any(|(mine, theirs)| {
        (0..3).any(|k| {
            let (p, q, r) = (&mine[k], &mine[(k + 1) % 3], &mine[(k + 2) % 3]);
            parted(p, q, &[r], &[&theirs[0], &theirs[1], &theirs[2]])
        })
    })
}

/// `intersect._sure_apart`: two triangles with no corner in common, surely apart.
fn apart(one: [&V3; 3], other: [&V3; 3]) -> bool {
    one_side(one[0], one[1], one[2], &other)
        || one_side(other[0], other[1], other[2], &one)
        || apart_seen(one, other, axis_of(one[0], one[1], one[2]))
        || apart_seen(one, other, axis_of(other[0], other[1], other[2]))
}

/// `intersect._sure_apart_at_corner`: two triangles with one corner in common, surely meeting nowhere else.
fn apart_at_corner(v: &V3, p1: &V3, q1: &V3, p2: &V3, q2: &V3) -> bool {
    if one_side(v, p1, q1, &[p2, q2]) || one_side(v, p2, q2, &[p1, q1]) {
        return true;
    }
    let axis = axis_of(v, p1, q1);
    let [v, p1, q1, p2, q2] = [v, p1, q1, p2, q2].map(|x| flat(x, axis));
    parted(&v, &p1, &[&q1], &[&p2, &q2])
        || parted(&v, &q1, &[&p1], &[&p2, &q2])
        || parted(&v, &p2, &[&q2], &[&p1, &q1])
        || parted(&v, &q2, &[&p2], &[&p1, &q1])
}

/// `intersect._sure_apart_along_side`: two triangles with a side in common, surely meeting only along it.
fn apart_along_side(u: &V3, w: &V3, c1: &V3, c2: &V3) -> bool {
    if matches!(side(u, w, c1, c2), Some(s) if s != 0) {
        return true;
    }
    let axis = axis_of(u, w, c1);
    parted(
        &flat(u, axis),
        &flat(w, axis),
        &[&flat(c1, axis)],
        &[&flat(c2, axis)],
    )
}

/// Whether two triangles of a mesh, by their corners' numbers, surely meet only where they are joined: the proofs
/// `intersect.pairs_meet` tries before it decides exactly. `simple`: the corners whose fans are proved.
fn surely_apart(vertices: &[V3], one: &[i64; 3], other: &[i64; 3], simple: &[u8]) -> bool {
    let at = |k: i64| &vertices[k as usize];
    // Each corner of the one that the other has too, and where.
    let mut both = [(0usize, 0usize); 3];
    let mut n = 0;
    for (i, a) in one.iter().enumerate() {
        if let Some(j) = other.iter().position(|b| a == b) {
            both[n] = (i, j);
            n += 1;
        }
    }
    match n {
        0 => apart(one.map(at), other.map(at)),
        1 => {
            let (i, j) = both[0];
            simple[one[i] as usize] != 0
                || apart_at_corner(
                    at(one[i]),
                    at(one[(i + 1) % 3]),
                    at(one[(i + 2) % 3]),
                    at(other[(j + 1) % 3]),
                    at(other[(j + 2) % 3]),
                )
        }
        2 => {
            let i = 3 - both[0].0 - both[1].0;
            let j = 3 - both[0].1 - both[1].1;
            apart_along_side(
                at(one[(i + 1) % 3]),
                at(one[(i + 2) % 3]),
                at(one[i]),
                at(other[j]),
            )
        }
        _ => false,
    }
}

guarded! {
/// `mesh.MeshShape._meetings`' pairs still to be decided: of every two triangles whose boxes touch, those not surely
/// meeting only where they are joined, in the triangles' order (`one < other`, by the tree's numbers). `faces`: each of
/// the tree's triangles' corners. As many as there is `room` for are written, and how many there are is returned.
#[no_mangle]
pub unsafe extern "C" fn ftri_open(
    at: *const usize,
    boxes: usize,
    vertices: *const V3,
    corners: usize,
    faces: *const [i64; 3],
    simple: *const u8,
    room: usize,
    out: *mut [i64; 2],
) -> usize {
    let at = slice::from_raw_parts(at, 10);
    let nodes = at[9];
    let rows = |k: usize, n: usize| slice::from_raw_parts(at[k] as *const V3, n);
    let whole = |k: usize, n: usize| slice::from_raw_parts(at[k] as *const i64, n);
    let (lo, hi) = (rows(0, nodes), rows(1, nodes));
    let (left, right) = (whole(2, nodes), whole(3, nodes));
    let (start, count) = (whole(4, nodes), whole(5, nodes));
    let order = whole(6, boxes);
    let (box_lo, box_hi) = (rows(7, boxes), rows(8, boxes));
    let vertices = slice::from_raw_parts(vertices, corners);
    let faces = slice::from_raw_parts(faces, boxes);
    let simple = slice::from_raw_parts(simple, corners);
    let touch = |a: &V3, b: &V3, c: &V3, d: &V3| (0..3).all(|k| a[k] <= d[k] && c[k] <= b[k]);
    let found = gathered(boxes, |mine, found: &mut Vec<[i64; 2]>| {
        let mut waiting: Vec<usize> = Vec::new();
        let mut others: Vec<i64> = Vec::new();
        for one in mine {
            let (l, h) = (&box_lo[one], &box_hi[one]);
            others.clear();
            waiting.clear();
            waiting.push(0);
            while let Some(node) = waiting.pop() {
                if !touch(l, h, &lo[node], &hi[node]) {
                    continue;
                }
                if left[node] >= 0 {
                    waiting.push(right[node] as usize);
                    waiting.push(left[node] as usize);
                    continue;
                }
                let first = start[node] as usize;
                for &other in &order[first..first + count[node] as usize] {
                    let j = other as usize;
                    if j > one
                        && touch(l, h, &box_lo[j], &box_hi[j])
                        && !surely_apart(vertices, &faces[one], &faces[j], simple)
                    {
                        others.push(other);
                    }
                }
            }
            others.sort_unstable();
            found.extend(others.iter().map(|&j| [one as i64, j]));
        }
    });
    let out = slice::from_raw_parts_mut(out, room);
    for (o, pair) in out.iter_mut().zip(&found) {
        *o = *pair;
    }
    found.len()
}
}

/// A ray and a triangle it crosses ahead (or, `row` less than nothing, that it grazes one).
struct Crossing {
    ray: usize,
    row: i64,
    t: f64,
    front: bool,
}

/// `triangles.ray_hits`, one ray: which axis it goes along most, and how the others are sheared along it.
struct Ray<'a> {
    from: &'a V3,
    way: &'a V3,
    axes: [usize; 3],
    shear: V3,
}

impl<'a> Ray<'a> {
    fn new(from: &'a V3, way: &'a V3) -> Self {
        let mut k = 0;
        for n in 1..3 {
            if way[n].abs() > way[k].abs() {
                k = n;
            }
        }
        let dz = way[k];
        let (mut kx, mut ky) = ((k + 1) % 3, (k + 2) % 3);
        if dz < 0.0 {
            std::mem::swap(&mut kx, &mut ky);
        }
        Ray {
            from,
            way,
            axes: [kx, ky, k],
            shear: [way[kx] / dz, way[ky] / dz, 1.0 / dz],
        }
    }

    #[inline]
    fn sheared(&self, corner: &V3) -> V3 {
        let local = less(corner, self.from);
        let ([kx, ky, k], [sx, sy, sz]) = (self.axes, self.shear);
        let z = local[k];
        [local[kx] - sx * z, local[ky] - sy * z, sz * z]
    }

    /// Whether it crosses the triangle ahead, how far on, whether it grazes it, and whether it meets its front.
    #[inline]
    fn hits(&self, a: &V3, b: &V3, c: &V3) -> (bool, f64, bool, bool) {
        let ([ax, ay, az], [bx, by, bz], [cx, cy, cz]) =
            (self.sheared(a), self.sheared(b), self.sheared(c));
        let u = cx * by - cy * bx;
        let v = ax * cy - ay * cx;
        let w = bx * ay - by * ax;
        let negative = u < 0.0 || v < 0.0 || w < 0.0;
        let positive = u > 0.0 || v > 0.0 || w > 0.0;
        if negative && positive {
            return (false, 0.0, false, false);
        }
        let det = u + v + w;
        let t = (u * az + v * bz + w * cz) / det;
        let edge = u == 0.0 || v == 0.0 || w == 0.0;
        (
            det != 0.0 && t > 0.0,
            t,
            det == 0.0 || (edge && t > 0.0),
            det > 0.0,
        )
    }

    /// `tree.reached`: whether it may reach a box, widened by `pad`, ahead of its origin.
    #[inline]
    fn reaches(&self, lo: &V3, hi: &V3, pad: f64) -> bool {
        let (mut enter, mut leave) = (f64::NEG_INFINITY, f64::INFINITY);
        for k in 0..3 {
            let (l, h, o, d) = (lo[k] - pad, hi[k] + pad, self.from[k], self.way[k]);
            if d == 0.0 {
                if !(l <= o && o <= h) {
                    return false;
                }
                continue;
            }
            let (t1, t2) = ((l - o) / d, (h - o) / d);
            enter = enter.max(t1.min(t2));
            leave = leave.min(t1.max(t2));
        }
        leave >= enter && leave >= 0.0
    }
}

guarded! {
/// `mesh.MeshShape._cast`: every crossing ahead of each ray, by the ray, then how far on, then the triangle's number;
/// and in `grazed` each ray that meets a triangle exactly on a side or a corner, or lies in its plane. `mine`, `whose`:
/// each triangle's shell and each ray's own, whose crossings are left out; or neither. As many as there is `room` for
/// are written, and how many there are is returned.
#[no_mangle]
pub unsafe extern "C" fn ftri_rays(
    at: *const usize,
    nodes: usize,
    boxes: usize,
    rays: usize,
    from: *const V3,
    ways: *const V3,
    pad: f64,
    mine: *const i64,
    whose: *const i64,
    room: usize,
    out: *const usize,
    grazed: *mut u8,
) -> usize {
    let s = searched(at, nodes, boxes);
    let from = slice::from_raw_parts(from, rays);
    let ways = slice::from_raw_parts(ways, rays);
    let own = (!mine.is_null()).then(|| {
        (
            slice::from_raw_parts(mine, boxes),
            slice::from_raw_parts(whose, rays),
        )
    });
    let found = gathered(rays, |these, found: &mut Vec<Crossing>| {
        let mut waiting: Vec<usize> = Vec::new();
        for ray in these {
            let line = Ray::new(&from[ray], &ways[ray]);
            let first = found.len();
            let mut touched = false;
            waiting.clear();
            waiting.push(0);
            while let Some(node) = waiting.pop() {
                if !line.reaches(&s.lo[node], &s.hi[node], pad) {
                    continue;
                }
                if s.left[node] >= 0 {
                    waiting.push(s.right[node] as usize);
                    waiting.push(s.left[node] as usize);
                    continue;
                }
                let start = s.start[node] as usize;
                for &row in &s.order[start..start + s.count[node] as usize] {
                    let k = row as usize;
                    if own.is_some_and(|(mine, whose)| mine[k] == whose[ray]) {
                        continue;
                    }
                    let (hit, t, touch, front) =
                        line.hits(&s.corners[0][k], &s.corners[1][k], &s.corners[2][k]);
                    touched |= touch;
                    if hit {
                        found.push(Crossing { ray, row, t, front });
                    }
                }
            }
            found[first..].sort_unstable_by(|a, b| a.t.total_cmp(&b.t).then(a.row.cmp(&b.row)));
            if touched {
                found.push(Crossing {
                    ray,
                    row: -1,
                    t: 0.0,
                    front: false,
                });
            }
        }
    });
    let out = slice::from_raw_parts(out, 4);
    let ray = slice::from_raw_parts_mut(out[0] as *mut i64, room);
    let row = slice::from_raw_parts_mut(out[1] as *mut i64, room);
    let t = slice::from_raw_parts_mut(out[2] as *mut f64, room);
    let front = slice::from_raw_parts_mut(out[3] as *mut u8, room);
    let grazed = slice::from_raw_parts_mut(grazed, rays);
    let mut n = 0;
    for hit in &found {
        if hit.row < 0 {
            grazed[hit.ray] = 1;
            continue;
        }
        if n < room {
            ray[n] = hit.ray as i64;
            row[n] = hit.row;
            t[n] = hit.t;
            front[n] = u8::from(hit.front);
        }
        n += 1;
    }
    n
}
}
