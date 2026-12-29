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

use super::solids::{dot, less, norm, outside2, shared, V3};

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
