//! B-spline curves and surfaces at many parameters (`forge_checks.stepgeom`), bit for bit: the basis by de Boor's
//! recurrence, and the poles summed with it, in the order the NumPy code does each.

use crate::solids::shared;
use std::slice;

/// The highest degree there is a form for.
const DEGREE: usize = 25;

/// One way of a spline: its knots, its degree, how many poles.
#[derive(Clone, Copy)]
struct Way<'a> {
    knots: &'a [f64],
    degree: usize,
    count: usize,
}

impl Way<'_> {
    /// The way of its derivative: a degree less, its first and last knots left out.
    fn less(&self) -> Self {
        Way {
            knots: &self.knots[1..self.knots.len() - 1],
            degree: self.degree - 1,
            count: self.count - 1,
        }
    }

    /// The first of the `degree + 1` basis functions that aren't nought at `t`, and their values.
    #[inline(always)]
    fn basis(&self, t: f64, values: &mut [f64; DEGREE + 1]) -> usize {
        let (knots, degree) = (self.knots, self.degree);
        let after = knots.partition_point(|&k| k <= t);
        let span = after.saturating_sub(1).max(degree).min(self.count - 1);
        values[0] = 1.0;
        for j in 1..=degree {
            let mut saved = 0.0;
            for r in 0..j {
                let (right, left) = (knots[span + r + 1] - t, t - knots[span + 1 + r - j]);
                let part = values[r] / (right + left);
                values[r] = saved + right * part;
                saved = left * part;
            }
            values[j] = saved;
        }
        span - degree
    }
}

/// Whether a way is one the code above can go along.
fn sound(way: &Way) -> bool {
    (1..=DEGREE).contains(&way.degree)
        && way.count > way.degree
        && way.knots.len() == way.count + way.degree + 1
        && way.knots.windows(2).all(|k| k[0] <= k[1])
}

guarded! {
/// A curve's net (its poles, `wide` numbers each) and its derivative's, each summed at each of `n` parameters: written
/// to `points` and `ways`. Nought where it can't be done.
#[no_mangle]
pub unsafe extern "C" fn fspl_curve(
    knots: *const f64,
    m: usize,
    degree: usize,
    nets: *const *const f64,
    wide: usize,
    t: *const f64,
    n: usize,
    points: *mut f64,
    ways: *mut f64,
) -> usize {
    if m <= degree + 1 || !(1..=4).contains(&wide) {
        return 0;
    }
    let way = Way {
        knots: slice::from_raw_parts(knots, m),
        degree,
        count: m - degree - 1,
    };
    if !sound(&way) {
        return 0;
    }
    let less = way.less();
    let nets = slice::from_raw_parts(nets, 2);
    let net = slice::from_raw_parts(nets[0], way.count * wide);
    let turns = slice::from_raw_parts(nets[1], less.count * wide);
    let t = slice::from_raw_parts(t, n);
    let out = [
        slice::from_raw_parts_mut(points, n * wide),
        slice::from_raw_parts_mut(ways, n * wide),
    ];
    let [points, ways] = out;
    let mut values = [0.0; DEGREE + 1];
    for (k, &t) in t.iter().enumerate() {
        for (way, net, out) in [(&way, net, &mut *points), (&less, turns, &mut *ways)] {
            let first = way.basis(t, &mut values);
            let out = &mut out[k * wide..(k + 1) * wide];
            for (d, o) in out.iter_mut().enumerate() {
                let mut found = values[0] * net[first * wide + d];
                for j in 1..=way.degree {
                    found += values[j] * net[(first + j) * wide + d];
                }
                *o = found;
            }
        }
    }
    1
}
}

guarded! {
/// A surface's net (its poles, `wide` numbers each, those along its second parameter together), and its derivatives'
/// along each, summed at each of `n` places (`u`, `v`): written to `points`, `along_u`, `along_v`. Nought where it can't
/// be done.
#[no_mangle]
pub unsafe extern "C" fn fspl_surface(
    knots: *const *const f64,
    m: *const usize,
    degrees: *const usize,
    nets: *const *const f64,
    wide: usize,
    u: *const f64,
    v: *const f64,
    n: usize,
    out: *const *mut f64,
) -> usize {
    let (knots, m) = (slice::from_raw_parts(knots, 2), slice::from_raw_parts(m, 2));
    let degrees = slice::from_raw_parts(degrees, 2);
    if (0..2).any(|k| m[k] <= degrees[k] + 1) || !(1..=4).contains(&wide) {
        return 0;
    }
    let way = |k: usize| Way {
        knots: slice::from_raw_parts(knots[k], m[k]),
        degree: degrees[k],
        count: m[k] - degrees[k] - 1,
    };
    let (a, b) = (way(0), way(1));
    if !sound(&a) || !sound(&b) {
        return 0;
    }
    let (a_less, b_less) = (a.less(), b.less());
    let nets = slice::from_raw_parts(nets, 3);
    let net = |k: usize, i: &Way, j: &Way| slice::from_raw_parts(nets[k], i.count * j.count * wide);
    let nets = [net(0, &a, &b), net(1, &a_less, &b), net(2, &a, &b_less)];
    let (u, v) = (slice::from_raw_parts(u, n), slice::from_raw_parts(v, n));
    let out = slice::from_raw_parts(out, 3);
    let places = |k: usize| slice::from_raw_parts_mut(out[k] as *mut [f64; 4], n);
    shared(n, [places(0), places(1), places(2)], |first, out| {
        let mut values = [[0.0; DEGREE + 1]; 4];
        for k in 0..out[0].len() {
            let (u, v) = (u[first + k], v[first + k]);
            let [in_u, less_u, in_v, less_v] = &mut values;
            let (i, i_less) = (a.basis(u, in_u), a_less.basis(u, less_u));
            let (j, j_less) = (b.basis(v, in_v), b_less.basis(v, less_v));
            let sums = [
                (i, &*in_u, a.degree, j, &*in_v, b.degree, b.count),
                (
                    i_less,
                    &*less_u,
                    a_less.degree,
                    j,
                    &*in_v,
                    b.degree,
                    b.count,
                ),
                (
                    i,
                    &*in_u,
                    a.degree,
                    j_less,
                    &*less_v,
                    b_less.degree,
                    b_less.count,
                ),
            ];
            for (which, (i, along_u, p, j, along_v, q, across)) in sums.into_iter().enumerate() {
                let mut found = [0.0; 4];
                for (k, one) in along_u[..=p].iter().enumerate() {
                    let row = ((i + k) * across + j) * wide;
                    for (m, other) in along_v[..=q].iter().enumerate() {
                        let share = one * other;
                        let pole = &nets[which][row + m * wide..row + (m + 1) * wide];
                        for (f, x) in found.iter_mut().zip(pole) {
                            *f += share * x;
                        }
                    }
                }
                out[which][k] = found;
            }
        }
    });
    1
}
}
