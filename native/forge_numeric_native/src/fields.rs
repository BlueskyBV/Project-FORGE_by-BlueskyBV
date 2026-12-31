//! The second kernel's fields (`forge_geom.sdf`), many points at once: each solid's signed distance as its own Python
//! says it, formula by formula, read from two flat arrays (`forge_occ/fields.py` writes them and asks). What is far
//! from a point, by the box round it, isn't asked about it: it could not change the answer.

use crate::outlines::{far_from_sides, sides_of, Side};
use crate::solids::shared;
use std::slice;

type V3 = [f64; 3];

/// A box round a solid, the solid's field no less anywhere outside it than how far away it is.
#[derive(Clone, Copy)]
struct Around {
    lo: V3,
    hi: V3,
}

impl Around {
    /// The square of how far a point is from it: nought inside.
    #[inline(always)]
    fn far2(&self, p: &V3) -> f64 {
        let mut sum = 0.0;
        for k in 0..3 {
            let gap = max(max(self.lo[k] - p[k], p[k] - self.hi[k]), 0.0);
            sum += gap * gap;
        }
        sum
    }
}

enum Profile {
    /// Its middle, half its sides (less its corners' radius), that radius, and its corners cut off (0 for none).
    Rect {
        at: [f64; 2],
        half: [f64; 2],
        round: f64,
        cut: f64,
    },
    Disc {
        at: [f64; 2],
        r: f64,
    },
    /// Its middle, half how far apart its ends' middles are, half its width, and its turn's cosine and sine.
    Slot {
        at: [f64; 2],
        span: f64,
        r: f64,
        turn: [f64; 2],
    },
    Outline(Vec<Side>),
}

enum Solid {
    Box {
        at: V3,
        half: V3,
    },
    Ball {
        at: V3,
        r: f64,
    },
    Rod {
        base: V3,
        axis: V3,
        r: f64,
        height: f64,
    },
    Cone {
        base: V3,
        axis: V3,
        bottom: f64,
        top: f64,
        height: f64,
    },
    Ring {
        at: V3,
        axis: V3,
        big: f64,
        r: f64,
    },
    Half {
        at: V3,
        normal: V3,
    },
    /// Pushed out: its frame, how long, from where, its ends' edges rounded and cut (the start's, the end's), its taper.
    Pushed {
        profile: Profile,
        at: V3,
        axes: [V3; 3],
        long: f64,
        from: f64,
        round: [f64; 2],
        cut: [f64; 2],
        taper: f64,
    },
    /// Turned about an axis: the ways across it the turn is measured from, and the turn (none: all the way round).
    Turned {
        profile: Profile,
        at: V3,
        axis: V3,
        ways: [V3; 2],
        turn: Option<[f64; 3]>,
    },
    Moved {
        solid: usize,
        turn: [V3; 3],
        by: V3,
    },
    Union(Vec<usize>),
    Common(Vec<usize>),
    Less {
        base: usize,
        tools: Vec<usize>,
    },
}

/// A field: its solids, each made of earlier ones, and the box round each.
pub struct Field {
    solids: Vec<(Solid, Around)>,
}

#[inline(always)]
fn max(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn min(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

#[inline(always)]
fn dot(a: &V3, b: &V3) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline(always)]
fn less(a: &V3, b: &V3) -> V3 {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

/// Along an axis from a point of it, and how far from it.
#[inline(always)]
fn along(p: &V3, base: &V3, axis: &V3) -> (f64, V3, f64) {
    let d = less(p, base);
    let t = dot(&d, axis);
    let out = [d[0] - t * axis[0], d[1] - t * axis[1], d[2] - t * axis[2]];
    (t, out, dot(&out, &out).sqrt())
}

/// The distance to a corner two half-planes make, `a` past the one and `b` past the other.
#[inline(always)]
fn corner(a: f64, b: f64) -> f64 {
    let (x, y) = (max(a, 0.0), max(b, 0.0));
    (x * x + y * y).sqrt() + min(max(a, b), 0.0)
}

impl Profile {
    #[inline(always)]
    fn at(&self, u: f64, v: f64) -> f64 {
        match self {
            Profile::Rect {
                at,
                half,
                round,
                cut,
            } => {
                let (au, av) = ((u - at[0]).abs(), (v - at[1]).abs());
                let found = corner(au - (half[0] - round), av - (half[1] - round)) - round;
                if *cut > 0.0 {
                    max(found, (au + av - (half[0] + half[1] - cut)) / 2f64.sqrt())
                } else {
                    found
                }
            }
            Profile::Disc { at, r } => {
                let (x, y) = (u - at[0], v - at[1]);
                (x * x + y * y).sqrt() - r
            }
            Profile::Slot { at, span, r, turn } => {
                let (du, dv) = (u - at[0], v - at[1]);
                let (lu, lv) = (du * turn[0] - dv * turn[1], du * turn[1] + dv * turn[0]);
                let held = min(max(lu, -span), *span);
                ((lu - held) * (lu - held) + lv * lv).sqrt() - r
            }
            Profile::Outline(sides) => far_from_sides(u, v, sides),
        }
    }
}

impl Field {
    fn at(&self, k: usize, p: &V3) -> f64 {
        match &self.solids[k].0 {
            Solid::Box { at, half } => {
                let a = [
                    (p[0] - at[0]).abs() - half[0],
                    (p[1] - at[1]).abs() - half[1],
                    (p[2] - at[2]).abs() - half[2],
                ];
                let o = [max(a[0], 0.0), max(a[1], 0.0), max(a[2], 0.0)];
                dot(&o, &o).sqrt() + min(max(max(a[0], a[1]), a[2]), 0.0)
            }
            Solid::Ball { at, r } => {
                let d = less(p, at);
                dot(&d, &d).sqrt() - r
            }
            Solid::Rod {
                base,
                axis,
                r,
                height,
            } => {
                let (t, _, out) = along(p, base, axis);
                corner(out - r, (t - height / 2.0).abs() - height / 2.0)
            }
            Solid::Cone {
                base,
                axis,
                bottom,
                top,
                height,
            } => {
                let (t, _, qx) = along(p, base, axis);
                let h = height / 2.0;
                let qy = t - h;
                let ca = [
                    qx - min(qx, if qy < 0.0 { *bottom } else { *top }),
                    qy.abs() - h,
                ];
                let k2 = [top - bottom, 2.0 * h];
                let t = ((top - qx) * k2[0] + (h - qy) * k2[1]) / (k2[0] * k2[0] + k2[1] * k2[1]);
                let t = min(max(t, 0.0), 1.0);
                let cb = [qx - top + k2[0] * t, qy - h + k2[1] * t];
                let far = min(ca[0] * ca[0] + ca[1] * ca[1], cb[0] * cb[0] + cb[1] * cb[1]).sqrt();
                if cb[0] < 0.0 && ca[1] < 0.0 {
                    -far
                } else {
                    far
                }
            }
            Solid::Ring { at, axis, big, r } => {
                let (t, _, out) = along(p, at, axis);
                (out - big).hypot(t) - r
            }
            Solid::Half { at, normal } => dot(&less(p, at), normal),
            Solid::Pushed {
                profile,
                at,
                axes,
                long,
                from,
                round,
                cut,
                taper,
            } => {
                let d = less(p, at);
                let (u, v, w) = (dot(&d, &axes[0]), dot(&d, &axes[1]), dot(&d, &axes[2]));
                let mut planar = profile.at(u, v);
                let middle = from + long / 2.0;
                if *taper != 0.0 {
                    planar = (planar + (w - from) * taper) / (1.0 + taper * taper).sqrt();
                }
                let axial = (w - middle).abs() - long / 2.0;
                let end = usize::from(w > middle);
                let found = corner(planar + round[end], axial + round[end]) - round[end];
                if cut[end] > 0.0 {
                    max(found, (planar + axial + cut[end]) / 2f64.sqrt())
                } else {
                    found
                }
            }
            Solid::Turned {
                profile,
                at,
                axis,
                ways,
                turn,
            } => {
                let (t, out, far) = along(p, at, axis);
                let found = profile.at(far, t);
                let Some([cos, sin, half]) = turn else {
                    return found;
                };
                let (x, y) = (dot(&out, &ways[0]), dot(&out, &ways[1]));
                let (a, b) = (-y, y * cos - x * sin);
                max(found, if *half > 0.0 { max(a, b) } else { min(a, b) })
            }
            Solid::Moved { solid, turn, by } => {
                let d = less(p, by);
                // (The turn's inverse is its rows for its columns.)
                let q =
                    [0, 1, 2].map(|k| d[0] * turn[0][k] + d[1] * turn[1][k] + d[2] * turn[2][k]);
                self.at(*solid, &q)
            }
            Solid::Union(parts) => {
                let mut found = f64::INFINITY;
                for &k in parts {
                    // One farther than another is near changes nothing.
                    if found > 0.0 && self.solids[k].1.far2(p) >= found * found {
                        continue;
                    }
                    if found <= 0.0 && self.solids[k].1.far2(p) > 0.0 {
                        continue;
                    }
                    found = min(found, self.at(k, p));
                }
                found
            }
            Solid::Common(parts) => {
                let mut found = f64::NEG_INFINITY;
                for &k in parts {
                    found = max(found, self.at(k, p));
                }
                found
            }
            Solid::Less { base, tools } => {
                let mut found = self.at(*base, p);
                for &k in tools {
                    // Nor does a cut farther off than the surface is.
                    let far = self.solids[k].1.far2(p);
                    if far > 0.0 && (found >= 0.0 || far >= found * found) {
                        continue;
                    }
                    found = max(found, -self.at(k, p));
                }
                found
            }
        }
    }
}

/// What two flat arrays hold, read in the order it was written.
struct Reader<'a> {
    ints: slice::Iter<'a, i64>,
    floats: slice::Iter<'a, f64>,
}

impl Reader<'_> {
    fn int(&mut self) -> Option<i64> {
        self.ints.next().copied()
    }

    fn float(&mut self) -> Option<f64> {
        self.floats.next().copied()
    }

    fn many<const N: usize>(&mut self) -> Option<[f64; N]> {
        let mut found = [0.0; N];
        for x in &mut found {
            *x = self.float()?;
        }
        Some(found)
    }

    /// Some earlier solids, by their places.
    fn earlier(&mut self, before: usize) -> Option<Vec<usize>> {
        let n = usize::try_from(self.int()?).ok()?;
        (0..n)
            .map(|_| usize::try_from(self.int()?).ok().filter(|&k| k < before))
            .collect()
    }

    fn profile(&mut self) -> Option<Profile> {
        Some(match self.int()? {
            0 => Profile::Rect {
                at: self.many()?,
                half: self.many()?,
                round: self.float()?,
                cut: self.float()?,
            },
            1 => Profile::Disc {
                at: self.many()?,
                r: self.float()?,
            },
            2 => Profile::Slot {
                at: self.many()?,
                span: self.float()?,
                r: self.float()?,
                turn: self.many()?,
            },
            3 => {
                let n = usize::try_from(self.int()?).ok()?;
                let corners: Option<Vec<[f64; 2]>> = (0..n).map(|_| self.many()).collect();
                Profile::Outline(sides_of(&corners?))
            }
            _ => return None,
        })
    }

    fn solid(&mut self, before: usize) -> Option<Solid> {
        Some(match self.int()? {
            0 => Solid::Box {
                at: self.many()?,
                half: self.many()?,
            },
            1 => Solid::Ball {
                at: self.many()?,
                r: self.float()?,
            },
            2 => Solid::Rod {
                base: self.many()?,
                axis: self.many()?,
                r: self.float()?,
                height: self.float()?,
            },
            3 => Solid::Cone {
                base: self.many()?,
                axis: self.many()?,
                bottom: self.float()?,
                top: self.float()?,
                height: self.float()?,
            },
            4 => Solid::Ring {
                at: self.many()?,
                axis: self.many()?,
                big: self.float()?,
                r: self.float()?,
            },
            5 => Solid::Half {
                at: self.many()?,
                normal: self.many()?,
            },
            6 => Solid::Pushed {
                profile: self.profile()?,
                at: self.many()?,
                axes: [self.many()?, self.many()?, self.many()?],
                long: self.float()?,
                from: self.float()?,
                round: self.many()?,
                cut: self.many()?,
                taper: self.float()?,
            },
            7 => Solid::Turned {
                profile: self.profile()?,
                at: self.many()?,
                axis: self.many()?,
                ways: [self.many()?, self.many()?],
                turn: if self.int()? != 0 {
                    Some(self.many()?)
                } else {
                    None
                },
            },
            8 => Solid::Moved {
                solid: *self.earlier(before)?.first()?,
                turn: [self.many()?, self.many()?, self.many()?],
                by: self.many()?,
            },
            9 => Solid::Union(self.earlier(before)?),
            10 => Solid::Common(self.earlier(before)?),
            11 => {
                let base = *self.earlier(before)?.first()?;
                Solid::Less {
                    base,
                    tools: self.earlier(before)?,
                }
            }
            _ => return None,
        })
    }

    fn field(&mut self) -> Option<Field> {
        let n = usize::try_from(self.int()?).ok()?;
        let mut solids = Vec::new();
        for k in 0..n {
            let solid = self.solid(k)?;
            solids.push((
                solid,
                Around {
                    lo: self.many()?,
                    hi: self.many()?,
                },
            ));
        }
        Some(Field { solids })
    }
}

guarded! {
/// A field from the two arrays its solids are written in; null where they don't say one.
#[no_mangle]
pub unsafe extern "C" fn ffield_make(
    ints: *const i64,
    n: usize,
    floats: *const f64,
    m: usize,
) -> *mut Field {
    let mut read = Reader {
        ints: slice::from_raw_parts(ints, n).iter(),
        floats: slice::from_raw_parts(floats, m).iter(),
    };
    match read.field() {
        Some(field)
            if read.ints.len() == 0 && read.floats.len() == 0 && !field.solids.is_empty() =>
        {
            Box::into_raw(Box::new(field))
        }
        _ => std::ptr::null_mut(),
    }
}
}

guarded! {
#[no_mangle]
pub unsafe extern "C" fn ffield_free(field: *mut Field) {
    drop(Box::from_raw(field));
}
}

guarded! {
/// The field of its `k`-th solid at each of `n` points.
#[no_mangle]
pub unsafe extern "C" fn ffield_at(
    field: *const Field,
    k: usize,
    p: *const f64,
    n: usize,
    out: *mut f64,
) {
    let field = &*field;
    let p = slice::from_raw_parts(p as *const V3, n);
    let k = k.min(field.solids.len() - 1);
    shared(n, [slice::from_raw_parts_mut(out, n)], |first, [out]| {
        for (o, q) in out.iter_mut().zip(&p[first..]) {
            *o = field.at(k, q);
        }
    });
}
}
