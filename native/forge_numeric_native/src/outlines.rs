//! How far points of a plane are from a closed outline of straight sides, less than nought inside it: the second
//! kernel's own arithmetic (`forge_geom.sdf.SketchProfile.distance`), side by side and bit by bit
//! (`forge_occ/fields.py` asks it in its place).

use crate::solids::shared;
use std::slice;

/// Points looked at together, each side against all of them.
const TOGETHER: usize = 8;

/// A side: where it starts, how far it goes each way, where it ends across, and its length squared.
pub(crate) struct Side {
    x: f64,
    y: f64,
    ex: f64,
    ey: f64,
    end: f64,
    long: f64,
}

#[inline(always)]
fn signed<const TOGETHER: usize>(u: &[f64], v: &[f64], sides: &[Side], out: &mut [f64]) {
    for ((u, v), out) in u
        .chunks(TOGETHER)
        .zip(v.chunks(TOGETHER))
        .zip(out.chunks_mut(TOGETHER))
    {
        let (mut p, mut q) = ([0.0; TOGETHER], [0.0; TOGETHER]);
        p[..u.len()].copy_from_slice(u);
        q[..v.len()].copy_from_slice(v);
        let (mut least, mut odd) = ([f64::INFINITY; TOGETHER], [0u64; TOGETHER]);
        for s in sides {
            for k in 0..TOGETHER {
                let (wx, wy) = (p[k] - s.x, q[k] - s.y);
                let along = (wx * s.ex + wy * s.ey) / s.long;
                let along = if along > 0.0 { along } else { 0.0 };
                let along = if along < 1.0 { along } else { 1.0 };
                let (dx, dy) = (wx - s.ex * along, wy - s.ey * along);
                let far = dx * dx + dy * dy;
                least[k] = if far < least[k] { far } else { least[k] };
                let (past, short, left) = (q[k] >= s.y, q[k] < s.end, s.ex * wy > s.ey * wx);
                odd[k] ^= ((past & short & left) | (!past & !short & !left)) as u64;
            }
        }
        for (k, o) in out.iter_mut().enumerate() {
            let far = least[k].sqrt();
            *o = if odd[k] == 1 { -far } else { far };
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn signed_avx2(u: &[f64], v: &[f64], sides: &[Side], out: &mut [f64]) {
    signed::<TOGETHER>(u, v, sides, out)
}

/// The sides of the outline through these corners, each to the next, the last to the first.
pub(crate) fn sides_of(corners: &[[f64; 2]]) -> Vec<Side> {
    let next = corners.iter().cycle().skip(1);
    corners
        .iter()
        .zip(next)
        .map(|(&[x, y], &[to, end])| {
            let (ex, ey) = (to - x, end - y);
            Side {
                x,
                y,
                ex,
                ey,
                end,
                long: (ex * ex + ey * ey).max(1e-300),
            }
        })
        .collect()
}

/// `signed` for one point.
#[inline]
pub(crate) fn far_from_sides(u: f64, v: f64, sides: &[Side]) -> f64 {
    let mut out = [0.0];
    signed::<1>(&[u], &[v], sides, &mut out);
    out[0]
}

guarded! {
/// Each of `n` points' (`u`, `v`) distance from the outline through `corners` (`m` of them, each its two places), less
/// than nought inside it.
#[no_mangle]
pub unsafe extern "C" fn fout_signed(
    u: *const f64,
    v: *const f64,
    n: usize,
    corners: *const f64,
    m: usize,
    out: *mut f64,
) {
    let (u, v) = (slice::from_raw_parts(u, n), slice::from_raw_parts(v, n));
    let at = slice::from_raw_parts(corners as *const [f64; 2], m);
    let sides = sides_of(at);
    shared(n, [slice::from_raw_parts_mut(out, n)], |first, [out]| {
        let (u, v) = (&u[first..first + out.len()], &v[first..first + out.len()]);
        #[cfg(target_arch = "x86_64")]
        if std::is_x86_feature_detected!("avx2") {
            return unsafe { signed_avx2(u, v, &sides, out) };
        }
        signed::<TOGETHER>(u, v, &sides, out)
    });
}
}
