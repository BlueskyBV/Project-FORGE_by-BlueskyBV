# Forge V2, stage 4b.0d1: the judge on a compiled core

Status (30 December 2026): **step 1 built** (today's judge's hot paths ported
to Rust, the same numbers), begun early, inside 4b.0c, because the broad
fuzz that closes 4b.0c waits on the judge's own arithmetic and on little
else. Step 2 is begun (4), and step 5: where what leans meets its face (6), and
what no surface measures (7, 8). Steps 3, 4 and 6 are not. Companion to
[V2-stage4b.md](V2-stage4b.md), 2.1 (4b.0d) and 2.2 items 4, 5, 9 and 24; the
decisions are [ADR-0024](adr/0024-compiled-trust-core.md) and
[ADR-0037](adr/0037-the-same-numbers-on-every-machine.md).

---

## 1. What d1 does, and in what order

1. **Today's judge ported**, proven to give identical answers on every test
   and on stage 4's seeds, the Python kept as its specification and held to
   the compiled code in CI from then on.
2. **The built side's queries**: nearest points on OpenCascade's analytic
   faces (`forge_occ.uvclass`, `view._feet`), the mesh judge's
   (`forge_checks.mesh`, `convex`), face accounting's matching.
3. **The speed gate** measured (ADR-0027), before 4b.1's counted runs.
4. **The certified interval type** and robust predicates (ADR-0024), and
   the new solids written in the core, each with its Python twin.
5. **Certified face-face intersections**, with convex, concave and tangent
   edge classes (item 9): 3b's torus, a leaning hole's rim, a leaning item's
   joint, and the rows V2-gaps.md gives d1.
6. **The reader** of STEP files (items 5 and 24), and the continuity check.

## 2. Step 1: where, and why there

ADR-0024 plans a crate of its own, `forge_core`, with PyO3. ADR-0037 then
shipped a library with a C interface for kernels over arrays of floats, kept
PyO3's crate "for what needs Python objects", and gave the library what this
step needs already: every platform's build committed with the project, no
install step on the laptop, one file for every Python, its source digest and
self-test read at load, and NumPy computing the same bits wherever it can't be
used. The judge's hot paths are kernels over arrays of floats. So they are a
second module of it (`native/forge_numeric_native/src/solids.rs`), with no
crate added: nothing new to vendor, audit or trust. The threads are the
standard library's (`std::thread::scope`), not rayon's. `forge_core` keeps its
place for steps 4 to 6 if they need Python objects; whether they do is
decided there.

## 3. What is compiled

`forge_checks.compiled` writes a part's steps once into two flat arrays (each
solid's kind and sizes, each union's, intersection's and difference's parts,
their boxes, the tree over them), and the library reads them into its own.
Then, for many points at once:

| Asked | The Python it stands for |
|---|---|
| Which side of the part each point is on, and how it is told | `oracle._replay`, `csg`'s bounds and sides, the first-order models at a surface |
| At most how far the part's surface is from each point | `oracle._fold` |
| Where lines and circles cross each step's surface | `oracle._places`, `_around` (the circle's polynomial roots by Aberth's iteration, as `forge_numeric.roots`) |
| Points on the steps' surfaces, and whether another surface comes near a cell | `shapes`' patches, `oracle._near_other`, `_settle_cells` |
| The coverage radius at each point | `view.Resolution.at` |

A point the compiled code can't settle (one on a surface whose first-order
models must say more than it does) is handed back, and the Python settles it.
A solid it has no form for hands the whole part back.

**The same numbers.** Every operation is the Python's, in its order, on
ADR-0037's elementary functions; Rust fuses and reorders none. So the answers
are equal, not near (but for the sign of a nought, which nothing reads):
`tests/test_v2_checks_compiled.py` holds them to each other on every solid the
judge has, on random points, on points on every surface, a millionth of a
millimetre off it and a third of a nanometre inside it, on lines along the
axes and any way, on circles, and on a whole coverage; and `native.yml` runs
it on every platform the library is built for. 101 of the fuzz's kept drafts
were held so too, whole.

**Threads.** One question can be shared among threads; each point's answer is
its own, so it is the same however they are shared. `forge build` takes every
core for one part's judging; counted runs, a worker a core already, take one.

## 4. What it gives

Measured on the build machine (2 cores, one thread), 28 December 2026:

| Part | Before | After |
|---|---|---|
| The oracle's coverage, 40 drafts drawn from the kept fuzz | 9 to 10 times | 1 |
| A hollow box, every edge rounded 2 mm (seed 2501): its judge made and its B-rep judged | 2.5 min | 20 to 30 s |
| Letters and a thread (seed 1227): its judge made | 67 s | 9 s |

What is left of a part's time is OpenCascade's own building, the mesh judge
and the nearest points on its faces: steps 2 and 3.

A cone, a turned outline or a rounding's torus lying on, or tangent to,
another's surface was split to the finest all round that: a point on an
outline, off it by its last digits alone, had for its normal the way those
digits went, so two cones on one surface weren't told to be one; and nothing
bounded a torus beside a cell, as a turned outline is bounded (V2-stage4.md,
13.11). Both are now, in both programs: a cone eight items are cut to, its end
rounded 24 mm, was covered from 53 million cells, and is from 6 million (136 s,
16 now). And a surface many of the steps' solids share, a ball's most of all,
is covered once (13.12): 876,000 points of a ball with twelve lugs before,
240,000 now, 18 s and 8.

Begun of step 2. Compiled: the tree of boxes over a mesh's triangles, each
point's nearest triangle in it, and whether one is within a tolerance
(`native/forge_numeric_native/src/triangles.rs`; `forge_checks.tree` calls it).
What each answer is no longer depends on the way down the tree: of triangles
as near, the lowest-numbered, looked for as far past the best as rounding may
have a triangle nearer than its box. Held to the NumPy by
`tests/test_v2_checks_tree.py` on soups, a flat grid whose points are as near
several, and points a tenth of a micrometre off. The second kernel's
comparison asks it four times over: 22 s of a small part before, 16 after.
So are whether a mesh meets itself (`Tree.open_pairs`: of every two triangles
whose boxes touch, those that the floating-point proofs of
`forge_checks.intersect` leave open, which alone are then decided exactly: a
file of 600,000 triangles, 40 s before and 5 after) and the rays its sides and
its depths are told by (`Tree.crossings`), each held to the NumPy to the bit or,
of the first, to the exact answer on soups of whole numbers.
In NumPy (`forge_occ.evaluate`, `uvclass`): points and
derivatives of any exact face, which are on it, and where rays cross it
(`rays`), in arrays. And what the
exit's own programs cost beside the judge, the same answers for less
(`forge_eval.truth`: points put in order and held only to the boxes that meet
theirs; a cut's way out asked at many depths at once): the generator's mutants
of 40 parts 165 s before, 90 after, every draft, truth and mutant the same.
Generated parts 0 to 23 through the exit harness, build, judge, grade and
mutant, on the build machine with nothing else running: a median of 12 s. The
speed gate asks 6 (ADR-0027).

## 5. The second kernel beside the rest

Holding the two kernels' parts together takes a small part's `forge build` as
long as its three files, and neither waits for the other. Where a machine has
two cores or more, `forge build` starts a process for it with the build
(`forge_occ.beside`), asks it once the part is judged, and reads its answer
once the files are made: the same document, the exact part made again from it
there, and its digest given back with the answer. An answer of any other part
isn't taken, nor is there one where the process ended without: then the
question is asked in the build's own process, as it was
(`tests/test_v2_occ_beside.py`: the same verdict and record either way). A part
of three items: 19 s before, 14 after, on two cores. What is left of it is
V1's own field and its meshes, which stay as they are.

## 6. Where what leans meets its face (of step 5, begun 29 December 2026)

A leaning post's or block's joint, a leaning boss's or cylinder's, and a
leaning hole's rim, rounded; and a leaning box's joint bevelled. V2-gaps.md
gave them to step 5's certified intersections of faces. A plane and a
cylinder need none: everything about the ball that rolls between them is a
closed form, so these are exact now, and what step 5 certifies is left the
harder faces.

**What the ball leaves.** For a round side of radius `R` leaning `t` from the
face's normal `n`, a ball of radius `r` rolled round the corner keeps its
centre `r` off the face and `R + r` from the axis: an ellipse of half axes
`(R + r)/cos t` and `R + r`. It rests on the face along that ellipse moved
down by `r`, and on the side along the side's section by one plane. What it
leaves of the corner is what is past the face, outside the side, within the
upright wall over the first curve, under that plane, and out of the pipe of
radius `r` round the ellipse (`rounds.OvalEdge.node`; held to the ball itself,
its centre anywhere it can be, on 60,000 points at each of fifteen tilts and
sizes). A hole's rim is the same corner turned over. A box's four sides meet
the face in straight edges, each at its own angle, which the judge's sections
had already.

**The judge.** Two new solids (`forge_checks.ovals`): an ellipse's prism, and
the pipe round one. Both rest on one question, the ellipse's point nearest a
point of its plane, answered by Newton's method on a function convex all the
way to its root, in sums, products, quotients and square roots alone: the same
bits everywhere. A line's crossings of a pipe are found by halving, its
distance changing no faster than the way along the line. A fillet there is
measured as the radius of the ball that leaves the surface nearest the built
points (`kinds.surfaces.fitted_rolled`). The compiled core has both, bit for
bit the Python's: a small leaning boss with its joint rounded is judged in 1.9
seconds (by the Python alone, 4), an upright one in 1.

**OpenCascade's own fillet isn't the ball's.** Along such an edge its section
is a disc square to the edge; the ball's own is square to the way its centre
goes. For a boss 8 mm across leaning 20 degrees, its joint rounded 1.5 mm, the
two are 2.5 micrometres apart, however closely OpenCascade is asked to fit its
own: the judge told them apart at once. So Forge makes the ball's surface
itself (`forge_occ.rolled`). It is a rational surface, exactly: by the angle
round the axis, the three weighted poles of the ball's arc are polynomials of
degree 2 in its cosine and sine. The corner is sewn of that, a ring of the
face and a band of the side, and joined to the part or taken from it.

**The solver** (`forge_spec.items.checks._leaning`) tells how big a rounding
fits: the face beyond the foot on every side, further on the side it leans
towards; the side up from it, or a hole's wall down; and how tightly the
ellipse bends, which a ball must be smaller than to roll round it. What is on
the face or on the leaning item's sides within it is asked about.

A joint named from the face's side (`of` the plate, `where_meets` the boss)
was told it names no edge the shape has: a CAN'T for a part that can. It is
the same joint now.

**The generator and the fuzz.** The generator rounds them last, now and then,
from a stream of its own: one part in thirty-seven of its corpus has one, and
every other is as it was. Its truth says what a ball leaves by what that means
(`forge_eval.truth.OvalRing`): no ball that keeps out of the face and the side
reaches it, the nearest its middle can be looked for all round them. It has no
line in common with the judge's closed form, and the two are one on every point
asked. The truth is built as a mesh and as a B-rep too, both judged, and its
mutants turned back. The broad fuzz draws them from seed 600,000 on
(`tests/v2_fuzz.py`).

Tests: `tests/test_v2_checks_ovals.py`, `tests/test_v2_leaning_joints.py`,
`tests/test_v2_eval_leaning.py`.

## 7. A number no surface measures (30 December 2026)

A check fits a surface of the built part and reads the number off it. Where the
spec's part has no such surface, or has one nothing fits, the field was left
unchecked and the part was VERIFIED EXCEPT it. Of a hundred ordinary drafts
the fuzz draws, about one in five left something so: a hole's depth, its floor
in another's air; a boss's place from an outline's edge that is a corner, or
from the edge of a rod threaded all along; a hollow's wall with no face on both
sides; letters' depth, their tops cut away.

Each such number is told now by what it does to the part. The judge makes the
spec's shape again with that one number a little more, and a little less
(`forge_checks.varied`: three times as far as a point must be from both shapes'
surfaces to tell them; 5 degrees; one copy; twice that, then four times, where
that tells nothing), and finds points in one shape and out of the other, as it
does for a choice (`telling`). They are the field's own check, of the kind
`told`: a part with that number so wrong fails it. That shows the part's surface
moves with the number; and face accounting, which holds every point of the
built surface to the spec's and the spec's to it, then holds the number as
closely as it holds the faces. Where a little more or less makes the same part,
or one that differs by less than its tolerances, nothing about the part is left
to hold but its faces.

Left unchecked still: what changes only what the oracle bounds by a zone, and
what has no number of its own (two items concentric whose centres can't both be
fitted). Twenty-two rows of V2-gaps.md are one now.

## 8. A rounding along a curve, measured (30 December 2026)

Where a boss stands on a rod's side, or a hole's mouth is in one, the edge is no
circle, and the oracle bounds what a rounding leaves there by a zone round it.
Nothing measured the rounding's size in that zone: a fillet of 2 mm for 1.5
passed, the radius named as unchecked.

The edge is where two surfaces the spec gives exactly cross, and each says how
far any point is from it. So at a place on the edge the ball that rounds it is
found by Newton's method, its middle its radius from both, and with it how far
from the edge, towards that middle, the rounding's surface is; a bevel's is
between the two places its size from the edge along each face
(`forge_checks.crossing`). At up to 48 places along the edge the built part is
asked where on that line its surface is met (the check `rounding`,
`kinds.rounding.Sections`), and the place farthest from the spec's size is the
measurement. A place counts only where the ball rests on both faces as the part
made before has them, away from the item's own corners, and where no later item
or other zone has a say.

On the fuzz's drafts OpenCascade's fillets and bevels there come within two per
cent of the ball's, mostly to the last digits asked. Not round the item's own
corners: a pocket in a ball, its corners rounded less than its rim is, had its
rim rounded 6 mm at its walls and as if 5.2 at its corners, OpenCascade's section
being a disc square to the edge where the ball's is square to its own middle's
way (6). A corner of the item's own, sharp or rounded less than a third as far
as the rounding reaches, is left to the zone still; made exactly, as section 6's
roundings are, it is 4b.3's (roundings on curved faces made exactly).

A rounding that ends right where its face does (a rod's end bevelled as wide as
the ring a pocket in it leaves) was taken for one that may run off it, and only
bounded. It is made exactly now: the face is asked for a millionth of the way
short of where the rounding meets it (`rounds._faced`).

Tests: `tests/test_v2_checks_by_shape.py`.
