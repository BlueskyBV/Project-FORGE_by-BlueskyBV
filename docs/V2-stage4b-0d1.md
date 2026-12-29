# Forge V2, stage 4b.0d1: the judge on a compiled core

Status (28 December 2026): **step 1 built** (today's judge's hot paths ported
to Rust, the same numbers), begun early, inside 4b.0c, because the broad
fuzz that closes 4b.0c waits on the judge's own arithmetic and on little
else. Step 2 is begun (4); steps 3 to 6 are not. Companion to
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
