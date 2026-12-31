# Forge V2, stage 4b.0d1: the judge on a compiled core

Status (30 December 2026): **step 1 built** (today's judge's hot paths ported
to Rust, the same numbers), begun early, inside 4b.0c, because the broad
fuzz that closes 4b.0c waits on the judge's own arithmetic and on little
else. Step 2 is begun (4), and step 5: where what leans meets its face (6), and
what no surface measures (7, 8), and where two faces cross (11). Step 3, the speed gate, is met on the build
machine (9). Step 6 is built: the reader (10) and the continuity check (14).
Item 7's count of through-holes is built ahead of d2 (15), and step 5's edges of the
spec's own shape are found (16). Step 4 is not begun. Companion to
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
| The Euler number of the spec's shape, which says its through-holes (15) | `euler.euler` |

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

## 9. The speed gate (step 3, 30 December 2026)

ADR-0027 asks a median of 6 s and a 99th percentile of 60 s a part, through
build, judge, grade and mutant. On the build machine, one
of the exit's parts after another, the median of the first 24 was 10.6 seconds
when this began, and is under 6; of a hundred (seeds 100 to 199), every tenth
with the second kernel and its files, the median is 7.4 on a slow day, and one
or two take more than a minute, the slowest (three threads, 176 seconds before)
under two.

Little of what was left was arithmetic: most was work done again, or not needed.

- **The generator** tries one item more many times over, and a mutant changes
  one; each part was made from nothing. It goes on now from the part another
  plan made, as far as the two are the same (`generator._build`), and an exit
  takes one mutant without making the other forty (`one_mutant`): 60 parts
  drawn in 7 seconds of a processor where 29 went.
- **The judge's placement** the same (`place.place`): a choice is told by
  placing the spec again with one item changed, some fifty times a part. What is
  a pure question of the same outline, or the same line of letters, is asked
  once.
- **Sealed voids** are shown not to be there without a grid (V2-stage2.md, 5.6:
  `oracle._all_open`), on lines the library asks whether they are all in air
  (`solids.rs`, `fsol_air`). It was half the time a judge took to be made; and
  one part in three went uncounted, a grid fine enough being too large.
- **A rounding's edges** are asked about together, not each on its own
  (`rounds._pieces`).
- **The grade** looks round a point of the built part only where it would fail,
  and the generator's shape made exactly, which is asked only its volume, has
  its threads left uncut: the ring each leaves unsaid bounds it as closely.
- **A mutant** is asked the volume and the fresh probes first, which need no
  surface covered: they turn back 24 in 25.
- **The second kernel** (V1's, kept as it is) waited on its solids' signed
  distances, on every corner of some ten grids a part. The library says the
  same formulas a point at a time (`fields.rs`, `forge_occ.fields`), and leaves
  out what is too far from a point to matter: the same report, a part's 97
  seconds now 15. Where a zone it doesn't hold is on the part, its topology
  isn't worked out only to be left out.
- **A STEP file** is judged as Forge's own reader reads it (10), its B-splines
  summed by the library (`splines.rs`); a face's kind is told without its area
  and its box.
- **A thread's profile** is fitted only on the points that can be the farthest
  from it.
- **A face's outline** is followed finer only where it is too far from its
  curve (11), in arrays; a part's loosest edge is asked of OpenCascade once.
- **A thread's groove** is swept as one solid, a face of it a turn or less, and
  cut whole (`forge_occ.ops.threads`); in pieces, each piece's end against the
  next's was most of the work. An M3 thread of 42 turns: 11 seconds, now 2. So
  `forge build` makes a threaded part that much sooner too. Where the whole one
  doesn't hold, the pieces are tried as before.

Every answer is as it was, held on generated parts to the old code's: the same
parts and mutants, the same shapes and checks, the same grades. What differs is
which mutant a seed takes, and the voids counted that weren't.

## 10. Forge's own STEP reader (step 6, 30 December 2026)

OpenCascade wrote every STEP file, and OpenCascade read it back to be judged:
what its writer and its reader both had wrong showed nowhere. The file is now
read by Forge's own code, in the trust core (`forge_checks`: no OpenCascade,
nothing but NumPy and the library), and judged as that reads it.

**What reads it.**

- `part21.py`: the text (ISO 10303-21): each instance, its types and values;
  anything not of the format refused.
- `stepgeom.py`: the curves (lines, circles, ellipses, hyperbolas, parabolas,
  B-splines, rational too) and surfaces (planes, cylinders, cones, balls,
  tori, B-splines, a curve carried along a line or turned about one), each at
  many parameters with its derivatives, and each point's foot on it. The foot
  is found taking the surface flat at each step; of a point farther off than
  the surface bends, by Newton's method, no step farther off than the last.
- `stepfile.py`: the solids: shells, faces, loops, edges, corners. An edge's
  curve is the one in space, which every program reads. Units other than
  millimetres and radians, a solid of no part, an entity Forge's files don't
  have: refused, each by its instance's number.
- `stepview.py`: the view the judge asks. A face is the part of its surface in
  its loops, told on a flat chart of the surface where they close. It answers
  points all over the surface and their normals, whether points are near it,
  how far, on which side, how large the part is, and what it holds (the
  divergence theorem, along the loops alone).

**What the reader refuses**, before the judge asks anything: a shell some edge
of which isn't used twice, once each way; a corner the faces round don't make
one ring round; an edge farther from a face it bounds than the file says edges
may be; a face whose loops run round it the wrong way.

**What the judge asks of it** (the capability table's `step-text`): face
accounting both ways, the volume, the fresh probes, and every check that asks
no line cast through the part. Whether the surface meets itself it isn't asked:
where every place of the faces is on the spec's surface, facing its way, every
place of the spec's is on them, and the volume is the spec's, no room is left
for it. Every hundredth seed of an exit run has its file judged as OpenCascade
reads it, too.

**OpenCascade's reading** is still held to the part (`check_step`: sound, the
same solids, the same size and kinds of face), for it is what a program built
on OpenCascade makes of the file; and its edges are held to lie on the surface
Forge's reader has. A file that writes what Forge's reader has no form for (no
part made so far) is judged as OpenCascade reads it, and the record says so
(`read_by`).

**What it found in Forge's own files:**

- A rounding whose tube is wider than the ring it goes round is written as a
  curve turned about an axis, fitted to its circle within 5.5e-7 of its radius:
  the file said its edges were nearer to it than they are (5.8e-7 mm off,
  1.5e-7 said). It says so now (`export._fitted`).
- Where two loops of one face touch at a corner (a boss's rim touching its
  face's edge), OpenCascade's writer gives each loop a corner of its own, at
  the same place, and leaves the loops of the faces beside it going from one to
  the other: not a loop, as the standard has it, though every program tried
  joins them. Forge's reader takes two corners at the very same place for one
  where a loop goes from the one to the other. What to write instead is
  4b.8's, with other programs' files (V2-gaps.md).

**What it had wrong itself,** as exit pairs and the fuzz showed:

- A letter's straight stroke is, in its font, a curve whose last two poles are
  one: it stands still at its end, where no step of Newton's method leads
  anywhere, and the way it goes, and so its face's normal, is nought. A foot is
  looked for from a little way along it, and the way taken as there
  (`Curve.walked`; generated part 4090: 0.007 mm off, the file refused).
- A chord strays on a ring's chart as the chart is wide, not as a cylinder is:
  twice as far at a rounding's narrow edge (a fuzz's dome, its foot rounded).
- A curve that closes on itself has two parameters where it does: an edge that
  is the last 0.004 mm of a rounded rim was looked for from the other
  (a fuzz's shelled block, 200061: the file refused).

**How it is held** (tests/test_v2_checks_step.py, test_v2_cli_steps.py): each
curve and surface at parameters and back; parts of every kind of face beside
OpenCascade's own view of them, their sides, distances, sizes, points, moved
too; a file altered in each way that matters refused or held. Of 170 generated parts every
file is read and passed.

## 11. Where two faces cross, followed by Forge (of step 5, 30 December 2026)

OpenCascade follows where two faces of a boolean cross and fits a curve to it,
and one on each face. Where the edge turns sharply or the two cross at a
grazing angle, the fit is off: a rod through another 7 degrees aslant, 0.0001
to 0.0004 mm; a hole whose wall passes a pointed cone's tip by 0.01 mm, 0.0003
to 0.09 mm. The solid is right, held too loosely to be taken (0.0001 mm), and
the item was UNABLE, or made a third or fourth way.

**Followed again** (`forge_occ.refit`). Such an edge is walked from corner to
corner on both faces' own surfaces: each place by Newton's method, exact to
the last digits, and the way the edge goes there square to both normals;
between places a cubic by its two ends and ways, and on each face another
through the same places, as far along. A step is halved until the three are
within 0.00000003 mm of each other wherever asked. A corner is where three of
its faces meet, or where a closely held edge comes through another face. The
surfaces and what is joined to what stay as they are: done on a copy first,
and kept only where the part is then valid, held to 0.0001 mm and of the same
size. Where two faces only touch (a rounding's edge), nothing is made. A
quarter of a second, and only for a part that would be refused: of 300 cuts
drawn to all but touch (rods, balls, a hole's wall by a cone's tip), 20 more are
made, and every one of rods and balls.

**What such a part then showed:**

- The mesh of a cone's face crossed itself round the tip, however fine. A face
  OpenCascade's mesh crosses on is cut by Forge (`forge_occ.ears`), by the same
  edges, and so, last, is one whose mesh stays too far from it. And a round of
  splitting may leave the worst triangle worse, the next ones better: three are
  given (`export._PATIENCE`).
- A face's outline was followed by as many pieces everywhere, and one band
  round all of them left unsure: 2 radians wide where the edge goes half way
  round the cone within 0.002 mm. Each piece has its own now, and only those
  too far from the curve are cut finer (`uvclass._follow`).
- The second kernel's comparison measured 60,000 points one by one by
  OpenCascade where its mesh of the part crossed itself: its mesh is made as a
  file's is (129 seconds, now 20).

Left: a wall less than about 0.01 mm from a pointed cone's tip may still be
UNABLE, OpenCascade's boolean itself refusing it or the judge holding what it
made (V2-gaps.md).

Tests: `tests/test_v2_occ_refit.py`.

## 12. What lies inside a leaning body (30 December 2026)

What is on a face that lies inside another body is asked about, and a joint
under one (V2-stage4b-0c.md 3.5, revision 28, step 4's fiftieth part): but the
solver didn't know what is inside a leaning block or post, nor, but for a rod's
and a ball's, in the wall of a hollowed round body, and read a turned hollow
box's hollow as it stands unturned. It knows each now (`placement._inside_body`):
a point is turned back to where it is with the body upright and unturned, and
held to its cross-section, its far end and its hollow there, a cone's and a
dome's too. Held to the judge's own shapes on 100,000 points of a hundred such
bodies, all as the judge has them (`tests/test_v2_spec_insidelean.py`). Of 500
generated parts and 1,800 fuzzed ones, 500 of them with something leaning, two
are asked what they weren't: whether a leaning post, or block, made after a
pocket right through what it stands on, is to close it where it comes out.

## 13. A cone that comes to a point, hollowed (30 December 2026)

A party hat was UNABLE: its hollow comes to a point inside it, and "face
accounting can't yet tell either side of" that point. It could, for a point on
the outside: no tangent plane settles a cone's tip, so within a millionth of a
millimetre of one the rest of the part leaves bare the surface is taken to be
there (V2-stage4.md, 13.4). A hollow's cone is a solid taken away, held turned
inside out (`shapes.Complement`), which didn't pass on where its tips are. It
does now, and the rest was each program's few lines (shell.md): the hollow ends
where its radius does, `thickness` times the side's slant over the base's
radius below the tip; only its -end opens; it has no floor.

**OpenCascade misread where a sealed one's hollow lies.** It asks that of one
corner of it, and of the point of a cone's hollow, on the axis of the cone round
it, says it is outside. So its check called the part read back from its file
invalid, and its reader turned the part inside out. Forge asks every corner
(`forge_occ.voids`), and writes each shell of a hollow part with a face that
has a rim first, which is the corner its reader then asks of.

The generator draws them (one part in 250 of its corpus: `shell_opening`), its
truth its own, their mutants turned back.

Tests: `tests/test_v2_hollow_point.py`.

## 14. How the faces meet along the edges (step 6, 30 December 2026)

Face accounting holds every place of a face to within a millionth of a
millimetre or so of the spec's surface. It says little of how the face is turned
there. A 2 mm rounding whose middle is half a millionth of a millimetre too near
its corner doesn't touch the two faces beside it but crosses them, at 0.04
degrees; one fitted along a curve, held to 0.00005 mm, might at 0.4. The first
no one would see. The second shows as a line in a reflection.

So the STEP file, as Forge's reader has it, is asked at up to 65 places along
every edge which way each of its two faces looks out there, at what angle they
meet, inside or outside a corner, and how each curves going across the edge
(`view.Joins`, the capability table's `joins`: it alone is asked). The judge
(`continuity.judge_joins`) holds three things:

1. **Each face is turned as the spec's**: as a surface of the spec's that passes
   within 0.0001 mm of the place is, within 0.01 degrees.
2. **No fold**: two faces that meet at an angle (more than 0.02 degrees), on two
   surfaces of the spec's that touch by there, one running on into the other,
   are a fault. How far away they would touch, and how near each other they are
   where they do, is worked out from how they turn going across the edge. Two
   that cross at a slight angle do so as asked: a cone a degree off a rod's
   side; and a letter's outline turns corners of a fiftieth of a degree, one
   solid's own.
3. **A rounding along a curved edge** (8), whose surface the spec only bounds,
   meets the two faces it rounds smoothly.

Where the spec leaves the shape open otherwise (a rounding's zone at a corner, a
thread's flanks, a cone's point) nothing is said, and how many places those are
goes in the record.

ADR-0025 asked that the tolerance be measured first. Of 800 drawn and
generated parts, wherever the spec's shape is known no face was turned more than
0.0024 degrees from it (a bevel fitted along a leaning boss's joint), and no
smooth joint met at more than 0.007 (a rounding wider than the ring it goes
round, its circle a B-spline). 0.01 degrees, the ADR's guess, stands.

Every edge's class goes in the record: outside corners, inside ones, smooth
(**G1**), and smooth in how they curve too (**G2**: within one part in a
hundred, no less than a radius of 10 m). No item asks for G2 yet. What does
(4b.5's surfaces, 4b.12) asks it of the same places.

It costs a quarter of a second of a part.

Tests: `tests/test_v2_checks_continuity.py`: the corners and bends of plain
solids; a block whose rounded edges' middles are 0.0000005 mm out, which every
other detector passes; a rounding along a curve turned a little; and parts of
letters, threads and slight tapers, which pass.

## 15. The through-holes, counted from the spec's own shape (item 7, 30 December 2026)

ADR-0035 asks that the oracle count a part's through-holes from its own shape,
certified; until now it listed them as not cross-checked. The count is built here,
ahead of d2, because it needs only what d1 has: the oracle's exact solids.
(`forge_checks/euler.py`; `oracle._euler`.)

**What is counted** is the shape's Euler number: its pieces and sealed hollows less
its through-holes. It adds up. The part's box is cut into open cells, their faces,
edges and corners, and the number is the sum of each one's share. A cell wholly in
the material, or in the air, has a share that is known. So has one the part's
surface passes through **one way**: where every place of the surface in it faces
some one direction, however little, lines along that direction pass out of the
material once or not at all, and the share is only what the faces the cell is left
by hold, cells of a dimension less, told the same way. Any other cell is cut in
two. The sum is whole numbers; nothing is measured, and no place is tried.

**Which way the surface faces in a cell** is known for all of it. Each of the
oracle's solids is a few sides (a plane, a round or slanting side, a ball, a ring, an
ellipse's, a letter's outline), and how far a side's normal turns over a cell is
bounded. Which of the sides are the part's surface in the cell is worked out from
all the ways of being in and out of them:

- two solids' sides on one surface are one side (a boss's foot and the face it
  stands on), and one the part doesn't depend on there isn't its surface;
- of the ways of being in and out, some there is no place of: three planes through
  a line make six corners, not eight; a rod standing with its side on a face's edge
  is all on one side of it; two sides that run beside one another all over a cell
  (a rounding's chord, inside the ball it is on) are never crossed the wrong way
  about;
- a cell with one corner of the part in it is told by the corner's point.

**Where a rounding is only bounded** (at a corner where several meet), its part's
number is the one it has without the rounding, which is made at the surface and is no
passage. It is the built part's on every generated part and on all but seven of about
1,700 fuzzed ones, such as a post over engraved letters whose rounded edges uncover
more of a groove (draft 689), a thread whose groove breaks into a letter's (300341).
Nor do the bounds say it alone: on draft 280 both have a passage too many, at the
balls round two corners that an edge is just as long as. So the number is sure only
where both bounds have it too and nothing else of the part comes by what is bounded,
no cut and no more than one body (five in six of the generated parts that have
something bounded; those that have nothing, three in four of all, are sure). A built
part with another number than one that isn't sure is not failed; it is said, and
listed as not cross-checked.

**What it says no to.** Two surfaces that touch without crossing (a rod lying on a
face, two blocks sharing an edge) make no part whose holes can be counted. It is said
where they touch, and the count is listed as not cross-checked, as before. ADR-0035's
rule, UNKNOWN and held, comes with d2, which counts each body.

**The judge** holds a built part's through-holes (all its shells', the ways round a
pillar in a sealed hollow too) to the number: `judge_topology`'s "through-holes".
One closed by a kernel, or opened where two features touch, now fails the part
whatever its size: a hole a hundredth of a millimetre across is counted as any other.

**Compiled.** The Python (NumPy) says what is counted and takes 0.8 s a part, 25 s for
the heaviest drawn. `native/forge_numeric_native/src/euler.rs` does the same a cell at
a time in about 0.01 s, 1 s for the heaviest: the same number, of as many cells, on
every shape and draft the two were held to each other on (ADR-0024).

Tests: `tests/test_v2_checks_euler.py`: 27 plain shapes and their numbers, turned any
way too; what touches; the compiled count held to the Python's, on those and on drawn
parts; what each side says of a cell held to places all over it; and drafts whose
bounds differ. `tests/test_v2_checks_oracle.py` holds every reference
part's to its mesh's.

## 16. The edges of the spec's own shape (of step 5, 31 December 2026)

A rule that names edges ("round every outside edge of the top", "bevel the edges round
the bore") will be resolved on something built (item 12, d2), and the judge has to say
for itself which edges the spec's own shape has. Till now each kind of item knew its own
edges and nothing knew the part's. `forge_checks/edges.py` finds them all from the
oracle's exact solids, nothing built: each with the surfaces that meet in it, which way
it turns, its places in order, and the corners it ends at.

**Found by cells**, as the through-holes are counted (15): the part's box is cut until
what meets in each cell is simple. Two surfaces square enough to each other for how much
they turn in a cell cross in it in one curve at most; whether they do, and where, is
found by Newton's method, and that they don't is told by how far each is from the cell's
middle. Any other of the part's surfaces there goes along the same curve (a rounding, its
wall, and the bound between them) or meets none of them; or several meet in one point, a
corner. So no edge is missed, however short.

**Then followed**, from every corner along each curve that leaves it, and round those
that close, a step at a time, no step turning by more than 0.06 radians, each place on
both surfaces to a billionth of a millimetre. Round a place of each the part is asked
which of the ways out are material, and that says what it is: no edge (a surface goes on
where another only passes), an **outside** edge, an **inside** one, or a **smooth** one,
its two faces having one normal there to 0.01 degrees. Item 9's classes: convex, concave
and tangent.

Where surfaces touch without crossing, the corners are found by how the one's distance
changes along the other: two rods of one size crossing (their two ellipses cross where
the rods touch); a leaning hole whose end's rim touches the face it comes out of. A
letter's outline turns corners of its own, each an edge down the letter's wall.

**Held to the built parts.** Of the generated parts with nothing bounded, every one
told so far has outside and inside edges as long in all as its STEP file's, to a part in
ten thousand (300 to 1,400 mm of edge a part, 6 to 180 edges). Two surfaces that share an
edge and no more (two blocks corner to corner) are said to.

It takes some seconds a part in Python. Nothing asks for it yet; item 12 does (d2), and
then it is compiled as the count is.

Tests: `tests/test_v2_checks_edges.py`: plain shapes and how many edges each has, which
way each turns and how long they are; an angle of a degree; two equal rods; letters; and
five generated parts held to their STEP files.
