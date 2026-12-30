# Forge V2, stage 4b.0c: geometry, on the same numbers everywhere

Status (18 November 2026): items 0, 14, 1a, 2a and 3a done, and 3b's first
four steps (a standing item round a side at any angle; a hole, a boss or a
post on a ball's or a dome's surface, schema 1.6; on a cone's side; on a
round-ended tab's end); 1b's first and second
moves done (items turned in their face, schema 1.2; holes, bosses and posts
leaning on it, schema 1.3); its third move's first step done (positions
along a face's own axes and a turned item's far face, schema 1.4), its
second (a turned box's sides) and 2c (a turned item's edges, rounded),
neither a schema minor, and its third (a body leans, schema 1.5): its
schema 2.0 made with item 2b (revision 12). Step 5 (revision 13: a turned
box hollowed, round sides on a turned item's faces, a leaning item's edges,
a thread on a leaning rod) done but for what waits for item 2b and 4b.0d1;
3b's last step (a torus) waits for 4b.0d1's certified face-face
intersections; 2b's first step (a cut through everything, or up to a face,
schema 1.7) done, and its second (through the next face, schema 1.8, which
the preview resolves before confirmation: its third step's resolution, for
it), and a leaning item's far face (revision 16); what the exit pairs
found is fixed, and a ball's or a cone's seam is kept clear of what is on
it (revision 16), and a hole goes through the next face on a round side, a
ball or a cone, and a cut on a turned or a leaning item's face (2b's third
step, revision 16), and through everything there too, and a leaning
item's sides, flat and round, take cuts (revision 16), a slot goes round a
side as a keyway and a pocket may be a hexagon or of its own outline
(schema 1.9). 2b's fourth step is minors, with no major (revision 17):
the whole part turned by its first body (schema 1.12) and a body at its
own place among others (crossing bodies, schema 1.13) done, and a hole up
to a face from a curved face, every end from inside a bore, a body's and a
cut's second direction and mid-plane (schemas 1.14 and 1.15) and where an
item starts (schema 1.16, revision 24): 2b's fourth step done.
Companion to [V2-stage4b.md](V2-stage4b.md),
2.1 (4b.0c) and 2.2 items 1 to 3 and 14; the decision is
[ADR-0037](adr/0037-the-same-numbers-on-every-machine.md).

---

## 1. What it does, and in what order

**First, item 0: the same numbers on any machine.** 4b.0b's end proof
found that a part's digests depend on the machine ([V2-stage4b-0b.md](V2-stage4b-0b.md),
6.4). Before anything else in 4b.0c moves, every number Forge computes is
made a function of its inputs alone, and that is proven on Linux, Windows
and macOS, x86 and ARM, with nothing pinned (section 2).

**Then items 1 to 3 and 14:** frames everywhere, depth by geometry,
analytic hosts, and the schema versions they need, each in every
independent program, proven by the same endings on stage 4's seeds,
classes the same or promoted, every change listed, and the corpus migrated
and proven oracle-equal (4b plan, 2.3). Their design follows in sections
3 to 6.

## 2. Item 0: the same numbers on any machine

### 2.1 What differs, measured

`forge-machines.yml` (run 43869616175, 16 November): the fingerprints of
200 seeds (every program's output, digested) on five machines against a
Linux x86-64 runner held to AVX2 and one OpenBLAS kernel:

| Machine | Seeds that differ | Where |
|---|---|---|
| Linux x86-64, nothing pinned | 16 | the judge |
| Linux ARM (Neoverse) | 3 | an impossible part's judge |
| Windows x86-64 (AMD) | 45 | the judge; on 13 the generator drew another part |
| macOS ARM (M-series) | 199 | almost everything |

Each cause was found by switching it alone: OpenBLAS's kernel for the CPU
(`linalg.norm` of a vector is a BLAS dot; `@`, `dot`, `einsum` and
`linalg` add in its order and fuse its multiply-adds); NumPy's SIMD paths
(AVX-512's `arctan2`, `cbrt`, `exp`, `log` and `arccos` round otherwise
than AVX2's); each operating system's C library (`sin`, `atan2`, `pow`);
and fused multiply-adds in compiled C where the compiler makes them
(Clang on macOS, Microsoft's compiler on ARM; GCC on Linux doesn't):
NumPy's `einsum`, `interp` and complex arithmetic, and CPython's own
`math.hypot` and `math.dist`, found when the adopted code still differed on
a Mac and an ARM PC and nowhere else (2.4). NumPy's elementwise arithmetic,
`sqrt` and its sums are the same everywhere, as are CPython's float
arithmetic, `math.sqrt` and `math.fsum`.

### 2.2 The design

`forge_numeric`, an L0 package (ADR-0037): the elementary functions ported
from FreeBSD's msun on Python floats (`scalar`, imported by NumPy-free
packages too) and on arrays (`vector`), bit for bit each other; products,
norms and small linear algebra summed in an order Forge fixes; polynomial
roots, `interp` and normal draws its own way; a compiled twin in Rust
behind a C interface, loaded with `ctypes` from libraries CI builds for
each platform and the project carries, used only when its interface
version, its source's digest and a self-test against the NumPy twin all
agree. Numbers and short vectors take Python-float shortcuts that perform
the same operations in the same order.

The call sites, 1,000 in all: 935 rewritten by the syntax tree
(`math.sin` to `fs.sin`, `np.arctan2` to `fv.arctan2`, `np.linalg.norm`
to `fv.norm`, `a @ b` to `fv.matmul(a, b)`, `x ** 2` to a product), the
rest by hand:

- `einsum`'s contractions as products: rows with rows (`fv.dot`), stacked
  matrix products (`fv.matmul`, with `swapaxes` for the transposed ones),
  and the second-order error bound's four-way contraction as two products
  in the frame;
- `linalg.solve`, `eigh`, `cond`, `det` to `fv.solve`, `eigh`,
  `cond_symmetric`, `det`; the one `svd` (a planar point set's two main
  directions, whose signs don't matter there) to `fv.eigh` of the scatter
  matrix;
- the companion matrices' eigenvalues (a torus's quartic, a straight
  line's nearest point on a parabola's cubic) to `fv.real_roots`, whose
  near-real pairs are double roots as the eigenvalues' were;
- `circle_crossings`' FFT, `np.roots`, `np.angle` and complex exponentials
  to a fixed DFT table, `fv.roots`, `fv.arctan2` and real arithmetic;
- the generator's `np.interp` to `fv.interp` (NumPy's formula, each
  operation rounded: the same bits as NumPy's on Linux x86);
- the second kernel's agreement jitter, `rng.normal`, to `fv.normal`
  (Box and Muller's transform of uniform draws);
- the error bound's `lgamma` to the exact log of `math.comb`;
  `floor(log10(x))` to `fs.decade` (the power of ten as the number is
  written); Cardano's cube roots to `fs.cbrt`.

The rule that keeps it so: `tests/test_v2_architecture.py`,
`EveryNumberIsTheSameOnEveryMachine`, over every V2 package and V2's
modules in V1's packages (ForgeIR v2, the second kernel's agreement and
view, the CLI's build and doctor).

**What stays outside:** OpenCascade (its own C++ and C library; a built
B-rep's last bits may differ between operating systems) and V1's frozen
implicit kernel, `forge_geom`, whose results enter verdicts through
widened intervals. Their outcomes are compared across machines, not their
bits.

### 2.3 The proof

1. **The functions** (`tests/test_v2_numeric.py`): each within two ulps of
   the platform's `math` (one of the truth); the arrays the scalars bit for
   bit, specials included; the shortcuts the long way bit for bit; the
   compiled twin the NumPy twin bit for bit; and golden digests of fixed
   inputs every machine must reproduce. `trust-core.yml` runs it on every
   push on Linux x86 and ARM, Windows and macOS; `native.yml` with each
   platform's library in use.
2. **The machines:** `forge-machines.yml` on 200 seeds, every row
   unpinned: every fingerprint equal to the reference's.
3. **Old code against new:** stage 4's exit harness on its 10,000 counted
   seeds, both on one runner (`forge-runs.yml`, mode `exitpair`): every
   outcome the same, every other difference listed and explained (last
   bits move once: ADR-0037).
4. **The suite** (every test file) and every kept regression; and the cost
   measured (the fingerprint of five seeds, on one machine: 70.0 s before
   the adoption, 80.6 s adopted, 73.6 s with the speed commit, 2.4).
5. **The speed commit, byte-identical:** the fingerprints of the sample
   equal to the adopted code's (`forge-runs.yml`, mode `pair`), and the
   numeric tests on every platform with its new library (`native.yml`).

Before the call sites moved, the generator was compared by value on 60
seeds: the same parts, every float within 2.3e-16 of the old one.

### 2.4 Status

| Step | State |
|---|---|
| forge_numeric, its tests and its compiled twin | done (`acf5a9f`, `aed942e`); golden digests reproduced on all four platforms (trust-core run 43880625574), each platform's library equal to the NumPy twin (native run 43880625544) |
| The call sites and the rule | done (`ae9dfe5`) |
| The suite on it | every file passes but `test_v2_eval_keys` (it needs the corpus, which runners don't have: run 43926576936) |
| The machines | **the same everywhere**: 200 seeds' fingerprints on Linux x86 (pinned and not), Windows x86, macOS ARM, Linux ARM and Windows ARM, 0 differences, nothing pinned (run 43926561703) |
| Old code against new | stage 4's exit harness on all 10,000 counted seeds, the code before against the adopted on one runner (runs 43926589836, 43926602844): **every seed passed on both**; the only differences are last digits of the second kernel's exact B-rep volume (114 values in 57 seeds, at most 6.8e-13 apart relatively) and of the width the agreement widens it by (89 values, 3.5e-11): ADR-0037's one move of last bits, no outcome, count or verdict |
| The speed commit | done (`fc36206`): the fingerprints of 200 sample seeds byte-identical to the adopted code's on one runner (run 43951936987); each platform's library built and tested (native run 43938379282) |

Item 0 is done.

What the machines found on the way (2.1's last cause): with every
elementary function and product replaced, a Mac and an ARM PC still
differed in the judge on 197 of 200 seeds. Replacing CPython's
`math.hypot` and `math.dist` (whose multiply-adds Clang and Microsoft's
ARM compiler fuse) was not enough; `tests/v2_values.py`, which writes
every value the judge makes and walks two machines' files to the first
that differs, found the next: NumPy's `Generator.uniform`, whose
`low + range * u` is fused in C there. Draws now go through `fv.Draws`
(NumPy's PCG64 bits, the arithmetic in ufuncs, unfused), and with it the
judge's values on seeds 0 to 3 are identical on Linux x86, macOS ARM and
Windows ARM (values run 43918882473). `fs.hypot` first computed
`sqrt(x*x + y*y)` scaled, which moved two tests' 4.0 to
3.9999999999999996; it is now CPython's own algorithm (the coordinates
scaled by a power of two, the squares summed exactly in two parts, the
root corrected once) with Dekker's exact products for its fused ones:
the same bits as CPython's on Linux on 760,000 inputs, in all three twins.

The cost, and the speed commit: the adopted code took 80.6 s for five
seeds' fingerprints against 70.0 s before (+15%), mostly the hypot: the
Python one on numbers, and the compiled one on arrays at 15 ns an element
where NumPy's took 11. The speed commit hands numbers of two and three
coordinates to the compiled twin (opened without NumPy, so the scalar side
stays free of it), reads the array hypot's common case from its bits in
two branch-free passes, four lanes at once where the processor has AVX2
(2.7 ns an element), hands arrays over by the buffer protocol, and
compiles every 2-D matrix product with a short contracted axis: 73.6 s
(+5%), the rest the per-call cost of small Python wrappers, which
4b.0d1's compiled core removes.

## 3. Items 1 to 3 and 14: how they are made, in what order

Status: design, revision 2, 16 November 2026 (revision 1 the same day;
3.3 says what reading the solver changed). Item 14 is built (3.2, on
`spec/versions`: 130 held drafts read and judged the same before and
after, only the guide and the schema changed); the rest is built in 3.1's
order.

### 3.1 The principle: refactor first, then the new ability

Each item changes what every independent program computes (the solver's
placement, the judge's placement and oracle, the check compiler, the
planner and compiler, the generator, the second kernel's capability
table), each its own way, as R2 requires. Each is made in **two moves**:

- **(a) the substrate.** The program's representation becomes the
  general one (a frame of vectors, a host protocol, an end condition),
  carrying exactly today's cases. Proven as 4b.0b was, every seed's
  fingerprint (everything a verdict consumes) byte-identical on the sample
  under two hash seeds, the regressions, the suite, where the
  representation keeps today's arithmetic (3a, 2a); for frames (1a), whose
  oriented boxes compute a centre otherwise than an axis-aligned box's,
  every value within a few ulps of the old (3.3). No semantics move, so a
  fault is a refactoring fault, found at once.
- **(b) the new ability, old against new.** The general cases are let in:
  rotated items, tilted and curved hosts, end conditions. Proven by stage
  4's exit harness on its 10,000 seeds, old code against new on one runner
  (`exitpair`): the same endings, classes the same or promoted, every
  change listed; the corpus specs migrated (item 14) and proven
  oracle-equal; and the new cases each with tests, mutants and near-misses
  in every program, the generator drawing them.

The order: **14 first** (every later change to the spec is a migration),
then **1a, 3a, 2a** (the three substrates, one at a time, each proven
byte-identical before the next), then **1b, 3b, 2b** (each ability proven
before the next starts). 2b last because it retires the solver's
"material under a face" algebra, the largest change of meaning.

### 3.2 Item 14: schema versions and migrations (ADR-0026)

**Today:** every draft says `"spec_format": 1`, an integer the reader
requires and `to_wire` writes, so it is in every confirmed spec's hash
(`lock.spec_digest`); nothing reads a minor version or migrates.

**Made** (`forge_spec/versions.py`, `forge_spec/migrations/`,
`tests/v2_migrations.py`):

- `schema_version` ("major.minor") replaces `spec_format` in what Forge
  writes (`to_wire`, the guide's schema, example and instructions, the
  generator's and the tests' drafts). A draft that says `"spec_format": 1`
  is version 1.0, read and migrated; one that says neither, both, a
  malformed version or one newer than this Forge reads is refused, at the
  field at fault.
- **A spec is read in the current version**, whatever version its draft
  was written in: `PartSpec` carries no version, so every program sees one
  schema.
- **A confirmed spec stays confirmed.** The version lives with the lock:
  `ConfirmedSpec.version` is the version it was confirmed in, and its hash
  is of the spec written in that version's form (`to_wire(spec, version)`,
  each version's form kept, as its migrations are). `unlock` checks a
  lock's hash in the form it was confirmed in, then reads it as this
  version reads it; a lock is never re-hashed silently. A migrated spec
  whose shown content differs is confirmed again (ADR-0026's
  re-confirmation rule: the first major step's to make).
- `forge_spec/migrations/`: one module per major step, each a pure
  function from a draft's JSON at one major version to the next, kept
  forever, registered in order (`STEPS`); `versions.migrate(raw) -> (raw,
  the version it was written in, the steps made)`. A minor version only
  adds optional fields and needs none.
- The proof of a migration, `tests/v2_migrations.py` (and
  `forge-runs.yml`'s mode `migrations`): every draft Forge holds (the
  suite's drafts, `v2_suite_specs`; the kept regressions' parts; and each
  counted seed's part, mutant and impossible part) is collected **as
  stored** on the code before the step, then read and judged on both
  sides (the code after migrates it as it reads it), and the records held
  against each other: the report plain and strict (spec, solved layout,
  problems, accounting) and the judge (placement, oracle, check suite and
  its lists), to the last bit where the step is a substrate (a) and with
  each changed digest listed where it is an ability (b).
- The hash: the confirmed spec's hash covers its version (item 27's other
  inputs land with their items).
- Item 14's own step makes the version 1.1: `schema_version` in place of
  `spec_format`, nothing else (a minor step, so 1.0 drafts read as they
  are). The first major migration, 1.x to 2.0, is items 1b's and 2b's:
  positions keyed by face axes and depth as an end condition (3.3, 3.5).

### 3.3 Item 1: frames everywhere

**Today:** every program reasons in the part's axes. A face is named by a
signed axis (`+z`) and carries its two axes by name (`("x", "y")`, the
table in `frame.md`); an item rises along its face's normal; a copy is a
box (`lo`, `hi`). Axis names appear 114 times in the solver's placement
and views, 124 in the generator and its truth, 44 in the judge's
placement and compiler, 13 in the planner. Only the oracle's solids carry
vector frames (`forge_checks.shapes.Frame`), and ForgeIR v2 places by
rigid motions.

**1a, the substrate:** each program's face and copy carry a `Frame`
(origin, and unit vectors `u`, `v`, `n`: `n` the outward normal, `u` and
`v` the face's first and second axes as `frame.md`'s table gives them, so
`u × v` is `n` on three faces and `-n` on the others, kept so: positions
keep their signs), and each copy its own frame (its item's axes in the
world). The axis-name tables become one
function per program that makes the frame for a named face of an aligned
item. An aligned frame is applied by choosing a component and its sign,
never by a product with 0 or 1 (a product would turn 0.0 into -0.0, which
a digest sees), so the bits can't move and byte identity proves the
refactor; a general rotation is applied only to a frame that isn't
aligned. Each program keeps its own `Frame` (R2: the solver's in
`forge_spec`, the judge's in `forge_checks`, the generator's in
`forge_eval`), each built from the definitions, not from another's.

**Decided in revision 2 (found reading the solver):** the solver's bodies
are axis-aligned boxes (`Instance.lo`, `hi`) and their faces are made from
them (`_box_faces(lo, hi)`: a face's centre is `(lo + hi) / 2`, its half
sizes `(hi - lo) / 2`); the generator's and the judge's placement are the
same. A frame-and-extents body (an oriented box) computes those numbers
otherwise (`centre ± half · n`), so a byte-identical 1a would keep the
boxes' arithmetic behind the frame only to drop it in 1b. Instead, 1a
moves each program to frames and oriented boxes at once, **one program at
a time** (the solver; the judge's placement, oracle and check compiler;
the generator and its truth; the planner and the second kernel's view),
and proves each by **every value of stage 4's parts within a few ulps of
the old** (`tests/v2_values.py`, on the sample, aligned parts only: a
refactoring fault moves a value by far more than an ulp) and the same
fingerprints in every section that holds no computed length. The ability
(1b) is switched on only when every program has it.

**Revised in revision 3 (building the solver's):** a box is kept **in its
own frame**: a copy's frame (its item's axes in the part) and its box's
corners in that frame's coordinates. An aligned copy's frame is the part's
own, so its corners are today's numbers, and the faces made from them
are; only a turned copy's (1b) map through its frame. So 1a moves no bit
after all, and each program's step is proven as 3a and 2a are: the
fingerprints byte-identical. In each program, every place a face's
two coordinates become the part's three, or a direction is read off a
face, goes through the face's `Frame` (origin, `u`, `v`, `n`), applied by
choosing coordinates where it is aligned; the faces' frames are computed
from what they hold, so no record gains a field until 1b.

| Program | 1a | Proof |
|---|---|---|
| The solver (`forge_spec.frames`; its faces, round sides, positions, pockets' floors, letters) | done | the fingerprints of 40 sample seeds byte-identical |
| The judge's placement, oracle and check compiler (`forge_checks.place.FaceFrame`; its faces and round sides, positions, cuts and pockets' floors, the way round a side, the layouts' comparison; the compiler's and the oracle's face directions) | done | the fingerprints of 40 sample seeds byte-identical |
| The generator and its truth (`forge_eval.generator._FaceFrame`; its faces' and round sides' points and plane coordinates, axes, letters' reading direction, extrusions' ends and walls' pressed feet) | done | the fingerprints of 40 sample seeds byte-identical |
| The planner and the second kernel's view | nothing to move (below) | |

The planner and the second kernel need no step of their own: their
geometry is ForgeIR's, each primitive's box in its own frame with its faces
named by role (`x_max`), placed by a rigid motion (ForgeIR v2), so an
aligned copy's motion is a translation and its roles the part's directions.
What the planner reads off a copy's box (an edge's run, a box flattened to
its face, a hollow's walls) it reads in the copy's frame from 1b, when a
copy can turn; the second kernel reads roles in each primitive's own
frame already.

**1b, in three moves (revision 4, 17 November 2026),** each switched on
in every program at once and proven by the exit pair on all 10,000 seeds
(the same endings; the generator's new draws a fraction, so today's
distribution stays the bulk), with tests, mutants and near-misses of its
own:

1. **A turn about the face's normal** (`place.turn`, an angle from the
   face's first axis, optional: schema 1.2, a minor step). What stands on
   or is cut into a flat face may be turned in its plane: a slot, a
   pocket, a rib, a tab, a block or a post, a line of letters. Its
   footprint is its outline turned (the solver's fits, overlaps and edge
   distances on the turned outline; a position measured to its edge, to
   the turned outline's extent); the judge's placement and oracle build it
   in the copy's turned frame, the compiler aims its probes along it; the
   planner writes the copy's placement as a rigid motion (ForgeIR v2); the
   generator draws a turn for some items and its truth builds them turned.
   A turn of a round footprint (a hole, a boss) is refused as meaningless,
   and a pattern's copies turn with the pattern.
2. **A tilted direction** (`direction`: the default `normal`, a tilt from
   it towards one of the face's axes, an item's axis): a hole or a post
   at an angle to its face. Its mouth is the section of its shape by the
   face (an ellipse for a round hole), which fits and overlaps use; the
   material under it is measured along the direction (schema 1.3).
3. **Oriented bodies and item-local faces** (`orientation`), and positions
   keyed by face axes (`place.u`, `place.v`): the major step, 1.x to 2.0,
   its migration proven by `tests/v2_migrations.py`.

**1b's first move, as built (revision 5, 17 November 2026).** `place.turn`
(schema 1.2) turns a slot, a rectangular pocket, a rib, a tab, a block, a
post or a line of letters in its flat face's plane, from the face's first
axis towards its second, about its point; a round footprint (a hole, a
boss, a round pocket), a round side and `concentric` refuse it as a fault
(place.md, "Turned in the face"). In each program:

- **The solver** fits, holds apart and measures the material under each
  copy on its turned outline (letters on their ink's box turned with them),
  measures a position `to` `edge` to the turned outline's extent, and asks
  where what stands on the far face meets a turned cut's mouth, or where
  something stands wholly over one, on the exact turned outlines; a turned
  item's own faces are closed ("a later move"), and a rounding of its edges
  or a shell of it is UNABLE.
- **The judge's placement and oracle** build each copy in its turned axes
  (`Copy.turn`); **the check compiler** measures a turned box's sizes
  between its turned sides, a turned cut's floor and a round-ended tab's
  end along them, and holds a turned copy's position and its turn (a leaf,
  `place.turn`) by face accounting: its faces are where the oracle builds
  them, or it fails (the two placements agreeing besides). What turns, and
  how far round, is each kind's own to say in each program's registry
  (`turnable`), as 4b.0b's ratchet holds every kind's choice.
- **The planner** writes a turned prism or cut as its turned outline, a
  `profile_outline` of straight sides and true arcs on the face's plane,
  pushed out or in (the same numbers as the solver's outline); letters as
  their `text` step with `up` and `right` turned; a round-ended tab (its
  stadium lies in a plane square to the face) by ForgeIR v2's rigid motion,
  a `transform` of its unturned stadium, kept within its turned foot's box
  made after the motion. Every box it proves things by is the box round the
  turned outline, which holds for any proof made with it.
- **The generator** turns one in five of the items that can be, each from a
  stream of its own (a seed that turns nothing draws what it drew before;
  where a turned item doesn't fit, the item as drawn is tried); its truth
  is built in the turned axes; its fits use the box round the turned
  outline; its mutants include the turn moved by 5 and 20 degrees. A draft
  says schema 1.2 only when it turns something (`draft_of`), so every other
  spec keeps its digest.
- **The comparison of two drafts** reads a turned outline by the box round
  it, its own longer way (unsigned) and its own sizes: drafts turned alike
  agree, turned otherwise they differ.

Tests: `tests/test_v2_spec_turn.py` (the solver's and the comparison's),
`tests/test_v2_plan_turn.py` (built and judged on every face of a cube and
both ways round; a turn half a degree off, or a copy 0.05 mm off, fails face
accounting; the second kernel agrees, the rigid motion included).

**1b's second move, as built (revision 6, 17 November 2026).** `tilt` and
`tilt_towards` (schema 1.3) lean a hole (plain or counterbored), a boss or a
post (turned too) from square to its flat face, towards one of the face's
axes, `+` or `-` (turned with the item): its direction is the face's normal
turned that far towards that way, and its height or depth is along it
(place.md, "Leaning on the face"). It leans only where the material under its
face is the same everywhere (a block's face, a cylinder's end, a standing
box's side), so what is under it along its direction is known exactly; more
than 75 degrees, a countersink, or any other face is UNABLE for now (the
material along a direction is item 2b). What leans is each kind's own to say,
in each program's registry (`leans`), as what turns is. In each program:

- **The solver** (`forge_spec.lean`) places a leaning copy by its foot, its
  cross-section's section by the face (the polygon of 128 tangents round the
  ellipse, and the four at its extremes, so its box is the ellipse's own);
  holds a blind hole to `D cos + r sin <= T`, takes a hole right through
  `(T + r sin) / cos` along it, asks where what stands reaches back into the
  face further than `T`, shifts a through cut's way out on the far face by
  `T tan` against the lean, gives the copy its `direction`, and closes its
  faces; a rounding of its edges, a shell or a thread of it is UNABLE.
- **The judge's placement and oracle** build its solid run along its
  direction, a prism kept on the face's open side or within its material by
  a half-space (`Copy.lean`); **the check compiler** fits a leaning hole's or
  boss's side where it is all round (from `r tan` past the face to its floor,
  or right through, `r tan` short of the far side), measures a post's sizes
  between its tilted sides, and leaves its height or depth along the lean,
  and the lean, to face accounting (a lean half a degree off fails it).
- **The planner** writes a hole as its cylinder (and its counterbore's) along
  its direction, `intersect`ed with a box from the face's plane through its
  material; a boss as its cylinder and a post as its upright prism turned by
  ForgeIR v2's rigid motion about the line in the face square to its lean,
  each kept on the face's open side by a box.
- **The generator** leans one in five of the holes, bosses and posts that
  can, from a stream of its own, only on faces with the same material under
  all of them (`_Flat.level`); its truth builds a prism kept between two
  planes (`truth.Kept`), meshed by manifold3d's `trim_by_plane` and built
  exactly by OpenCascade's common with a slab; it keeps each leaning item's
  whole shadow on the face (from its foot to its top's cross-section, or its
  floor, or where it comes out) clear of everything, over the face and over
  its far face; its mutants lean 5 and 15 degrees more or less, or the other
  way. A draft says schema 1.3 only when something leans.
- **The views** draw a leaning item as its outline seen along each view (the
  hull of its foot and its far end), a cut's hidden but where its mouth is
  seen, its sizes said along its lean, and through, what can be seen through
  it where its mouth and its way out overlap. **The comparison of two
  drafts** reads a leaning cut's way in, and a boss's or a post's axis, along
  its direction; **the spec grade** counts a leaning hole right through by its
  own line.

Found on the way and fixed: the views measured a turned item's position to
its edge to its unturned outline's, and an extrusion's or a revolution's to
the box round its outline about its point; each is now drawn as the solver
measures it (`check_every_value_shown` on generated parts).

Tests: `tests/test_v2_spec_lean.py` (the solver's, the comparison's and the
spec grade's), `tests/test_v2_plan_lean.py` (built and judged on every face
of a cube, both ways, a hole's side nowhere all round; a lean half a degree
more, or the other way, fails face accounting; the second kernel agrees, the
rigid motion included).

**1b's third move, designed (revision 7, 17 November 2026): in four
steps, each its own schema minor or major and proof.** A turned or leaning
item's faces are closed today, and a body's axes are the part's. Each
step opens a class of faces whose frame isn't the part's, and only the
last changes what a draft means:

1. **Positions along a face's own axes, and a turned item's far face
   (schema 1.4).** `place.u` and `place.v` name a position along the
   face's first and second axes, on any flat face; `x`, `y`, `z` stay its
   aliases on a face whose axes are the part's, and are a fault on one
   whose aren't. The face opposite the one a turned box stands on (a
   block's, a post's, a rib's or a tab's far face) takes things: its
   normal is its host face's, its axes turned in its plane with it
   (`FlatFace.turn`, each program's own). What is placed on it is placed
   in its frame and, as every other program reads it, is an item turned
   by the face's turn and its own on an aligned plane: a round one is the
   same turned; one whose outline isn't round and that doesn't turn (an
   extrusion) is UNABLE there. Its material is the box's height and,
   where its turned outline lies wholly on a host with the same material
   under all of it, the host's; elsewhere it is closed for now.
2. **A turned or leaning item's other faces (schema 1.5):** faces whose
   normal is no frame axis. Every program places, measures depth and
   builds along a face's frame: the solver's and the judge's faces carry a
   `Frame`, the oracle's solids already do, the compiler aims along it,
   the planner places by ForgeIR v2's rigid motions, the generator's truth
   computes in frames.
3. **Oriented bodies (schema 1.6):** `orientation` on a body, the first
   included: a turn about each of its own axes in order. Its faces are its
   own (`+x` is its own +x side), each with its frame, as step 2 places.
4. **Schema 2.0:** a draft writes positions along `u` and `v` only; the
   migration rewrites every `x`, `y`, `z` position to its face's axis,
   proven on every draft Forge holds by `tests/v2_migrations.py`.

**1b's third move, step 1, as built (revision 8, 17 November 2026).**
Schema 1.4. A position and its side, a pattern's values, counts and axis,
an `along`, a `thickness_along` and a lean's way name a flat face's axes by
the face's own names, `u` (its first) and `v` (its second), or, on a face
whose axes are the part's, by the part's (`x`, `y`, `z`): an item names them
one way, the part's are a fault on a turned face, and `u` and `v` are a
fault round a side (place.md, "On a flat face"). A turned block's, post's,
rib's or square-ended tab's far face takes things: its axes turned in its
plane with it, its own height and its host's material under it where its
turned outline lies wholly on a host with the same material under all of
it, closed elsewhere (place.md, "A turned item's far face"). In each
program:

- **The solver** places an item on a face named as the item names its axes
  (`FlatFace.spelled`: `u` and `v`, its frame the same; on a turned face
  always), so what it says and where it says it are the draft's own; and it
  hands every program after it the item **as placed**
  (`placement.as_placed`, `placed_spec`): named by the part's names for the
  face's axes and, on a turned face, turned by the face's turn and its own,
  an item turned on an aligned plane. So the planner, the views, the
  comparison of drafts, and the solver's own exits, edge checks and order,
  read an item on a turned face as move 1's turned item. `FlatFace.turn`
  turns a face's frame (`Frame.turned`); what stands on a turned face
  carries its turn to its far face (a round item's too, its other faces
  closed); a pocket's floor turns with its face, and a turned pocket's
  takes things too, on a face with the same material under all of it; an
  item whose outline neither turns nor is round is UNABLE there.
- **The judge's placement** reads `u` and `v` as the face's axes
  (`in_axes`), turns its own faces (`FlatFace.turn`), gives a copy on a
  turned face its turn as placed (`Copy.turn`, both turns added in
  degrees, so a quarter turn stays exact), and keeps a turned box's far
  face and a turned pocket's floor by the same rule, the same material
  under a face read alike for those and a lean (`same_under`: a standing item's far face
  wholly over a host with the same material under all of it is such a
  face). **The oracle** builds along the copy's turned axes; **the check
  compiler** names each check and each note as the draft names its leaf
  (`place.u`), tells a choice of axis from the others named the same way,
  and leaves where an item on a turned face is to face accounting, as a
  turned item's.
- **The generator** puts an item on a turned box's far face from a stream
  of its own (a hole, a slot, a pocket, a boss, a cylinder, a block, a post
  or a rib, turned or leaning there too now and then), drafted along `u` and
  `v`; and, from another, now and then names an item's face's axes by `u`
  and `v` on any flat face. A seed that does neither is drawn as it was;
  its truth is built in the turned face's frame (`_Flat.turn`). A draft
  says schema 1.4 only when it names `u` or `v`.
- **The guide** says `u` and `v` and the turned far face; **the views** draw
  an item as placed and name each value as the draft does, saying in words
  where an item on a turned face is.

Found on the way and fixed: the judge refused a lean on a standing item's
far face wholly over a host with the same material under all of it (a
boss's on a plate), which the solver gives one (`same_under`).

Tests: `tests/test_v2_spec_faceaxes.py` (read, written and cited; the same
item said either way placed the same on every face; the far face's turn and
material, the part's axes a fault there, turns adding, a round item the same
turned, a face without the same material under all of it closed, an outline
that doesn't turn UNABLE, leaning and in a pattern on it, a turned
pocket's floor; the views),
`tests/test_v2_plan_faceaxes.py` (built and judged: along `u` and `v` on the
plate; on a turned post's or block's far face a hole through or blind, a
slot along its own axis, a round pocket, a boss, a post turned again, a
leaning hole and a row of holes; a hole in a turned pocket's floor; what is there turned half a degree more
fails face accounting; the second kernel agrees).

**1b's third move, step 2, as built (revision 9, 17 November 2026).** No
schema minor: no field is new, and what was UNABLE now builds, named as
schema 1.4 names a turned face (along `u` and `v` only). So 1.5 is step 3's
(oriented bodies), 2.0 stays step 4's, and a leaning item's faces wait for
item 2b (depth by geometry: the material under a leaning item's far face
isn't the same under all of it, and a cut right through it comes out on a
face that isn't square to it). A turned block's or post's sides take things
(place.md, "A turned item's faces"): each named as with the box upright, its
own size across it under it, a cut through it coming out on the side across.
What is on one is placed on it with the box upright, then moved by the box's
own motion, its turn about the line through its point square to its face.
In each program:

- **The solver** keeps a turned box's sides as found upright, with the
  motion that takes them onto the part (`FlatFace.local`, a
  `frames.Rigid`, which composes, inverts and moves points, vectors, frames
  and boxes); an item on one is placed on the upright face
  (`FlatFace.upright`) and moved: each copy keeps the motion
  (`Instance.frame`) and itself upright (`Instance.local`), its own faces
  moved with it (turned again where it is turned there). Its exits are
  checked upright. The face a box is joined by is a fault; a rounding of a
  moved item's edges, what stands round a moved round side, a concentric
  item and hollowing are UNABLE for now.
- **The judge's placement** does the same in its own code (`Motion`,
  `FlatFace.local`, `Copy.frame` and `Copy.local`), and every layout agrees,
  motions included. **The oracle** builds a moved copy upright and moves its
  solids (`forge_checks/moved.py`); **the check compiler** leaves where it
  is to face accounting, as a turned item's.
- **The planner** makes a moved copy's tools upright and moves each by a
  `transform` step (ForgeIR v2's rigid motion, which keeps a tool's face
  names on the moved faces), its boxes and the faces named by the way they
  face moved with it (`forge_plan/moved.py`).
- **The generator** keeps a turned box's sides (`_Flat.oriented`: their
  axes on the part) and puts cuts and standing items on them from the
  stream that puts items on turned faces; of their faces it keeps none.
- **The views** say in words where an item on a turned item's side is.
  **The second kernel's agreement** excuses a moved tool's faces at its
  mouth as it does any tool's, where the last step that has them leaves
  them, once moved.

Found on the way and fixed: a turned box's open faces were also recorded
closed (a turned pocket's floor rule ran on what stands as well).

Tests: `tests/test_v2_spec_faceaxes.py` (a turned box's sides: their frames
and material; placed on upright, then turned, in a row and leaning; the
part's axes a fault there, its joined face none; a boss's far end and a
post's faces on one; a post's sides turned by both turns on a turned post's
far face; the views), `tests/test_v2_plan_faceaxes.py` (built and judged on
a turned post's sides: a hole right through or blind, a slot, a round
pocket, a boss, a post turned there, a leaning hole, a row of holes, a hole
in the side of a post turned on its side; what is there turned half a degree
more fails face accounting; the second kernel agrees and names alike).

**1b's third move, step 2c, as built (revision 10, 17 November 2026): a
turned item's edges.** No schema minor (what was UNABLE now builds). A
rounding or chamfer of a turned item's edge set, or of what is on a turned
item's faces, rounds the edges the set names with the item upright and
unturned, turned with it (edges.md, "A turned item's edges"); a leaning
item's stay a later move. In each program:

- **The solver** no longer refuses them (its edge sets are by face names,
  the same either way).
- **The judge's oracle** finds a copy's edges as it stands upright and
  unturned (`forge_checks.moved.upright`: its turn in its face, then the
  motion of what it is on; `Motion.inverse`), on its solid moved back, then
  moves each chain onto the part (`moved_chain`); a joint's foot the same.
  What it rounds is then found on the part as any rounding's is.
- **The planner** names a turned box's sides by the way each faces turned
  (an extrusion's `side` faces) and keeps, for a turned box and for what is
  built upright on a turned item's face, the box round it upright and the
  motion onto the part (`Chain.motions`); its edge queries are found on that
  box, then moved (`moved_where`), each counted where it is.
- **The generator** rounds a turned item now and then from the stream that
  rounds the rest, its truth in the item's turned frame (`_round_box`,
  `_round_cut`).

Tests: `tests/test_v2_plan_turnedges.py` (built and judged: a turned post's
vertical, top and joint edges, a turned block's top edges bevelled and its
vertical edges a quarter turn round, a turned rib's top edges, a turned
pocket's floor, a turned slot's mouth, a boss's rim and a hole's mouth on a
turned post's side and on its far face, a block turned on its side, a post
turned on its far face; an edge left out fails; the second kernel agrees).

**1b's third move, step 3, revised and built (revision 11, 17 November
2026): a body leans.** Revision 7's oriented bodies were a turn about each
of a body's own axes, the first body's included. The first body's frame is
the part's by definition (frame.md), so turning it changes no part, only
how its faces are named; a body standing on a face that turns about any
axis but the face's normal meets the face at an edge or a corner, unless it
is cut back by the face's plane, as a leaning post is. So what step 3 adds
is the lean (schema 1.5): a block or a cylinder standing on a flat face may
lean as a post or a boss does (`tilt`, `tilt_towards`; place.md, "Leaning
on the face"), its height (a cylinder's length) along its direction, turned
in its face too where `place.turn` turns it. A body's lean in an older
draft is a fault naming 1.5; a hole's, a boss's and a post's stay 1.3's.
As a leaning post's, its faces take nothing, its edges aren't rounded and
it isn't hollowed yet (after item 2b, with a leaning item's faces). In each
program, the lean reused: **the solver** bounds a leaning body by the
field it rises by (`SolveKind.height`); **the judge** leans a block and a
cylinder (`PlaceKind.leans`, `PlaceKind.rise`), the oracle's solids lean
already; **the planner** builds a leaning block as a leaning post and a
leaning cylinder as a leaning boss (`leaning_standing`); **the generator**
leans a block or a cylinder now and then from the leans stream
(`DrawKind.leans_round`, `leans_since`; a draft says 1.5 only when a body
leans); **the views** say a leaning cylinder's length along its lean.

Tests: `tests/test_v2_plan_leanbody.py` (1.5's own, a fault before; placed
as a post leans; built and judged: a block leaning, turned and leaning, on
the plate's side, a cylinder leaning; half a degree more fails; the second
kernel agrees).

**1b's third move, step 4, decided (revision 12, 17 November 2026): schema
2.0 waits for item 2b.** Two majors are planned: step 4's (positions along
`u` and `v` only) and item 2b's (each `depth` written as an end condition).
Each rewrites every draft Forge holds, and a writer of drafts learns each
once; so they are one major, 2.0, made with 2b, its one migration proven by
`tests/v2_migrations.py`. Until then `x`, `y` and `z` stay a face's axes'
other names wherever the face's axes are the part's, as 1.4 reads them (a
brief's "10 mm along X" is said as said), and a face whose axes aren't the
part's (a turned item's) takes `u` and `v` only. So 1b's third move is done
with step 3; 3a's second part is next, then 3b, then 2b with 2.0.

**1b's third move, step 5, planned (revision 13, 17 November 2026): what a
turned or leaning item still lacks.** Each refusal Forge still gives a
turned or leaning item, and where it is lifted:

1. **A turned box hollowed** (a shell of a turned block): its hollow made as
   with it upright, then turned with it; its inside faces turned so. Now.
2. **A round side on a turned item's face** (the side of a boss, a cylinder
   or a tube standing on a turned box's side, or on anything moved there):
   what is placed on it placed as on that side upright, then moved. Now.
3. **A leaning item's edges**: its far end's (a post's or a block's top
   edges, a boss's or a cylinder's rim) found as upright and moved by its
   lean; a leaning box's edges along its lean the same, each running from
   the face's plane, where it meets it. Now. Its joint (where it meets its
   face: a leaning boss's an ellipse whose angle to the face changes all
   round it) with 4b.0d1's certified face-face intersections.
4. **A thread on a leaning rod**: threaded as upright from its far end,
   moved by its lean, kept clear of its foot. Now.
5. **A leaning item's faces** (its far face, a box's sides), **a leaning
   body hollowed**, and **a turned item's far face over a host without the
   same material under all of it**: the material under each isn't the same
   under all of it, so each comes with item 2b, which measures depth on
   the shape itself.

Steps 5.1 to 5.4 come before 3a's second part, each proven as step 2 was
(the judge's layout and oracle, the planner, the generator, the second
kernel, the exit harness old against new).

**Step 5.1, as built (revision 13).** A turned block is hollowed as it
stands upright, then every face of it, its far face and its inside faces
too, turned with it: the solver hollows it on its upright box and moves its
faces; the judge's placement does the same; the oracle hollows its solid
moved back upright (its own earlier roundings' edges and zones moved back
with it) and moves the hollow onto the part; the check compiler measures
each wall on the face as it is on the part; the planner makes the hollow's
tool upright (following the body's roundings) and turns it with a
`transform`. **The generator** hollows a block it has just stood on a face
now and then (`DrawKind.standing_shell`, `hollow_standing`, from a stream
of its own, so a seed that hollows nothing standing is drawn as it was):
upright or turned in its face, sealed or open on its far face, its walls
the material under its faces and its inside faces turned with it; until
then it hollowed only the first body, so a box standing on the part was
never hollowed in a generated part. And it reads where a cut right through
a turned item's far face comes out at its place there, along that face's
own axes (`_on_exit`): it had read it in the turned face's coordinates, so
a hole through a turned tab could come out under a block standing on the
far end (the exit run's seed 1436, the one part the judge could not
conclude on). A leaning body's hollow waits for item 2b. Tests: `tests/test_v2_plan_turnedhollow.py` (its faces turned; built
and judged: open at its top, a thicker floor, its vertical edges rounded
first, a hole through an inside wall, its rim rounded; its hollow turned
half a degree more fails; the second kernel agrees),
`tests/test_v2_eval_truth.py` (each sort drawn now and then, its mesh its
truth) and `tests/test_v2_plan_build_generated.py` (its first part built,
judged and graded).

**Step 5.2, as built (revision 13).** A round side keeps, as a flat face
does, the motion that takes it onto the part (`SideFace.local`, the judge's
`RoundSide.local`), its axis and start as they are with its item upright;
what is placed round it is placed so and moved, as on a turned box's side
(step 2), and every layout agrees, each side's frame on the part included.
A cut round it is carried into the air past its mouth (5.2's own
construction) where that is proven clear where it is moved to
(`tools.carried_ways`: the regions worked out upright, then moved). Tests:
`tests/test_v2_spec_faceaxes.py` (a hole round a boss on a turned post's
side, placed upright, then moved), `tests/test_v2_plan_faceaxes.py` (built
and judged: a blind hole round a boss on its side, a hole through a rod
and through a tube's wall on its sides, a boss round a rod on its side;
the second kernel agrees).

**Step 5.3, as built (revision 13).** A leaning item's far end's edges
and a leaning box's edges along its lean are rounded and chamfered
(edges.md, "A leaning item's edges"): the judge finds them on its solid
moved back upright (`moved.upright` undoes its lean, about the line
through its point in the face square to it, after its turn), then leans
the chains; the planner names a leaning box's far face and sides (its sides
by the way each faces leaning) and a leaning rod's end and side, and keeps
the box round it upright, from where its tool starts behind its point, with
the motion that turns and leans it, so each long edge's query holds all of
the line it lies on out of the face. Its joint waits for 4b.0d1. Tests:
`tests/test_v2_plan_turnedges.py` (a leaning post's top edges, a leaning
turned post's long edges bevelled, a leaning post's long edges then round
its top, a leaning boss's rim, a leaning block's top edges, a leaning
cylinder's rim; an edge left out fails; the second kernel agrees),
`tests/test_v2_spec_lean.py` (its joint still waits).

**Step 5.4, as built (revision 13).** A thread on a leaning boss or
cylinder runs along its lean from its far end (thread.md), in the oracle,
the check compiler and the planner (each takes the copy's lean for its
axis); the solver keeps it clear of the foot, where the rod's side meets
the face's plane up to its radius times the tangent of its lean from its
point: a thread longer than the rest of the rod (all of it, where no length
is given) is a CAN'T that says how long it may be. Tests:
`tests/test_v2_plan_leanbody.py` (a leaning boss and a leaning cylinder
threaded, built and judged; threaded square to the face instead fails),
`tests/test_v2_spec_lean.py` (all along it, a CAN'T; shorter, read).

**Step 5's leaning far face, as built (revision 16, with item 2b).** The far
face of a leaning boss, post, block or cylinder, not turned and not
hollowed, takes a hole, a pocket, a slot or what stands on a face (place.md,
"A leaning item's far face"); no schema change. It is placed on as with the
item upright and then leaned, as a turned item's faces are (1b's third
move, step 2): about the line through the item's point square to its face's
normal and its lean, by its tilt. **The solver** keeps it as the upright
far face with that motion (`_leaning_motion`) and the material under it a
`Slant` (`forge_spec.geometry`): its height on the axis, `tan` less for each
millimetre towards its lean, read by the least and the most under a
footprint (its reach that way: a disc's, a rectangle's, a turned outline's
sides and arcs), so a blind cut too deep on the low side is asked; a cut
right through it, which would come out on the face it leans on, it can't
yet. **The judge** does the same on its own (its `Slant` material, its
`Motion`), opening only the far face of a leaning copy; **the planner**, the
oracle and the check compiler build and measure what is on it as on any
moved face (built upright, then moved). **The generator** registers each
leaning standing copy's far face (`_leaning_far`), oriented as it leans
(each of its axes' part along the lean tipped with it), with its own slant
of material, and draws a blind hole, pocket or slot on one now and then
(`_onto_leaning`, stream "forge-eval leaning faces", 0.6 where a part has
one); a turned item's face stream leaves it alone. Tests:
`tests/test_v2_plan_leanfar.py` (twelve parts placed where every program
puts them, a hole in a pocket's floor there among them; the least material
the way it leans, more against it, and less the pocket's depth under its
floor; what
isn't yet is said; built and judged; leaned half a degree more fails; the
second kernel agrees; the generator's far face and its draws),
`tests/test_v2_spec_lean.py` and `tests/test_v2_plan_leanbody.py` (only the
far face takes anything). The exit harness's per-seed proof on 15 generated
seeds that put a cut on a leaning item's far face: all passed, and every
mutant was caught. Generator digests on seeds 0-149, old against new: only
the 6 that put one there differ, and the impossible parts whose attempts do.

**Step 5's leaning sides, as built (revision 16, with item 2b).** The four
sides of a leaning post or block, not turned and not hollowed, take a cut
square into them, blind or right through (place.md, "A leaning item's
sides"); no schema change. Each is its upright side less the band along
its foot as high as the foot rises on the side it leans towards (its half
size along its lean times its tilt's tan): above that band all of its
cross-section is clear of the face it leans on, so the side there is its
upright one leaned, as the far face is, with the box's own size across
under all of it and a cut through it coming out on the side across.
Positions are that trimmed rectangle's. **The solver** keeps each side so
(`_clear_of_foot`, then `_moved` by the leaning motion), closes one the
band covers, and says it can't put anything standing or leaning there yet;
**the judge** does the same on its own (its `_clear_of_foot`, its
`Motion`); **the planner**, the oracle and the check compiler build and
measure what is on it as on any moved face. **The generator** registers
each leaning box's sides (`_leaning_sides`), oriented as it leans, its
`leans` flag keeping them from the turned faces' stream, and cuts a hole,
a pocket or a slot into one now and then (`_onto_leaning_side`, stream
"forge-eval leaning sides", 0.5 where a part has one; a cut through the
next face there too, now and then). Tests: `tests/test_v2_plan_leanside.py`
(eleven parts placed where every program puts them, one right through the
way it leans among them; what isn't yet is said, by the judge too; built
and judged; leaned half a degree more fails; the second kernel agrees;
the generator's sides and its draws), `tests/test_v2_plan_leanbody.py`
(a leaning block's sides take things, its foot nothing) and
`tests/test_v2_plan_throughnext.py` (a hole across a leaning post through
the next face). The exit harness's per-seed proof on 66, 267, 517, 888,
914, 975, 998, 1062 and 1162 (the nine of the first 1,200 that cut into a
leaning box's side; 517's through the next face): all passed, every mutant
caught (1162's the same shape). Generator digests on seeds
0-149, old against new: only 66 differs, and the impossible parts 7 and 74,
made from generated ones.

**And a leaning boss's or cylinder's round side (revision 16).** Its side,
likewise, is its upright side less the band along its foot as high as its
foot rises on the low side, its radius times its tilt's tan: from there
all of its cross-section is clear of the face it leans on. It takes a hole
along its radius, blind or right through, one or a circle of them, placed
along its axis and at an angle round it as on the upright side so
trimmed, then leaned. **The solver** keeps it so (the side's start and
length moved past the band, its `local` the leaning motion), **the judge**
its `RoundSide` alike, and both say what can't go there yet as on a box's
sides; **the planner** builds what is cut into it upright and moves it, as
round any moved side (step 5.2). **The generator** registers it
(`_leaning_round_side`: a `_Round` whose frame is `oriented` as it leans,
its `leans` keeping it from the main draws) and drills it now and then
from the leaning sides' stream; a rounding of a leaning rod's far rim keeps
its holes clear of it, its side's far end found by its face's normal, not
its lean. Tests: `tests/test_v2_plan_leanside.py` (five more parts: a hole
round a leaning boss at 0 and 90 degrees, one right through along its
lean, one low on a leaning cylinder, a circle of them; placed where every
program puts them, built and judged, leaned half a degree more fails, the
second kernel agrees; a boss round it, a side all band and a hole into the
band said; the generator's side and its draws), `tests/test_v2_spec_lean.py`
(a leaning boss's side takes things). The exit harness's per-seed proof on
129, 184, 381, 620, 646, 650, 830, 858, 1085, 1099 and 1123 (the eleven of
the first 1,200 that drill a leaning boss's or cylinder's side): all
passed, every mutant caught. Generator digests on seeds 0-149, old against
new: only 129 differs, and the impossible parts 60, 94, 96, 98 and 124,
made from generated ones.

**1b, the ability:**

- **Item-local face names.** `+x` is the item's own +x side: a block
  turned 30 degrees about z keeps its face names, each face's frame turned
  with it. Face axes are the item's own (frame.md's table, applied in the
  item's axes).
- **Positions keyed by face axes**: `place.u` and `place.v` (the face's
  first and second axes); `x`, `y`, `z` stay as aliases on a face whose
  axes are the part's (an aligned face), and are a fault elsewhere. The 1.0
  to 2.0 migration rewrites each position to its face-axis key; the
  aliases are read on input only.
- **A typed `direction`** on what stands or cuts: `normal` (the default:
  today's), a frame axis of a named item (`{"axis": "+x", "of": "i0"}`),
  angles from the face's axes (`{"tilt": angle, "towards": "u"}`, the
  tilt from the normal towards an axis, and a turn about the normal), or a
  reference (a face's normal, an item's axis, an edge's direction). A body
  takes `orientation` (a turn about each of its axes in order, or two
  directions), the first body included.
- **What follows:** a tilted cut's mouth on its face is the section of
  its shape by the face (an ellipse for a round hole), so fits and
  footprints use the section (item 3's foot); a tilted standing item's
  base meets its host in that section too.
- **In each program:** the solver places by frames and checks fits on
  sections; the judge's placement and oracle build their solids in the
  copy's frame (the oracle's `Frame` already takes any); the check
  compiler aims its probes along the frame; the planner writes ForgeIR's
  placements from the frame (v2's rigid motions); the generator draws
  rotations and tilts (a fraction of draws, so today's distribution stays
  the bulk) and its truth computes in frames; the second kernel's view
  reads faces by frame.

**1b's third move, item 3, decided (revision 17, 28 November 2026): no
major version, and the first body turned first.** Revision 12 made 2.0
the major of positions along `u` and `v` only and of each `depth` written
as an end condition, with 2b. Neither changes what any draft means, so
neither is a major:

- A position's other names, `x`, `y` and `z`, are read on input wherever a
  face's axes are the part's (the plan, 2.2 item 1: "x, y, z kept as
  aliases on aligned faces"), and every program reads both today, the
  same: no draft needs rewriting, and the writer keeps the brief's own
  axes. Revision 12's "u and v only" is withdrawn.
- A blind `depth` is a size, and is already its condition (`ends.Blind`);
  through, through everything, through the next face and up to a face are
  each written as theirs. Writing a size as `{"blind": size}` would change
  every draft's spelling and no shape.

So 2b's fourth step is minors, each an ability, and the migration
machinery (3.2) waits for the first step that changes what a draft
means. **Oriented bodies** (3.3, item 3 of 1b's plan) come first, as the
corpus's runs ask for them most (V2-stage4.md, 14.7 to 14.11: A04's
tilted bar, four domes not flat side down, a block turned on its base,
V1's false passes 16 and 23); a body's own place among others (crossing
bodies) follows with 4b.3's combine, start conditions and two directions
after it.

**The first body turned, planned (revision 17, schema 1.12).** The first
body (the one with no `on`) may take `orientation`: `{"turns": [{"about":
{"choose": "x"|"y"|"z"}, "angle": angle}, ...]}`, one to three turns,
each about one of the part's axes through the origin, by its angle,
anticlockwise seen from that axis's + end (the right-hand rule), in the
order given, each about the part's fixed axes. The whole part is drafted
as it stands before it is turned: every face name, axis, position and
size as if there were no orientation; the part as made is that, turned.
Only what the brief asks of the part as a whole, its limits
(`requirements.limits`, along the part's axes as it is turned) and its
mass, is of the part turned. A turn of a multiple of 360 degrees, or past
360 either way, and two turns in a row about one axis, are faults; any
other body, standing on a face, leans and turns there already (1.2,
1.5). Each program makes it its own way (R2):

- **The solver** lays the part out as it is drafted (its layout, fits and
  material unchanged) and keeps the turns; **the words and the views** say
  them ("the part, as drafted, is then turned 90 degrees about y: its own
  +z points along -x"), the views drawn as drafted, saying so.
- **The judge** places, builds its oracle and compiles its checks as the
  part is drafted, and judges each view moved back by its own inverse of
  the turns (`forge_checks.place.turns_of`; a view's `moved`: a B-rep's
  shape moved by OpenCascade, a mesh's triangles by a rigid motion, its
  tolerances its own plus their rounding). The brief's limits are judged
  on the view as it is, turned.
- **The planner** writes the part as drafted, then one `transform` of the
  whole part about the origin for each turn, its own (`forge_plan`); the
  preview's finding how deep a cut goes builds what is before the cut as
  drafted, not turned.
- **The build** meshes the part as turned: each finer box of its export
  tolerance (13.10) moved by the judge's turns, the box round the moved box.
- **The generator** turns the first body now and then (a stream of its
  own), says so in its brief, and grades the built part moved back by its
  own inverse; its mutants move an angle and change an axis.
- **The brief's own words**: a dome the brief has sit other than flat side
  down is drafted with an orientation that turns its flat side the way the
  brief says (up `+z`, down `-z`, right `+x`, left `-x`, front `-y`, back
  `+y`; sideways any of the four), or it is a fault; a turn the brief
  gives ("turned 30 degrees about the vertical axis") is drafted, or said
  in `unable`, never listed as not modelled (14.9).

Tests: `tests/test_v2_plan_oriented.py`.

**The first body turned, as built (revision 17, schema 1.12).** As
planned. **The reader** reads `orientation` (`draft.Orientation`, its
`Turn`s), a fault below 1.12, on a body with an `on` (`schema.ABSENT`),
for a turn of nothing or a whole turn, two in a row about one axis or a
fourth; the wire writes it back. **The solver** lays the part out as
drafted; `forge_spec.orientation` is its own reckoning of the turn
(`turn_of`, exact on quarter turns, `pointing`), for **the words** ("at the
origin; the whole part, as drafted here, is then turned -90 deg about Y
(its own +z then points along -x)"), **the views** (said under them: they
draw the part as drafted) and **two drafts compared** (turned otherwise, a
difference the person is asked). **The brief's own words**: a dome's flat
side "to the right", "up", "sideways" is where its orientation turns it
(`schema.WAY_WORDS`), else a fault; the sizes the words of a turn's axis
give of the body ("about its 10 mm wide horizontal axis") are its own
(`checks._turned_about_held`). **The judge** (`place.part_turn`, its own
`Motion`) asks each view moved back (`ViewProxy.moved`, answered by
`BrepView.moved`, OpenCascade's copy of the shape moved, and
`MeshView.moved`, the triangles moved, each one's deflection its own and
the rounding of moving it), the brief's limits of the view as it is
(`Judge.drafted`). **The planner** writes the part as drafted, then a
`transform` of the whole part per turn, `<first body>.part_turned.<k>`
(`Plan.turns`); the preview finding how deep a cut goes builds the part
upright (`orientation.upright`). **The build**'s finer mesh boxes are moved
with the part (`export_tolerance(suite, judge.as_turned)`). **The
generator** turns the part now and then (stream "forge-eval part turned",
0.12 of seeds; two turns 0.3 of those; quarter or half turns half the
time, else 5 to 85 degrees either way), says so in its first sentence ("the
whole part then turned 90 degrees about y"), writes 1.12, keeps its own
turn in its truth (`Truth.turned`), grades the built part moved back by it
and builds it turned (`v2_truth_occ.build`); its mutants move an angle by
8 and 16 degrees and change an axis. The suite's A04 (a bar "rotated 45
degrees about its 10 mm wide horizontal axis") is drafted; V1's false
passes 16 and 23 (a dome "sitting flat side to the right side") have their
right parts again, their wrong ones made turned so. The guide says it
(GUIDE_VERSION 35); V2-gaps.md loses the dome's row and the first body
turned. Tests: `tests/test_v2_plan_oriented.py` (read and written; what is a
fault; the words and the views; a dome turned right, up and sideways, or a
fault; built and judged on its B-rep and its STL: a dome flat side to the
right, a bar tilted 45 degrees with a hole through it, a hollow dome flat
side up; made upright, or turned 8 degrees more, it fails; a limit of the
part as turned; the plan's last step; the preview's depth as drafted; the
generator's part 15 turned, its mutants, graded moved back; two drafts
turned otherwise).

**A body at its own place, planned (revision 18, 29 November 2026; schema
1.13).** The corpus's crossing bodies (A03's three balls fused in a row,
A08's plus sign of two bars crossing at their middles, C07's jack of three
rods through one another's centres) are bodies that stand on no face:
each is at a point of the part, and fused with what is there. A body other
than the first may take `at` in place of `on`: `{"x": size, "y": size,
"z": size}` (signed, each an axis the brief gives or an assumption; an
axis it doesn't give is 0, assumed), where its own origin goes, the point
the first body sits on (frame.md: a block's bottom face's centre, a
cylinder's -end's, a whole ball's lowest point, a dome's flat face's
centre); and `orientation`, its own turns about that point, before it is
moved there. It is made as the first body is, turned, moved to its point,
and fused with the part made so far, which it must meet (else the part
comes apart: CAN'T, as one standing in the air is). The part is still
drafted as a whole: its points are in the part as drafted, and the first
body's orientation turns it with the rest. Its faces are its own, as the
first body's are, moved with it, and take what a turned or leaning item's
faces take (1b's step 5). What the solver models is unchanged: the
material under a face is its own item's, so a cut through a face goes
through its own item (frame.md), and where a body at its own place crosses
it, the cut is that deep: "through everything" or "through the next face"
(2b) go on through both.

- **The solver** places it as the first body, then moves its copy and its
  faces (`_moved_instance`, `_moved_faces`; a translation alone keeps its
  faces aligned), and asks where it meets nothing made before it.
- **The judge** places and builds its oracle's solid so, its own way
  (`place`'s first body, then its `Motion`); its `at` is held by face
  accounting (each point of its faces is where the spec puts it), as a
  buried face's fields are; what of it is buried in another body is
  held so too.
- **The planner** builds it as the first body, `transform`s it by its
  turns and its point, and fuses it with the part.
- **The generator** puts one now and then (a stream of its own): a body
  crossing the first, through its middle or at a point within it, turned
  or not, drawn after what stands and before the cuts and roundings, so
  that what is cut later goes through both as its definitions say.

Tests: `tests/test_v2_plan_at.py`.

**A body at its own place, as built (revision 18, schema 1.13).** As
planned, but where the generator puts it. **The reader** reads `at`
(`draft.At`, each axis a signed length, `{}` the origin), a fault below
1.13 or with an `on` (`schema.ABSENT`); the wire writes it back. **The
solver** (`placement._at_its_place`) places it as the first body with its
origin at its point, each axis not given 0 and said so, turns its copy and
its faces about that point (`_moved_instance`, `_moved_faces`), so what
stands on a turned one's face is placed by the face's own axes, u and v, as
on any turned item's; a first body with an `at`, or a later body with
neither `at` nor `on`, is a fault, and one whose box meets nothing made
before it is CAN'T (as every question of where a thing is, a fault for the
writer where it rests on a value the writer assumed: its point's, its
turns'). A cut made before it where it is (the box round all the
cut sweeps, from its mouth to its depth, a flat face's depth below for one
through the material under it, as far across as its mouth reaches on its
face, flat or round: `_across`) is asked about (`_check_filled`), and so is
one over a cut's mouth, or over where a cut right through its body comes
out, made before the cut or after it (it would close it: a rod through a
plate, made before the plate's hole, the hole cut through the plate's
material only and the rod left whole above and below it); a cut made after
it, where it is, goes through it too. **The words** say where it is and
how it is turned ("at its own place, its origin at x 0 (assumed), ...,
turned 90 deg about Z about that point, fused with what is there"; a
ball's lowest point), and so do **the views** and **two drafts compared**
(a body that sits elsewhere). **The judge** places it its own way
(`place._at_its_place`: `_body` at its point, then `Motion.about` its
turns) and holds its `at` by face accounting, its sizes checked as the
first body's; turned, every leaf of it is held by face accounting, as an
item's on a turned item's face is. **The planner** builds it from the solver's
copy, as it builds any copy moved by a frame, and fuses it. **The
generator** (stream "forge-eval at its own place", 0.1 of seeds, of which
about 0.06 fit) puts a block or a cylinder last, crossing the first body
alone (`_at_its_place`): its point within the box round the first body,
turned half the time (a quarter turn, or 5 to 85 degrees either way, about
any axis, a cylinder's not about its own), a share of it in the part and a share out of it, 1 mm clear of
everything else made before it (whose faces and edges it would cover), so
nothing is cut into it and nothing stands on it yet. It says so ("crossing
the body, its own origin (where it would sit as the first body) at x -4
mm, y -12 mm and z 4 mm, fused to it"), writes 1.13, and its mutants move
its point along each axis. The suite's A03 (three balls in a row), A08 (a
plus sign, before drafted as a bar and two halves standing on its sides)
and C07 (a jack) are drafted with it, and X12 (two loose cubes, 10 mm
apart) ends CAN'T: its second cube meets nothing. A06 (a bead: a hole
through a ball) and C06 (a hydra: six rods round a pole, 60 degrees apart),
whose reasons not to be drafted had been out of date since schema 1.6 and
3b's first step, are drafted too. The guide says it (GUIDE_VERSION 36);
V2-gaps.md keeps only copies of such a body (a pattern of bodies, 4b.4).
Tests: `tests/test_v2_plan_at.py` (read and written; what is a fault; an
axis not given assumed; the words and the views; meeting nothing is CAN'T;
filling a cut made before it, or closing one's mouth or its way out, is
asked; built and judged: a plus sign with a hole through its second bar,
square and at 30 degrees, balls in a row, one a millimetre out failing, a
rod through a plate cross-drilled by the plate's hole made after it;
two drafts placing it otherwise; the generator's parts 66 and 15, graded
and judged, and its mutants).

### 3.4 Item 3: any analytic face hosts

**Today:** an item goes on a flat face (a rectangle, disc, ring or
outline) or on a cylinder's, tube's or bore's round side, at angles where
its direction is a frame axis; every other curved face turns it back.

**3a, the substrate:** one **placeable face** protocol in each program,
today's two kinds behind it, byte-identical:

- `frame_at(position) -> Frame`: the face's frame at a point given in its
  own coordinates (a flat face's `(u, v)`; a round side's angle and height);
- `outline`: where on the face a point may be (the face's own boundary in
  its coordinates);
- `foot(item, position) -> Shape`: the item's section carried back to the
  host, in the face's coordinates (a hole's circle on a plane; on a round
  side, its curve of contact developed onto the side), which is what fits,
  overlaps and edge distances are decided on;
- `material(position, direction)`: until 2b, today's material model.

Status of 3a: its first part is built in the solver, the judge and the
generator, byte-identical (the fingerprints of 40 sample seeds): each
program's flat face and round side give their `frame_at` a point (a flat
face's at its `(u, v)`; a round side's at its angle and the distance from
its middle, `n` out of the material, `v` its axis), every copy is placed
at its host's frame there, and the solver and the judge place through one
registry of host kinds (`_HOSTS`: how a kind's copies are placed, and what
is checked of each once numbered). Its second part moves `outline`, `foot`
and `material` behind the same protocol.

Status of 3a's second part: built in the generator (with step 5.4) and in
the solver and the judge, byte-identical (the fingerprints of 40 sample
seeds): each program's flat face answers where a footprint lies on it
(the solver's `FlatFace.holds`, `meets`, `fits_somewhere`, `in_its_hole`,
`touches_its_edge`; the judge's `FlatFace.holds`; the generator's
`_Flat.holds`) and the material under one (the solver's `material_under`,
`most_material_under` and `uniform`; the judge's `same_under`,
`material_at`, `most_under` and `least_under`; the generator's
`material_under` and `uniform`), and a round side the material a cut
along its radius meets (the solver's `SideFace.material_under`,
`most_material_under`; the judge's `RoundSide.material`). The placement,
the views, the checks, the comparison, the planner and the spec grading
ask the face. The foot is each kind's own outline in the face's axes
(`foot` in the generator; the solver's and the judge's footprints by
kind): on a flat face, where it is placed only moves it, so the face
needs nothing more; 3b's curved hosts give theirs its development on the
face.

**3b, the ability:** analytic hosts: planes in any orientation (1b), a
cone's side, a sphere, a dome, a torus (a round's face, a toroidal
fillet), a round-ended tab's end (a half cylinder), and a round side at any
angle (today only where the direction is a frame axis). On a curved host,
a position is along the face's own coordinates (angle and height on a
cone; latitude and longitude on a sphere, from a stated pole and zero
meridian), the default direction is the surface normal, and the foot is
computed exactly (a cylinder's circle on a sphere is a circle of the
sphere; on a cone or torus, an intersection curve the oracle certifies,
item 4). Freeform hosts wait for 4b.0d3.

**3b, planned (revision 14, 17 November 2026): one host at a time, the
most asked for first.** Each step is proven as 1b's were (each program's
layout, the oracle, the planner, the generator's draws, the second kernel,
the exit harness old against new) before the next starts.

1. **A standing item round a side at any angle.** A boss, a post, a tab
   or a rib round a rod, a tube or a bore, at any `place.angle`, and a
   circle of any count of them (three bosses 120 degrees apart): today
   one stands only where it faces along a frame axis, so a circle of three
   is refused. It is placed as at the frame axis at or below its angle,
   then turned with the side about its axis by the rest (the motion
   pattern of 1b's third move: its faces, its edges and what stands on
   them moved with it). No schema change: `place.angle` already takes any
   angle.
2. **A ball's or a dome's round surface.** A hole into it, a boss or a
   post on it, at a latitude and a longitude from a stated pole and zero
   meridian; the default direction the surface normal; the foot exact (a
   round item's foot on a sphere is a circle of the sphere). A schema
   minor (the surface's name, the position's fields).
3. **A cone's side.** At an angle round it and a distance along it; the
   default direction the surface normal; the foot the curve where the
   item meets the cone, certified by the oracle (item 4).
4. **A round-ended tab's end** (half a cylinder): as a round side over
   its half.
5. **A torus** (a rounded edge's face): with 4b.0d1's certified
   face-face intersections.

**3b's first step, as built (revision 14).** A boss, a post, a tab or a
rib stands round a rod's, a tube's or a bore's side at any angle, and a
circle of any count of them. At an angle that isn't a frame axis's it is
placed as at the frame axis at or below it, then turned with the side
about its axis by the rest: **the solver** gives such a copy that turn
(`_Copy.motion`) and places it on, before its host's own motion where the
side is moved (`_then`), so its faces, its edges and what is on its far
face are moved with it as a turned item's are; **the judge** turns the
copy so (`Motion.about`), a copy moved already moved on by its host's
motion, its box the upright copy's moved by both (`_moved_copy`); **the
planner** builds it upright and moves its tools (`moved_tools`, as for a
turned item), unchanged; **the generator** draws a boss or a post round a
side at any angle on a half-degree grid now and then, and now and then a
circle of three, five or six (`_angled_now_and_then`, a stream of its
own), its far face's axes turned with it; **the second kernel's
agreement** tells a tool's face lost before the tool is moved (a standing
item's foot trimmed to the side, then turned round it) on the part of the
step that lost it (`_gone_inside`; a kept plan, 24's). The guide says so
(and its version is 7: its text changed with 1b's third move and the
version didn't). Tests: `tests/test_v2_plan_roundangle.py` (placed as at
the axis below, then turned; every program's layout agrees; built and
judged: a boss at 30 degrees, a post at 200, a circle of three bosses, a
tab, a rib along the rod, a boss round a rod lying along x, a boss in a
tube's bore, a hole in its far face, its rim rounded, a post's top edges
bevelled; turned half a degree more fails; the second kernel agrees, a
kept generated part's too).

**3b's second step, as built (revision 14).** A hole, a boss or a post goes
on a ball's or a dome's curved surface (its `surface` face), at a
`place.latitude` (schema 1.6: from its equator towards its pole, the way the
ball stands; 90 degrees, its pole, where none is given) and a `place.angle`
round its pole, and a circle of them round it. It is placed as at the pole
(standing there as on a face facing that way, its length round the pole),
then turned about the ball's centre, down to its latitude and round to its
angle, with 3b's first step's turn (`_Copy.motion`): **the solver** keeps
the surface as a `BallFace` (its centre, pole, radius; a dome's or a whole
ball's, standing or not; the material a cut along its radius meets, a
dome's less towards its rim) and places through `_HOSTS`; **the judge**
keeps it as a `RoundBall`, its copies moved so (`Motion.about`), and
compares the two; **the planner** builds what stands on it from the plane
through the ball's centre, less the ball as the part has it seen from where
the item is placed before it is moved (so the foot lies on the part's own
surface once moved, and OpenCascade's seams don't meet), and a hole as round
a side; **the oracle** keeps a standing item outside the ball; **the
generator** puts holes, bosses and posts on balls' and domes' surfaces now
and then (`_onto_ball`, a stream of its own), at latitudes clear of a
dome's rim or a standing ball's equator, and circles of two to six. Its
edges are rounded and chamfered as at its pole, then turned; its joint with
the ball and a hole's mouth, curves on the ball, all along them: the
planner names the joint's edges by the faces the item has upright (which
also fixed a joint round an angled boss on a side, 3b's first step's), and
the oracle bounds both in the band round the ball's surface, as round a
side's (`round_band`, the ball's or the side's place on the part). Its
faces take nothing yet; a hole goes right through a whole ball standing on
nothing only; a hollowed ball's surface takes nothing; the check compiler
holds its place and sizes by face accounting, as a turned item's, and a
rounding in a band unmeasured, as round a side. With it, a STEP file
states its uncertainty rounded up to the six figures OpenCascade writes
(`export._stated`), so it never states the part tighter than it is
(generated part 0, 3b's first step's, wrote 3.2656402e-06 mm as
3.26564E-06). Tests:
`tests/test_v2_plan_ballsurface.py` (1.6's own; placed as at the pole, then
turned; every program's layout agrees; what isn't built yet is said; built
and judged: a boss and a post on a ball, a post on a dome, a circle of holes
round a ball's pole, a hole right through a ball, a boss at its pole, on a
ball and a dome standing on a plate, round a ball standing on the plate's
side, a boss's joint with the ball rounded, a hole's mouth bevelled, a
post's edges rounded; turned half a degree more fails; the second kernel
agrees); `tests/test_v2_plan_roundangle.py` gains a joint round an angled
boss.

**3b's third step, as built (revision 14).** A hole, a boss or a post goes
on a cone's tapered side (its `side` face, closed before), placed as round
a round side: a position along the cone's axis from its ends or its middle
and a `place.angle` round it, and a circle or an arc of them round it; no
schema change. Its direction is the side's normal, leaned from the radius
towards the narrower end by the half angle. A hole goes in along it; a boss
or a post is placed as at the frame axis at or below its angle, standing
out along the radius there, then leaned with the slope about the line
through its point round the cone, then turned about the axis by the rest
(3b's first step's turn, with the lean before it). Its foot is carried in
twice as far as the side falls away under its farthest reach where the
cone is narrowest under it. **The solver** keeps the side as a `ConeFace`
(its axis, start, length and radii at its ends, which end stands on a face;
the least material under a mouth, from points all round its rim, the cone
being convex: `exit`) and places through `_HOSTS`, saying what runs past an
end, is as wide as the cone there, is too deep, or overlaps; **the judge**
keeps it as a `RoundCone`, its copies leaned and turned so (`Motion.about`),
and compares the two; **the planner** builds what stands on it from as deep
as its foot goes, less the cone as the part has it seen from where the item
is placed before it is moved (turned about its axis a cone is itself, so
only the lean matters to the oracle's `cone_seen_upright`); **the oracle**
keeps a standing item outside that cone, and bounds a joint's or a mouth's
rounding in the band between the cones a reach out from the side and in
from it; **the generator** puts holes, bosses and posts on cones' sides now
and then (`_onto_cone`, a stream of its own), alone or in circles of two to
six, halfway along, offset or from an end. A hole into a cone's side is
blind, for now; its faces take nothing yet. With it, the oracle's sphere of
directions round a point always counts the two circles that make a corner
as through it, however nearly they run together (two faces' normals a hair
apart made a corner the cross product put just off both, and none counted:
an `IndexError`, met on a circle of holes round a cone). Tests:
`tests/test_v2_plan_coneside.py` (placed round it, square to the cone; every
program's layout agrees; what isn't built yet or doesn't fit is said; built
and judged: sixteen parts, a boss, a post, holes, a circle, an arc, on cones
standing, pointing down, lying along x, on a turned block's side, widening,
coming to a point, a joint, a rim and a mouth rounded; turned half a degree
more fails; the second kernel agrees).

**3b's fourth step, as built (revision 14).** A round-ended tab's far end
(closed before) is a round side over its half, named by the way the tab
sticks out: a hole, a boss or a post goes on it by a position along its
axis (the tab's thickness) and an angle round it, within a quarter turn of
its tip, the item's reach round it included; copies go in an arc; no schema
change. **The solver** keeps it as a `SideFace` with its `half` and how far
the tab runs on `behind` it, and says what runs off the half, a circle of
copies, or a hole deeper than the tab holds (the tab's section across its
thickness is convex: the least is along the lines through the mouth's two
sides round the axis, on through the half-disc and the straight part, until
out of its side or at its foot: `_tab_exit`); **the judge** keeps it as a
`RoundSide` with its `half` and holds a copy to it; **the planner** and
**the oracle** build what is on it as round any side (a standing item from
the plane through the axis, outside the side's cylinder); the planner's
edge queries take a mouth's or a joint's whole box on any face that isn't
flat, not only on those named as round ones (a tab's end is named `+z`);
**the generator** puts a hole, a boss or a post on a round tab's end now
and then (`_onto_end`, a stream of its own), one at a time, where nothing
rounds the tab's edges. A hole into it is blind, for now; a turned tab's end
takes nothing yet. With it, the generator's copies of holes on a ball's
surface or a cone's side keep no axes, as the judge's and the solver's keep
none (test_v2_eval_truth's three placements failed on c6a62b3). Tests:
`tests/test_v2_plan_tabend.py` (placed round its half; every program's layout
agrees; what runs off it, a circle, a hole through or too deep, a turned
tab's end are said; built and judged: a hole at its tip and at an angle, a
boss, a post, an arc of holes, a tab thick along x, one on the plate's side,
one all round end, a deep hole, a boss's joint and rim and a hole's mouth
rounded; turned half a degree more fails; the second kernel agrees).

**A ball's and a cone's seam kept clear, as built (revision 16).**
OpenCascade makes a ball about the frame's z, its surface's seam the
half-circle from pole to pole through +x, and a cone about its axis, its
side's seam the line along it at `gp_Ax2`'s first axis. Something on the
surface whose foot crosses the seam, or runs round a pole, was joined or
cut across the seam's two edges, or round the pole's point, and
OpenCascade left the part holding only loosely, by millimetres, or refused
it: all 15 of the exit pair's 5,000 parts that were unable (406, 660,
2270, 2276, 3005, 3295, 3932, 4031, 4989, 2626, 2947 across a ball's seam
or round its pole; 476, 1073, 2288 by it; 644 across a cone's). **The
planner** makes such a ball turned about its centre, or such a cone about
its axis, so that nothing on it comes within a millimetre of its seam or a
pole (`forge_plan.seams`: of some 14,400 turns of a ball, 360 of a cone;
a ball a plane cuts through its centre, a dome or one seated in its face,
with its poles well out of the plane and as little out of its way up as
keeps everything clear). The ball or cone it cuts each thing on it with is
turned alike, and
so is a hollow's inner ball (`Chain.seams`, `Chain.seamed`). Where nothing
comes so near, it is made as it always was, the same document. **The exact
view** takes a ball's face's box from its boundary and those of the ball's
six extremes on it (`_add_face`): OpenCascade's own takes the whole of its
parameters' rectangle, 4.85 mm past a turned dome's flat face, which face
accounting held as material past the spec's. **A hole on a ball's surface
or a cone's side** has its tool carried into the air past its mouth first
(5.2), as a hole into a round side has: its definition's tool's end
touches a ball at the mouth's middle, a cone along a line, and 2947's hole
was made a solid of its own. All 15 parts are built and graded clean now. Tests: `tests/test_v2_plan_ballsurface.py` (a boss
across a ball's seam, a boss and a hole by a dome's pole, built and judged,
the second kernel agreeing; turned only where something is near, and
clear), `tests/test_v2_plan_coneside.py` (a hole across a cone's seam; a
boss at 0 on it).

### 3.5 Item 2: depth by geometry

**Today:** a cut's depth is a length or `through`, and `through` means
through the most material under its mouth, which the solver computes by a
per-kind algebra (a plate's thickness, a cone's taper, a dome's height,
a turned part's profile: `geometry.py`'s depth models); the oracle and
generator compute their own.

**2a, the substrate:** an **end condition** in each program: `blind(d)`
and `through_all`, expressing today's two cases, byte-identical (today's
`through` is `through_all` as the solver's material model defines it).

Status of 2a: built, byte-identical (the fingerprints of 40 sample
seeds): `forge_spec.ends` (`Blind(depth)`, `ThroughAll`, `end_of(item)`),
through which the solver (placement, pockets' floors, holes' shapes), its
comparison and views, the judge's placement and check compiler, the
planner and the spec grading read a cut's end. The generator's own plans
keep a depth or none (through) until 2b gives them its conditions, with
the regressions' plans migrated.

**2b, the ability:** the definitions gain the end conditions as CAD means
them, feature-level: blind, through-next (the first face that covers the
whole profile), through-all, up-to-face, up-to-vertex, up-to-body,
offset-from-face, from-to, symmetric (mid-plane), with **two directions**
(each its own condition) and **start conditions** (from the host face, a
named face, a vertex, an offset). The **preview build resolves** each
before confirmation: the depth it reaches is recorded in the spec with its
condition and shown, and the person confirms the resolved value; the
**oracle and the generator verify** it on their own shapes (the condition
re-evaluated: the face reached is the first covering the profile on the
oracle's shape). The solver's material algebra is **retired**: a blind cut
that breaks through, or a through cut that doesn't come out, is found by
the preview's resolution and the oracle's check, not predicted; the
solver keeps only what it can decide on its own frames (a mouth on its
face, overlaps). What the solver turned back for material (stage 4's
impossible draws: "deeper than the material under it") is turned back by
the preview's resolution with the same question, so the exit harness's
impossible outcomes are part of 2b's proof. The 1.0 to 2.0 migration
writes each `depth` as `blind(d)` and each `through` as `through_all`,
which the proof holds oracle-equal.

**2b, planned (revision 15, 18 November 2026): the conditions each
program can decide on its own first, then those only the shape decides.**
Today's `through` goes through the material under the cut's face as the
definitions model it (frame.md): into a hollowed body's cavity, never out
of its far wall; and a blind depth is a number, which keeps no intent when
the part changes. Each step is proven as 1b's and 3b's were (each
program's layout, the oracle, the planner, the generator's draws, the
second kernel, the exit harness old against new) before the next starts.

1. **Through everything, and up to a face (schema 1.7, a minor):** a
   cut's `depth` may be `{"through_all": true}`, through all of the part
   made so far along its axis, cavities and all (a pin hole through a
   hollow housing's two walls); or `{"up_to": {"item": ..., "face": ...},
   "offset": size}`, its floor in the plane of a flat face of an item made
   before it, square to the cut, the offset back towards its mouth (a
   pocket down to a ledge's height, following it when the ledge moves).
   Each program decides both on its own: the solver, the judge, the
   planner and the generator each from their own faces and boxes, as far
   as everything made so far reaches, or to that face's plane. Today's
   `through` and a blind depth are as they are.
2. **Through the next face that covers it** (`{"through_next": true}`):
   out of the material all across its mouth for the first time, as the
   shape says. The oracle and the generator decide it on their own
   shapes; the solver's material model gives its own answer, and the
   preview build's resolution (step 3) settles a part none of them can.
3. **The preview resolves, the person confirms:** a condition the solver
   can't decide alone is built before confirmation, the depth it reaches
   recorded with its condition and shown, confirmed as any value is; the
   oracle checks it again on its own shape. The solver's material algebra
   is retired where the preview decides better.
4. **Schema 2.0:** positions along a face's own `u` and `v` only, and
   every cut's end written as its condition, the one migration proven on
   every draft Forge holds (`tests/v2_migrations.py`); start conditions
   and two directions with it.

**2b's first step, as built (revision 15, schema 1.7).** A cut square to
a flat face may go `{"through_all": true}` or `{"up_to": {"item": ...,
"face": ...}, "offset": size}` (sizes.md; frame.md: a cut depends on the
item it goes up to, which is made first). **The reader** reads them as
`Through(everything=True)` and `UpTo`, `forge_spec.ends` as
`ThroughEverything` and `UpToFace`; below 1.7 either is a fault; the wire,
the words ("right through everything behind it", "down to the plane of
...'s ... face, ... short of it") and the views say them. **The solver**
works out each copy's depth on its own (`_end_depth`, kept as
`Instance.depth`, read by `cut_depth`): through everything, to the
farthest corner behind the mouth of every body placed before it, and a
millimetre on; up to a face, to the plane of a declared flat face of an
item with one copy, parallel to the cut's, less the offset, which must
leave more than nothing (else it asks), and which is then held as a blind
depth is (it must fit in the material under the mouth, and a counterbore
must leave some of the hole below it). A leaning cut, or
one round a side, on a surface, a tab's end or a turned item's face, it
can't do yet, and says so. A body made after a cut through everything and
standing in its way would close it: asked (`_check_closed`); one made
before it is cut through. **The judge**
works out its own (`_end_depth`, from its own boxes and faces, 2 mm on);
**the check compiler** checks a cut through everything open along its axis
as far as that, and one up to a face by its floor in that plane, within
the general tolerance for the depth it comes to; **the planner** cuts each
copy to its depth. **The generator** draws them now and then (stream
"forge-eval ends", 0.35 of the holes, pockets and slots just drawn on a
flat face): one through goes through everything; a blind one up to a face
of an item with one copy behind it by at least its depth, its offset what
is left, or (0.3) through everything too. It decides both from its own
model: through everything, past the reach of its own solids made before,
every depth along it material all across its mouth and a gap round it or
air all across, coming out of material, or in again, only on a face it
keeps and that holds the mouth, which is then taken (and its way across a
hollow kept clear there), and nothing made after it that adds to the part
stands in its way (the box round its mouth along its axis; what of an item
is carried on into its face counts for nothing: the solver asks about such
a body, as test_v2_eval_truth's mutants found on 58047d1); up to a face,
its depth read from its own faces at every build, so a mutant that moves
that face moves the floor with it.
Its mutants move the offset (the depth with it) and make a cut through
everything blind; `impossible()` leaves an ended cut alone. Spec grading
counts a hole through everything as through, and one up to a face by the
depth it comes to. The guide says them (GUIDE_VERSION 11), its schema
takes them, and a question about such a depth offers "through" or a size.
Tests: `tests/test_v2_plan_throughall.py` (read and written back; below
1.7 a fault; each copy's depth as every program places it; what isn't so
is said, a body made after one through everything in its way asked
about; built and judged: through everything a hollow box's two walls,
from its side, a plate and its block, a hollow box and a boss made before
under it, a row of two, a slot, and up to a face a hole, a pocket down to
a ledge's base, a turned pocket; one wall
for everything, everything for one wall, and a floor a millimetre off
each fail; the second kernel agrees; the generator's drafts say 1.7 and
its cut through everything leaves a hollow's floor open). The exit
harness's per-seed proof on 27 generated seeds that end a cut so: all
passed, and every mutant that changes the shape was caught. Generator
digests on seeds 0-149, old against new: only the 85 that end a cut
differ, and the impossible parts whose attempts do.

**2b's second step, as built (revision 16, schema 1.8), with the third's
resolution for it.** A cut square to a flat face may go
`{"through_next": true}`: on until it is out of the part all across its
mouth for the first time, as the shape says (sizes.md, "Through the next
face"). **The preview resolves it** before confirmation
(`forge_occ.resolve`): what is made before the cut (the spec's items up to
it in the order made, its late roundings not yet) is built through the
build loop, and the cut's mouth, carried along its axis past all of it, is
taken in common with it; each solid of what is left lies across a stretch
of depths, exactly (its bounds with the axis turned to be the third), and
where the stretches that begin at the face end is where it first comes
out. Every copy must come out at the same depth; that depth is written into
the draft as the cut's `reaches` (mm, to six places), shown ("right through
the next face it comes out of (40 mm deep, as the preview found it)"), and
confirmed with the rest; the spec run finds it afresh every round, and a
spec without it can't be locked. **The solver** reads `ThroughNext` as a
through all (`ThroughNext` is one) until it is found, then the depth found
(`Instance.depth`), asks nothing of what stands on the far face (the shape
decides), and asks about a body made after it standing within a millimetre
of where it comes out (`_check_closed`); **the planner** cuts to that
depth; **the judge** finds the depth again on its own (`_next_depth`: the
oracle's shape of what is made before the cut, asked at points round the
mouth's outline and within it every 0.05 mm, then halved to 10⁻⁶ mm),
refuses a `reaches` it doesn't agree with within the general tolerance for
that depth, and cuts the oracle's to its own; **the check compiler** checks
it open as far as that. **The generator** draws it now and then (stream
"forge-eval through next", 0.3 of the holes, pockets and slots just drawn
square to a flat face and not ended so already) and decides it on its own
model: as for through everything, every depth up to where it first comes
out is material all across its mouth and a gap round it, and it comes out
on a face the generator keeps and holds it, which is then taken (out into
a hollow, what stands there after keeps 1.5 mm clear). The exit harness
and the fingerprints resolve its drafts as the spec run does. The guide
says it (GUIDE_VERSION 12); its schema takes it (and the `reaches` Forge
writes). Tests: `tests/test_v2_plan_throughnext.py` (read and written; what
is a fault; the preview finds 30, 3, 40, 20, 40 and 40 mm through a solid
box, a hollow box's top wall, a boss made before under it, a pocket from
the far side, a pocket on through a boss, a row of two; copies that come
out apart are said; the spec waits for it; a body made after it is asked
about; built and judged, the judge finding the same depth; a depth the
preview didn't find is refused, and one never found fails; the second
kernel agrees; the generator's drafts say 1.8, and its own shape stops
where it first comes out). The exit harness's per-seed proof on 20
generated seeds that cut through the next face: all passed, and every
mutant was caught. Generator digests on seeds 0-149, old against new: only
the 50 that cut so differ, and the impossible parts whose attempts do.

**2b's third step, through the next face on a curved face, as built
(revision 16; schema 1.8).** A hole goes `{"through_next": true}` from a
round side's outside, a ball's or a dome's surface, a cone's side or a
round tab's end, along its axis (sizes.md, "Through the next face"): where
plain `through` can't say how far (a dome, a ball standing on something, a
cone's side, a tab's end), the shape says, and the preview finds it before
confirmation. **The solver** lets it be cut there (`_curved_end`), each
copy as deep as the preview found (`_next_on`); through everything and up
to a face there, and anything through the next face from inside a bore,
it still says it can't. **The preview** (`forge_occ.resolve`) carries a
disc of the hole's mouth along its axis from a millimetre out (its end
then meets the curved face nowhere) through what is made before it.
**The judge** finds the depth again on the oracle's shape round the disc's
rim and within it (`_next_round`, `_comes_out`); across a face at a slant
the points round the rim find a hair less than the deepest, so where the
two agree within the general tolerance it is made as deep as the spec
records. **The planner** cuts to that depth, carried into the air past both
ends where that is proven clear. **The generator** puts a hole through the
next face on a ball or a cone now and then (stream "forge-eval through
next round", after `_onto_ball` and `_onto_cone`), how deep from its own
shape of what is made before it, asked round 720 points of the rim and
within it, the same for every copy (`_comes_out_alike`). Tests:
`tests/test_v2_plan_throughnext.py` (a rod right across, a tube's wall
into its bore, a dome out of its flat face, a ball seated in a plate and
on through it, a cone's side, one standing on a plate: the preview's
depths, built and judged; through everything on a ball and through the
next face from inside a bore said; the second kernel agrees). The exit
harness's per-seed proof on the generated seeds that cut so (31, 154,
198, 229, 291 of the first 300): all passed, and every mutant was caught.
Generator digests on seeds 0-149, old against new: only 31 differs, and
the impossible part 119, one of whose attempts does.

**And on a turned or a leaning item's face (revision 16).** A cut through
the next face goes on a turned item's face or a leaning item's far face
too: **the solver** places it upright as any cut there (`_curved_end` in
place of the flat-only rule; plain `through` on a leaning far face is
still said); **the judge** places it upright, then, moved, finds where it
comes out along its moved axis round its mouth's outline moved
(`_next_moved`, `_Layout.upright` keeping the upright placing from asking
the oracle in the wrong place); **the preview** takes the mouth along the
face's own u and v as moved (`face.frame`); **the planner** builds it
upright to that depth and moves it, as any cut there, carried on past its
far end where that is proven clear where it is moved to (`Context.placed`:
a moved cut's carrying was proven on it as it stands upright before), boxes
that overlap by less than a length's sixth place only touching. Slanting
out of a face, its end's rim touches the face where it has come out all
across its mouth, and OpenCascade leaves a shell open there; carried on, it
crosses the face cleanly (generated part 184: a hole down each of a row of
leaning bosses, out of the block's floor). **The generator**
puts a hole through the next face on a turned item's face or a leaning
item's far face now and then (the same stream, after `_onto_turned` and
`_onto_leaning`), how deep from its own shape round its rim
(`_on_flat`'s sampled way). Tests: `tests/test_v2_plan_throughnext.py` (a
hole and a pocket out through a leaning boss's or post's far face and on
through the plate, a hole down through a turned post and the plate, one
across it from its side: built and judged; the second kernel agrees; the
generator's part 0 draws one; `tests/test_v2_plan_build_generated.py`
keeps part 184). The exit harness's per-seed proof on 0, 3, 7, 67, 85,
117, 129, 149, 175, 184 and 186, which draw one: all passed, every mutant
caught.

**And through everything there (revision 16).** A cut goes through
everything (`{"through_all": true}`) from the same faces: a hole round a
rod's side, on a ball's or a dome's surface, on a cone's side, and any cut
on a turned item's face or a leaning item's far face or side (sizes.md,
"Through the next face"): on along its axis until it has passed everything
the part reaches behind its point there, each copy from its own point and
way where it is on the part. **The solver** works that out as on a flat
face, from every copy's box (`_everything_from`), once each copy is where
it is (a ball's copies are moved round it, a turned or leaning item's
face's copies moved with it, the upright copy kept as deep, `_deep`); a
body made after it whose box meets the box round all it sweeps, as wide as
its mouth every way, is asked about (`_check_closed_swept`; square to its
way only, and through the next face too, since revision 26). **The judge**
does the same on its own boxes (`_everything_at`), and finds a cut through
the next face round the side of what stands on a turned item's face where
it is moved to as well (`_next_round` after the move; upright, it waits).
**The planner** cuts to that depth, carried past both ends where that is
proven clear. **The generator** turns a hole just drawn round a side, on a
ball or on a cone, or a cut on a turned item's face or a leaning box's
side, into one through everything now and then (`_everything_now_and_then`,
stream "forge-eval through everything round", 0.3), as deep as its own
solids reach behind each copy and its own margin on (`_everything_round`
on a curved face: past where it first comes out of what it is cut into all
across, what it goes through lies all across it or not at all, and its way
is kept clear of what is made after; on a flat one as any cut through
everything, where it comes out on faces it keeps). Up to a face from there,
and anything through the next face or everything from inside a bore, is
still said. Tests: `tests/test_v2_plan_throughnext.py` (round a rod, on a
dome and a ball seated in a plate, a cone's side, out through a leaning
boss and the plate, down through a turned post and the plate: as deep as
every box reaches, every program's layout agreeing, built and judged; a
boss made after it under the plate asked about, made before it not; the
second kernel agrees; the generator's draws), and the refusals moved to
up to a face (`tests/test_v2_plan_throughall.py`). The exit harness's
per-seed proof on 0, 16, 26, 29, 31, 57, 84, 85, 106, 115, 118, 196, 209,
229 and 248 (the fifteen of the first 300 that cut so: round a side, on a
ball, on a cone, on a turned item's face): all passed, every mutant
caught; part 31 first held, a counterbore at the middle of a dome's flat
face cut where a hole through everything from its surface had gone through
it, and the generator takes such a crossing on any flat face it keeps.
Generator digests on seeds 0-149, old against new: only the eleven of
those that draw one differ, and the impossible parts 97, 104, 110, 114,
119 and 128.

**And up to a face from a turned or leaning item's face (revision 16).** A
cut goes up to a face from a turned item's face, or a leaning item's far
face or side, too (sizes.md): to that face's plane, square to the cut where
it is on the part, less the offset. **The solver** and **the judge** place
it upright as any cut there, and work out how deep, and whether the face is
square to it and behind its mouth, where it is moved to (`Layout.motion`,
`_Layout.motion`: the face's motion while it is placed upright, which their
`_end_depth` applies to its plane and its way; through everything on such a
face is found so too); so a pocket's floor there is where it ends. **The
generator** ends a blind cut just drawn on a turned item's face or a leaning
box's side up to a face behind it now and then, from the same stream as
through everything (`_everything_now_and_then`, half of those it ends:
`_BLIND_UP_TO`). From a leaning item's far face no face is square to it,
and that is said. Tests: `tests/test_v2_plan_throughnext.py` (down a turned
post to the plate's bottom and top, from a leaning post's side to the
plate's side: placed where every program puts them, built and judged; from
a leaning boss's far face said; the generator's part 66). The exit harness's per-seed proof on 66, 297
and 314 (the three of the first 400 that end so, from a turned item's
face): all passed, every mutant that makes another part caught (314's
makes the same part). Generator digests on seeds 0-149, old against new:
only 66 differs.

**And what stands on a leaning box's side (revision 16).** A leaning post's
or block's flat sides take what stands on a face too, square to it
(place.md, "A leaning item's sides"): a boss, a post, a tab or a rib,
placed on the side less the band along its foot as a cut is, upright, then
leaned with the box. **The solver** keeps it clear of the face the box
leans on: every corner of the box round it, as it stands upright and moved
with the box, is over that face's plane, or it asks whether it should be
shorter or stand higher up the side (`_clear_of_the_lean`). What leans on
such a side, and what stands round a leaning boss's or cylinder's round
side, is still said, by **the solver** and **the judge** alike. **The
generator** stands one on a leaning box's side, or on a leaning item's far
face, now and then, from the streams it cuts there with (`_onto_leaning`,
`_onto_leaning_side`: what that kind takes, while the part is not yet as
big as it is drawn to be), its corners clear of the face it leans on by
the generator's gap (`_clear_of_the_lean`). Tests:
`tests/test_v2_plan_leanside.py` (a boss on each side, across, from and
under the way it leans, and a post on a leaning block's side: where every
program puts them, built and judged, the second kernel agreeing, and a
lean half a degree more caught; a tall one reaching the plate asked
about; what leans there said; the generator's own shape, built and graded,
and one reaching down into the plate not fitting). The exit harness's
per-seed proof on 247 and 1162 (the two of the first 1,163 seeds that
stand something on a leaning item's face, both on its far face): both
passed, 247's mutant caught (1162's makes the same part). Generator
digests on seeds 0-149, old against new: only the impossible part 41
differs (its leaning block's far face drawn from the wider choice).

**And a turned item's far face over any face (revision 16; step 5.5's
second part).** A turned block's or post's far face took things only where
its turned outline lay wholly on a host with the same material under all
of it; on any other flat face (a ledge over the plate's edge, a pocket's
floor, a leaning item's far face) it was closed. Item 2b measures depth on
the shape, and the material under such a face is now as with the item
upright (frame.md): its own height and, where what is cut there is wholly
over its host's face, the host's material there too, read along the host's
axes. **The solver**'s `Over` (forge_spec.geometry) carries the face over
its host, and where the face is turned from the host's axes (the
difference of their turns), `least_material_under` and
`most_material_under` read the host's material under the footprint turned
into the host's axes, piece by piece (`_into_host`: a disc's centre turned,
a rectangle's or an outline's outline turned); `_far_material` gives a
turned item's far face its host so (`_far_over`), closing it only on a
moved face without the same material under all of it, or round a side.
**The judge**'s `Over` keeps the turn, and reads its host's material at a
point or under an outline turned so (`_on_host`, `_host_outline`); its
`_turned_far` gives the far face its host's outline turned into its own
axes. **The generator** keeps a turned box's far face on any face it
stands on (`stand_flat`): its own height and the least of its host's under
its foot. Tests: `tests/test_v2_plan_turnedover.py` (over a ledge, over the
plate and past its edge, right through; in a pocket; on a leaning post's
far face: the least under each hole, deeper asked about, every program's
layout agreeing, built and judged, the second kernel agreeing). The exit
harness's per-seed proof on 54, 110 and 115 (the three of the first 150
that now draw on such a face: a block and a tab turned on an extrusion's
end, a post turned on a revolution's): all passed, every mutant caught.
Generator digests on seeds 0-149, old against new: only those three
differ, and the impossible parts 31, 34, 44 and 124.

**And a leaning block hollowed (revision 16; step 5.5's last part).** A
shell of a leaning block was refused: its hollow as with it upright would
have run down past the face it leans on. Now it is hollowed as it stands
upright, its floor raised by as much as that face rises under the hollow's
far side along its lean (its half size along its lean less its wall there,
times tan(`tilt`)), then leaned with it (shell.md): its floor is its
thickness where it is thinnest, measured along its axis. **The solver**
(`_leaning_hollow`) and **the judge** (`_hollow` with the face's axes)
make the hollow on the raised box and lean every face with it, its far face
and its sides over their walls, its inside faces too, the material under
its inside floor its own back along its axis to the face it leans on (a
`Slant`, as its far face had; a cut right through it there is said, as
there). **The oracle** hollows it by the hollow's box as it stands upright
(its walls' half-spaces, `wall_bands`), and **the planner** makes the
hollow's box upright and leans it with the body's motion, as for a turned
block: neither needed a change. **The generator** hollows a leaning block
it has just stood on a face now and then, from the stream it hollows
standing blocks with (`Block._hollow_leaning`): its hollow upright, raised
so and leaned, its far face and sides over their walls, a cut through one
coming out inside, its inside faces as a leaning item's sides and its
floor as its far face. A leaning cylinder, and a block turned and
leaning, are still said. Tests: `tests/test_v2_plan_leanhollow.py` (open,
sealed and with a thicker floor; a hole into its floor as deep as the
material there, deeper asked about, right through said; holes through an
inside wall, a side and its sealed far face; a boss on its floor: where
every program puts them, built and judged, a lean half a degree more
caught, the second kernel agreeing; the generator's own shape, built and
graded). The exit harness's per-seed proof on 914 and 1162 (the two of
the first 1,500 seeds that hollow a leaning block: a block standing on its
inside wall and a hole in its side; holes through two of its inside walls):
both passed, every mutant caught. Generator digests on seeds 0-149, old
against new: only the impossible part 41 differs.

**And a hollow's rim (revision 16, with item 3: any face hosts).** A face
a shell leaves open was closed: nothing went on a hollow's rim, the top of
an open box's walls or of a cup's. It now keeps its rim (shell.md, "The
rim"): a cylinder's open end a ring, its outer radius the cylinder's and
its inner the hollow's; a block's open face a frame round the hollow's
mouth, `thickness` in from its edges, where the four walls round it are
there (a turned or leaning body's rim takes nothing yet). Under it is the
wall all the way down and, standing on a face, what
is under it there. **The solver** and **the judge** ask each kind for the
rim of an open face (`SolveKind.rim`, `PlaceKind.rim`) and keep it where
they closed the face: a ring as a tube's end is; a frame as a profile face
with the mouth a second outline in it, run the other way round
(`Shape.reversed`), an outline on it lying wholly on its material with no
edge of the face within it (`shape_on_face`; the judge's `Outline.within`);
the solver gives a hollowed body's far face its host's material where it is
left open (`_left_open`). **The generator** keeps a hollowed first
cylinder's open end as a ring (`_hollow_cylinder`), a cut through it coming
out on its other end where that is a face; it draws nothing on a block's
rim yet. Tests: `tests/test_v2_plan_rim.py` (on a cup's rim a blind hole,
one right through the wall and out of its foot, a circle of them, a boss; a
cylinder standing on the plate, a hole into its wall and the plate; on an
open box's rim a blind hole and one right through a wall into the plate;
deeper asked about, into the mouth said: where every program puts them,
built and judged, the second kernel agreeing; the generator's own shape,
built and graded). The exit harness's per-seed proof on 86 (the one of the
first 150 whose draw changed: a cylinder hollowed open at both ends, its
rims now faces of the part): passed, its mutant caught. Generator digests
on seeds 0-149, old against new: only 86 differs, and the impossible parts
58 and 63.

**And the generator draws on a box's rim (revision 16).** A hollowed first
block's open face, where nothing rounds its edges, stays a face of the
generator's part too: a `frame`, its mouth the hollow's (`_Flat.mouth`),
the wall under it all the way down, a cut right through coming out of its
far face where that is closed. What lies on it keeps the gap clear of its
mouth as of its outer edges (`_Flat.holds`); what is drawn there is sized
from the walls' thickness and placed at the middle of one of them. Drawn
from a stream of its own (`_onto_rim`, "forge-eval box rims", 0.5: a hole,
a pocket, a slot or what stands; not in the main loop's hosts, nor among
the decorations'), so a seed with no open box draws as it did. Tests:
`tests/test_v2_plan_rim.py` (its rim a frame; nothing reaching into its
mouth drawn; a blind hole, one right through, a boss: the generator's own
shape, built and graded). The exit harness's per-seed proof on 41, 58, 64, 107,
120 and 121 (the first 150's draws it changed: things on the rim of a box
open at its top, on a side, or at both ends; and 120, a cut up to the
plane of an open bottom's rim): each passed, its mutant caught. Generator
digests on seeds 0-149, old against new: only those differ.

**A keyway: a slot round a side (revision 16, with item 3b).** Round a
side Forge cut round holes only. A slot now goes into a rod's, a boss's or
a tube's side from outside too (slot.md, "Round a side"): along the side's
axis, its outline on the plane touching the side along the line through
its point, square to that plane to its depth from it, or right through (a
tube's wall into its bore; a solid rod across it, a slotted rod); at any
angle, a circle of them too. **The solver** sizes it round the side by its
width and along it by its length, and the material under it by its width
(into a solid rod the far side comes first along its long edges); it says
what isn't yet (one running round the side, from inside a bore, on a tab's
end or round what stands on a turned item's face, through the next face
or everything), and asks about one right through a tube's wall as wide as
its bore or wider (one wall only, or across through both: the generator
keeps it narrower). **The judge** places it the same way (`_round_slot`), and
**the oracle** makes it a prism of its outline square to that plane.
**The check compiler** holds its width between its walls, its length
between its ends, its depth to its floor from the side's fitted axis, its
angle round the side by the middle of its walls, its place along the axis
by its ends, and a circle's count by a wall of each. **The planner** makes
it upright, as at the quarter turn round the side at or below it, on the
plane touching the side there, then turns it with the side about its axis
by the rest; carried first (5.2): its definition's tool touches the side
along a line, and past its mouth, and past the far side of a solid rod,
every point of the carry is beyond a plane touching the side. **The
generator** draws one from a stream of its own (`_onto_keyway`,
"forge-eval keyways", 0.15: blind or right through, now and then a circle
of short ones), its truth a prism as the oracle's; a cut's end it may be
carried past into air is no longer taken for a wall a rod touches along a
line (`_walls_crossed`). Tests: `tests/test_v2_plan_keyway.py` (where each
goes; deeper asked about, and right through as wide as the bore; every
program's layout agrees; round or square
ended, at 30 degrees, a circle of four, right through a tube's wall and a
solid rod: built and judged, every check held; one 0.5 mm shallower or
turned 5 degrees caught; the second kernel agreeing; what isn't yet said;
the generator's own shape, built and graded). The exit harness's per-seed
proof on the 18 of the first 150 whose draws changed (11, 21, 24, 26, 67,
68, 77, 78, 82, 84, 86, 88, 94, 95, 106, 140, 144, 147: keyways in rods,
tubes and bosses, blind, right through, a circle of them) and on 2356
drawn again: each passed, its mutant caught (67's and 77's made the same
shape). Generator digests on seeds 0-149, old against new: those 18
differ, and 17 impossible parts.

**A hexagonal pocket: a nut trap (revision 16, schema 1.9).** A pocket was
a rectangle or a circle. It may now be a regular hexagon (pocket.md):
`"shape": "hexagon"`, `across_flats` between each two opposite sides, two
of its corners on the face's first axis; placed by its centre or its edge
(a corner along the first axis, a flat along the second), turned in the
face by `place.turn` as a rectangle is, in a pattern as any pocket; its
floor a face of its own, the hexagon. A choice's option may now arrive in a
later minor version (`FieldSpec.since`): below 1.9 a hexagon is a fault.
**The solver** places it by its own outline (`SolveKind.shape`, which
`turned_outline` turns where it is turned): fitted to its face, held apart,
its depth held, its floor a profile face, as a turned rectangle is; its
parts are the box round it. **The judge** makes it an outline of six
straight sides, **the oracle** a convex polygon's prism. **The check
compiler** holds its size across its flats between each of its three pairs
of opposite sides, its place along its second axis by the middle of its
two flats there and along its first by the middle of its two corners
there, each where two fitted walls meet (a new reference,
`kinds.position.Corner`: the point both planes' fitted places give, along a
way in the plane of their normals), a pattern's count by a flat of each;
turned, its place is held by the face accounting, as any turned item's.
**The planner** draws its outline as a profile of lines (as a turned
rectangle's). **The comparison** reads it as a hexagonal cut, its box and
its size across its flats. **The generator** cuts one into a flat face now
and then from a stream of its own (`_onto_nut_trap`, "forge-eval nut
traps", 0.04 at each item: blind or right through, a pattern of them, turned
now and then), keeping clear by the box round it (`DrawKind.corners`), its
truth its outline pushed (`Pushed`), its side checked built, its rims
rounded or bevelled along each side, its sharp corners zones, a rod
touching one of its walls along a line refused as a box's is; its draft
says 1.9. Tests: `tests/test_v2_plan_hexagon.py` (its outline, placed by a
corner and a flat; off its face asked; below 1.9 a fault; every program's
layout agrees; blind, turned, right through, a row, near two edges, its
rim rounded or bevelled, its floor's edge rounded: built and judged, every
check held; one moved 0.3 mm either way, turned 5 degrees or 0.2 mm
smaller caught; the second kernel agreeing; the words, the views and the
comparison; the generator's own shape, built and graded). Generator
digests on seeds 0-149, old against new: 23 drawn otherwise, 25 impossible
parts.

**And a pocket of its own outline (revision 16, schema 1.9).** A pocket may
also be `"shape": "profile"`, its `profile` an outline of lines and arcs as
an extrusion's (pocket.md): along the face's axes from the point `place`
puts it at, which may lie off it (a D-shaped hole for a shaft's flat, a
window of any outline); placed, turned and patterned as the hexagon is, by
its own outline (`SolveKind.shape`), its floor a profile face about the
middle of the box round it, turned with it. **The judge** reads its
outline as an extrusion's (`section_of`), its floor centred where that box
is (and, turned, where its own box is turned to). **The oracle** makes it
its convex pieces, each pushed from its mouth to its depth, and its bulges,
as an extrusion's outline is made. **The check compiler** holds its depth
(to its floor over the box round its outline, or right through, open round
a point well within it); its outline and its place, as an extrusion's are,
by face accounting; a pattern's count by a wall of each. Its edges aren't
rounded or bevelled yet: said ("unable"). **The generator** cuts one now and
then from a stream of its own (`_onto_outlined_pocket`, "forge-eval outlined
pockets", 0.03 at each item: an L, a T, a stadium or a plate's corner, sized
from the face, blind or right through, now and then a pattern of them), its
truth its outline pushed, its side checked built (points past it, round its
arcs too), its straight walls kept from a rod touching them along a line.
Tests: `tests/test_v2_plan_outlined.py`.

**And a hole through the next face from a turned item's face keeps its way
(revision 16).** The exit pair on 77fa304 found generated part 2356: a hole
through the next face from the side of a tab turned 120 degrees, and a
revolution standing after it on the body's end, which the solver found in
its way (behind its mouth within its depth, and over it along the face's
axes, by its box) and asked about. The generator kept a way for such a cut
only from a face of the part's axes; it now keeps one from a turned item's
face too, as the solver reads it (`_Part.turned_ways`). Kept in
`REFUSED`. **And the judge's own depth through the next face from a curved
face** (`_next_round`, where the spec has none yet: the reference parts'
test) asked 16 points round the hole's rim; out of a face at a slant the
point out last lies between two of them, and on generated part 4599 (a
dome's flat face, 16.5 degrees off square) it came 4 micrometres short,
its mouth 13 off where the part leaves the face, past the accounting's
tolerance. It asks 128 now.

**And a pattern's insets on such a side (revision 16).** The exit pair on
53f3a9f found generated part 1911: four holes at the corners of a post's
flat side, the post standing round a tube. The check compiler measured
their inset from the side's edge where it meets the post's foot, which runs
on down to where the foot follows the tube's curve: no edge of the side's
own there, and no built face where the check looked. A corners or ends
pattern's inset from that edge is now held by face accounting, as a
position from it already was (`_foot_edge`). Kept in `REGRESSIONS`.

**And what the exit pair on 6229409 found (revision 16).** Of 4,999
generated parts, 47 new ones failed, each of them with a hexagon or a
pocket of its own outline in it, every one the generator's own model of
the part or the solver's reading, never what was built or judged. A
turned hexagon placed by its edge: the generator measured it by the box
round its rectangle turned, the solver by the hexagon turned (43 of them);
the generator now turns the hexagon's own corners (`_turned_half`). A
pocket of its own outline: what it covers was taken about its point in the
generator's checks of the dome over it, where it comes out and what it
leaves (generated parts 2451, 3295); the generator now draws such an
outline about the middle of the box round it, so it covers its footprint
about its point as every other cut does, and those checks take what a copy
covers. A leaning counterbored hole's way out (2345): the generator kept
what stands on the far face clear of its bore, the solver of its widest
circle, as place.md has it; the generator now keeps it clear of that too.
And the solver read the foot of an extrusion or a revolution standing
beside a pocket of its own outline as nothing, wholly within it, and asked
whether it was held up (2279); a profiled item's foot is now its outline
there.

**And the flat sides of what stands round a side (revision 16, with item
3b).** What stood round a rod's side took things only on its far face. Its
flat sides now do too (place.md, "On a round side"): its box's, from its
point out, as its height is measured, so they lie wholly clear of the side
where its foot follows the curve below them; each has its size across it
under it, a cut right through coming out on the side across (a lug's cross
hole). **The solver** (`_round_footed`) and **the judge** close only its
other faces (a boss's round side). **The generator** keeps a post's flat
sides round a rod (`_Flat.footed`), oriented as it is turned, and cuts
square into one now and then from a stream of its own
(`_onto_footed_side`, "forge-eval footed sides", 0.5: blind or right
through, not yet through the next face or everything, which OpenCascade
didn't cut cleanly in its first draws). Tests:
`tests/test_v2_plan_roundsides.py` (holes across a post and along the rod
through it, at 0, 30 and 200 degrees, blind and right through, one through
a tab's broad face: where every program puts them, built and judged, the
second kernel agreeing; a boss's round side said; the generator's own
shape, built and graded). The exit harness's per-seed proof on 25, 72 and
77 (the first 150's draws it changed): each passed, its mutant caught (77
first graded wrong: the generator had a side's up axis signed the wrong
way, fixed). Generator digests on seeds 0-149, old against new: 25, 72
and 77 differ, and the impossible parts 13, 14, 19, 20, 33, 57 and 122.

**What the exit pair on 5e162e1 found, fixed (revision 16).** The exit
pair on 5e162e1 against main at 25418c6 (5,000 seeds) found about twenty
parts held, graded wrong, unable or in error on both sides alike: brought
in with 2b's third step and the seams (b_uv23, b_uv24), whose own exit
pairs had been cancelled for later ones. Three kinds fixed here. **A blind
hole into a narrow cone's side** (658, 948, 1549, 2446, 3935, 4460, 4524):
its depth was checked between the plane at its mouth and its floor, and
round a cone a few millimetres across the side falls away from that plane
too fast for the part to show it there; **the check compiler** now
measures the floor from the cone's fitted axis where the hole's own axis
meets it (`_floor`: the hole runs square to the side, in the plane through
the cone's axis), less how far its mouth is from there, as round a rod's
side. **A hole through the next face of a ball coming out of a dome's flat
face** (816, 1202, 4163): **the generator** didn't take the face where it
came out, so a boss stood there after, and its foot's carry into the dome
filled the hole's end in its own shape and not in the built one; it now
takes every flat face such a hole crosses, as one through everything did
(`_taken_where_it_crosses`). **One coming out at a glancing slant** (2372:
out of a dome's flat face 80 degrees from square, the preview and the
judge 0.3 mm apart, a twentieth of a millimetre of where the face is made
amplified six times): **the generator** draws one only where a mouth a
tenth of a millimetre wider is out all across within a quarter of a
millimetre more. **One through the next face of a ball standing on a
face, going on into what it stands on or past it into another item**
(2157, 2515, 3614, 4059, 4237, 4398: OpenCascade left a shell open, or the
faces built weren't the spec's, where it came out at a joint or a corner):
**the generator** draws one only where it comes out of the ball itself,
into the air beyond it. Each part, drawn again, passes the exit harness
with its mutant caught (2442 and 154 too, drawn again by these). **Two
holes OpenCascade refused every way** (4599, a hole through the next face
of a dome, out of its flat face at its middle; 2231, one from the far face
of a post standing round a rod's side, out into another hole's bore): its
subtract warned of each, flush and carried alike, where a tenth of a
millimetre's offset or half a degree's latitude built: where the tools'
seams fell. **The planner** now offers a hole one more construction, last
(V2-stage4.md, 5.7): its definition's with each cylinder and cone turned a
quarter turn about its own axis, the same points; both build so (2231
with the hole it comes out into made by its definition), graded clean,
kept as regressions (and, with what follows, carried past their
ends, they build first). **And a hole's end touching a face at a
point** (4944: through the next face from a cone's side, out of a
flange's underside 42 degrees from square): with no air past its end
shown by the boxes it wasn't carried there, and at the exact depth (the
preview's, which the underside's plane gives to a tenth of a micrometre)
OpenCascade left a face across the hole's end without a flag, however it
was made (the judge's face accounting and topology held it; the
generator's own shape, its rim asked every half degree, stops 7
micrometres short and built). **The preview** now asks for 0.1 mm of air
past where a cut through the next face first comes out, under all its
mouth, or finds no depth; **the planner** carries such a cut's far end
into it on that showing, carried first (V2-stage4.md, 5.2); **the
generator** draws one only where its own shape has that air. Kept as a
regression; it builds, graded clean.

**What the exit pairs found, fixed (revision 16).** The exit pair on main
with the fp fix (lean-1b2 against it, 5,000 seeds) passed 4,975 of its new
parts; 2b's first step's pair against that main kept those and held two
more. Each is fixed where it was, and the plans that build quickly kept
(`tests/v2_regressions.py`):

- **A leaning item's roundings, in the truth** (3640, 1038, 3551, 1340,
  3950; graded wrong). Each long edge's round began square to the lean
  where the edge meets the face, not at the face's plane, keeping a sliver
  of the corner on one side and taking the face's material on the other; a
  far rim that dips into the face was rounded under it too. The built
  rounds run down to the plane and stop there, as edges.md says. The truth
  now keeps each such round on the face's open side (`Kept`, which holds a
  rounding as it holds the leaning item; the exact and mesh models carry a
  kept rounding's own ends, and trim a rounded loop at the plane), and the
  generator draws no long edge that rises less than twice its round and
  the gap from the face (3344's stayed in the face, and the generator
  failed on it).
- **A leaning box's long edges, in the planner** (596; an error). The
  planner offered to round them early on the box's tool, or as the regions
  round its box; neither is made for a leaning item, and its tool refused
  early with a PlanError. Neither is offered now: they are rounded on the
  part.
- **A side pressed against what is past its face's edge, in the
  generator** (2274; graded wrong). A block on a standing block's side,
  flush with that block's foot, lay against the drum the block stood on; a
  slot cut into that side hid in the part, and its mouth, carried on into
  what the truth took for air, cut the drum in the exact model. Such a side
  is no face of the part now, nor the face it lies against there
  (`_pressed_sides`), as inside a hollow it already wasn't.
- **Letters whose ink lies off their point, in the solver** (2361; an
  error). Asked whether an outline fits anywhere on a face, the solver
  measured it from its point both ways: a cedilla and a stop, their ink
  all below the middle of their line's box, were taken as twice as tall
  as they are. It is measured with its box centred now (`centred`).
- **A cut through everything past a thin wall, in the judge** (127, 4217;
  held). A cut's side is looked for from a margin as wide as its band past
  its mouth; through everything from a floor a millimetre thick, that is
  past the floor, where the cut runs through the hollow and has no side.
  Where a cut's end doesn't follow the material under its face (through
  everything, up to a face), its side is measured as far as that material
  surely goes (`Copy.wall`, the least under its mouth).

The rest were OpenCascade refusing every way to make a part (15, "unable",
the same in both): a ball's or a cone's seam (3.4, "A ball's and a cone's
seam kept clear"); and one mutant it wouldn't build (2629). Tests: `tests/test_v2_plan_build_generated.py` (the
kept plans built, judged and graded), `tests/test_v2_eval_truth.py` (the
refused plans refused), `tests/test_v2_plan_turnedges.py` (only on the
part), `tests/test_v2_plan_throughall.py` (a ring of round pockets through
a floor 1 mm thick and on past a boss beside them).

**What the next exit pair found, fixed (revision 16).** The exit pair on
those fixes (09a3be0 against main, 5,000 seeds) passed 4,981; the 15
OpenCascade refused were the seams above, and three more were the
generator's, each a part Forge rightly wouldn't make as drawn. Each is
refused now (`tests/v2_regressions.py`'s `REFUSED`):

- **A leaning item's foot across a cut's way** (2009; an error). A post
  leaning 48.5 degrees under a block's floor, made after a hole through the
  next face, has its foot carried back into the block across the hole's
  way; the generator measured the post as it stands out of its face, and
  the solver asked whether the post should be cut through too. A leaning
  copy's way is all of its box now, its foot back into the face too
  (`_out_of_its_face`).
- **Copies coming out at different depths** (3633; held). Round pockets
  through the next face at the corners of a hollow box's side: two over
  its thick end came out of its far side, two over its hollow into it. The
  preview records one depth for every copy and says so where they differ;
  the generator asks the same now (`_Part.outs`).
- **Out where something stands** (3877; graded wrong). A slot through the
  next face came out of an extrusion's end under a corner of a turned rib,
  which the points the generator asks along it missed: the shape says it
  comes out of the rib's top. Nothing a cut through everything or through
  the next face comes out through may stand on, or be cut into, the face
  there now (`_through_everything`).

**A hollow cone (revision 17).** Blind set 1 (V2-stage4.md, 14.6) refused
a cup wider at its rim: Forge hollowed blocks, cylinders and balls only. A
shell now hollows a cone with a flat top (shell.md, "cone"): its hollow a
cone of its own, its side wall `thickness` square to its side, so the
hollow's radius at a height is the cone's less the thickness times the
side's slant over its length; its ends' walls in from its ends, none where
open, `floor` opposite an opening. **The solver** (`Cone.hollow`) and
**the judge** keep its ends' walls under its end faces, close its side and
an open end's rim to what would stand there (they take nothing yet), and
refuse a rounding or a chamfer of its edges and a cone that comes to a
point (face accounting can't yet tell either side of the point its hollow
would come to; a solid cone's point it can). **The oracle** takes the
hollow as the body less its bands: outside the hollow's cone, run on a
millimetre past each open end, and past each closed end's wall. **The
planner** cuts a cone of its own and names its inside faces. **The check
compiler** measures its length from an open end's plane, and its side wall
square to its side (`wall._cones`: each built point's distance in from the
outside's fitted cone along its slant, then as a round wall), through a
hook a hollowed body answers (`CompileKind.hollow_side`). Tests:
`tests/test_v2_plan_hollow_cone.py` (a cup wider or narrower at its rim,
a funnel, sealed, upside down; every program's layout agreeing; each built,
every face accounted for and every check passing, its volume within the
oracle's; eight drawn at random; walls 0.3 mm thicker or thinner and a floor
0.3 mm off caught by face accounting and by their own checks; the second
kernel agreeing). Sixty more drawn at random, outside the suite: each built
and judged so.

**Hollow walls (revision 18).** Drawing hollowed cones at random found
what the hand-drawn tests hadn't. The solver kept a hollowed cone's closed
end's material the solid cone's (its length, falling off past its smaller
end's radius), so a blind hole 10 mm deep in a cup's 3 mm floor was
accepted and built as a hole into the cup; it now keeps the wall
(`cone.walled`: the wall's thickness, and the cone's own where that is
less, near its larger end's rim), and a hollowed dome's floor no more than
the dome over it near its rim (`Dome.cap`). And a cut right through a
hollowed body's wall whose mouth ran past the hollow's edge (a drain hole
half under a planter's side wall, a hole in a tray's side half beside its
floor, a hole round a hollowed cylinder's side beside its floor) was built
through the wall's thickness and passed: there it ended in the wall. It is
now asked about (`placement._check_into_hollows`, frame.md): on a block's
face, a cylinder's end or side, a cone's end, a dome's floor, each against
the hollow's section behind the wall (`Layout.insides` for a cone's and a
dome's, whose inside takes nothing yet). And one that comes out on the
wall's other face under what stands there (a drain hole under a boss on a
pot's inside floor, or from inside under a foot below) is asked about as
through a solid plate under a boss (`_check_exits`): it was built ending in
what stood there. Two roundings of a hollowed body were accepted and
then failed to build: a rim rounded right over (each of its two roundings
half its wall, meeting in its middle: OpenCascade can't make them meet),
and a floor's edge rounded where the floor is thicker or thinner than the
walls (the planner has no construction for the hollow there). Each is said
at the spec now (`checks._common`, `solve._common.uneven_roundings`), before
the person confirms it. And what stands on, or is cut into, a face either
side of an edge a later rounding or bevel takes (four holes 3 mm in from
the edges of a plate whose top edges are rounded 2 mm) was accepted: the
part failed to build, or was built and failed its rounding's checks. It is
asked about now (`checks._common.reached_into`): a block's faces, their
corners where edges square to them are rounded, a cylinder's and a cone's
ends and sides (a cone's round reaching further back at its wider end,
less at its narrower); the generator already kept everything clear of a
rounding's band. An M8 stud whose thread came before its ends' chamfer in
the spec was accepted and not built (the chamfer, made after, would bevel
the thread's own end): the writer is told to list the chamfer first, a
thread being cut into a bevelled end (`checks._common.after_thread`; the
guide says so too, version 29). And four bosses in a box's inside corners,
each just touching the two walls, were built touching them along lines and
failed face accounting: asked about now (`placement._against_a_wall`).
A slot the whole length of a tube's side (a cable clip split into a C) was
built and failed its checks (its ends on the tube's: no end walls to
find): a cut just reaching a round side's end is asked about, as one
touching a flat face's edge was. A block's top edges rounded bigger than its
rounded corners (the judge couldn't make it), round corners an earlier
bevel cut (built, failing its checks), or edges another rounding had
already rounded (not built): each said at the spec now
(`checks._common.earlier_roundings`). **The
generator** draws a cone as
the first body (one seed in twenty: narrower or wider at its top, or to a
point; its ends take what an end takes, its side what a cone's side takes),
hollowed half the time where its top is flat (open at an end, both or
none), a cut right through a closed end coming out on the hollow's section
there, which takes nothing else; and a hollowed dome's floor no more than
the dome near its rim. Tests: `tests/test_v2_spec_hollow_walls.py`.

**Beyond the generator's reach (revision 19).** Copies round a round side
may go in a row along its axis too (place.md, "On a round side": a drip
line along a tube), drawn now and then by the generator. The exit pair on
a5763b8 found generated part 4468 graded wrong: a pocket right through a
post standing on a cone's base, the cone narrower at its top, was cut by the
generator only as deep as the least material under the whole post, by
Forge, rightly, on out of the cone's top; the generator now keeps cuts right
through off what stands on a flared cone's end past its smaller end's radius
(`generator._exit_over`). And every draft the spec tests accept (some two
hundred, many of shapes the generator never draws) was built and judged as
`forge build` does. What was accepted and then held is said at the spec, or
judged, now:

- A set screw's hole into a collar's wall as deep as the wall (two corpus
  drafts): its flat floor touched the bore along its middle, the part's
  surface pinched there. A blind cut exactly as deep as the least material
  under its mouth, where the far side falls away under the rest of it (a
  bore, a rod's far side, a ball's, a slanting hollow wall, a leaning cut's
  low edge), is asked about, as one deeper is (`placement._check_depth`).
  As deep as a flat far side it comes out across it, as a through cut does.
- A rebate along a plate's edge, a groove right across a bar, a notch in a
  corner: accepted (a straight side along the edge only opens the cut),
  built, and held for want of a wall to measure the cut's size and place
  from. Where a cut's side lies along the edge of its rectangular face and
  has no material behind it anywhere, the check compiler measures from the
  face beside the cut in its plane, wherever it is built
  (`compiler.cut_wall`). Only there: elsewhere what is behind a wall may be
  another cut's air (generated parts 1132 and 1207, held when any wall
  with nothing behind it was taken for open).
- A cut right across a bar's end and through it takes the end away, the bar
  only shorter and its length nowhere on the part: asked about now
  (`placement._check_severs`).
- A round end meeting the face's edge just where a straight side along it
  ends (a round-ended slot along the edge, a rebate's rounded corners)
  leaves a knife edge: built, and held there. Asked about now
  (`geometry.touches_edge`).
- Edges rounded or bevelled round corners an earlier bevel cut, refused at
  revision 18, are made and judged: the short stretches round each corner's
  bevel lying wholly within the zones at their ends, where the judge's shape
  isn't known exactly, are no longer measured for nothing
  (`compiler._still_on`), and such a rounding is less than 1.707 times the
  corners' bevel, leaving some of it to run along (OpenCascade made none
  bigger: `checks._common.earlier_roundings`).
- A hole just touching where a rod's rounded rim starts: not built. A
  round's band, touched, is reached into (`checks._common.reached_into`);
  a bevel's isn't (it is made).
- A stud bevelled at both ends and threaded all along: its thread stops in
  the foot's bevel, short of its end; its length is held to that.
- A knob's bore up through its neck into the knob standing on the neck:
  asked as too deep, which the person can't settle. The writer is told to
  make the knob first and the neck standing on it (frame.md; the guide,
  version 31), the bore then going on into the knob
  (`placement._standing_beyond`, which leaves a face placed in its own
  axes, u and v, alone: generated parts 5143 and 7889 stopped there).
- Generated parts 3063 and 3703 (the spec checks over 5,000 generated
  drafts, which found these three alone): a post by a block's side's
  corner, below its top edges' bevel, was asked about as within it. The round or bevel of the edge square to
  the side at its corner was put at the corner of what the side's own band
  left, not of the side; it lies within that band, and is left out
  (`checks._common._rounded_face`).
- The practice set's open box with a round post in each inside corner,
  each just touching both walls: asked how far clear of them (it would
  meet them along lines). The writer is told what stands in a hollow
  stands clear of its walls or flat against them: a square post flush with
  both walls in a corner joins them, as a screw post set into the corner
  is (built and verified), a round one a little clear of them (the guide,
  version 32).
- Generated part 1528: lettering reading "PC" was taken for a material
  the spec didn't record; the letters to be engraved or embossed are the
  lettering's words, whatever they spell (`checks._check_requirements`).
- Generated part 2759 took its exit pair's runner down twice: a cone 50 mm
  across to a point, ten things standing on its side. Each trims its tool
  to the side by the cone's complement, whose flipped side lay whole on the
  side ten times over, every cell of each beside another surface: the
  judge's coverage split them all to its finest (out of memory; fourteen
  other cones took 3.5 to 14.5 GB and up to 13 minutes). A complement's
  pieces keep to their step's box (`shapes.Flipped`): 2759 is judged in
  30 s and 0.6 GB. Each exit-harness worker is held to 3.5 GB on the
  runners now, a part needing more recorded as running out, not its
  shard's every seed lost.
- The spec checks over seeds 5,000 to 9,999 (the exit pair runs 0 to
  4,999) found the generator drawing what the solver doesn't take: a hole
  in the far face of a block leaning on a turned block's side (5332; such
  an item's faces take nothing yet), a ball whose sunk half fills the way
  of a pocket through the next face made before it (5469; the generator
  counted only its half out of the face); and the solver asking about what
  it should take: a square-ended slot through a hollow cylinder's wall,
  its corners' reach taken for how far it runs along the axis (6642), and
  two blind holes on opposite sides of a boss taken to overlap where their
  floors are nearer than their width (7380), which heading towards each
  other they don't: compared as the strips they sweep across the axis
  (`placement._check_round_overlaps`). Tests:
  `tests/test_v2_eval_held_out_drafts.py`.
- Generated part 1570: the second kernel missed a slim boss's base on a
  cone's side, the boss's foot 0.04 mm under the side and trimmed to it. A
  face a step lost is taken for kept only within the exact kernel's own
  tolerance (`agreement._gone_inside`).
- Generated part 670: an L-shaped pocket right through a post, its legs
  0.28 mm wide, on a part 119 mm across. No point of its tool's end faces
  lay twice the view's reach (0.12 mm) clear of their rims, so the
  agreement couldn't show the step that cut it lost them rightly. That
  step's part is held to the exact kernel's own tolerance, so points a few
  times that clear of the rim are taken where none lie farther
  (`agreement._gone_inside`).
- Generated part 3610 read back from STEP: where a boss's rim touches a
  block's edge, the reader cut a loop 5.5e-9 mm long into the edge, held to
  1.5e-7 mm. The rim and the boss's side passing through it were counted
  as three places the surface meets itself. An edge no longer than it is
  held to is a point, and what meets there meets at it. A meeting anywhere
  else is still counted (`view._self_intersections`).
- Generated part 1880's STL and 3MF: a hole through everything behind it
  grazes a tube's side under a dome, the wall between thinning to an edge
  round the window it cuts. Face accounting missed 21 built points along
  that edge, each 0.002 mm from it: the witness looks for the spec's
  surface where the hole and the side meet, and projecting onto each in
  turn closes the gap each round only by the square of the cosine of the
  angle between them. Two hundred rounds left it far from both, or, at the
  window's nearly tangent tips, a few billionths of a millimetre off one,
  in the air. Where two pieces meet loosely or not at all, the witness also
  tries Newton's steps to where their tangent planes meet
  (`oracle._meet_steeply`), which only adds points it may find. From a
  point on one piece they go first to the other (generated part 5035, from
  the exit harness on seeds 5,000 on: a hole leaning 5.5 degrees cuts a long
  window in a through pocket's floor; the exact kernel put the window's tip
  1e-8 mm inside the hole, and the built point there on the floor, judged
  on the B-rep, found the spec's tip only so). The truths' meshes of 1880
  and 5035 stray there past what they say they are within, as a mesh
  boolean does where surfaces meet at a small angle: their reference-part
  tests are left out (`test_v2_eval_truth.STRAYING_MESHES`), their B-reps
  judged and graded instead.
- Generated part 5162 (held, seeds 5,000 on): round pockets 4.1 mm deep up
  into a plate 5.1 mm thick, a pocket down from its top 4.1 mm deep over
  them, so each one's wall is left only 0.99 mm of its depth. Its size, to
  within a little, was measured; its pattern's place, to within 1.46 mm,
  took its windows from 1.03 mm in, past the wall, and found no round
  surface. Where a window short of a round surface's or a cone's ends
  finds no built points, it is taken again over the longest stretch the
  spec has on the part's surface (`kinds.surfaces._kept_stretch`): only
  where it finds none, so nothing measured before changes, and a copy
  missing from the part is still missing.
- Generated parts 2780 and 2960's impossible parts (the exit pair on
  8fba41c): a hole made 1 mm deeper than its body, into a post standing on
  its floor under it, was told as the writer's to restructure (make the
  post first and stand the body on it: the guide, version 31), not turned
  back as impossible, since it isn't. The generator makes a cut too deep
  only where nothing is on the face it would come out on, under where it
  would (`generator._deep_is_impossible`).
- Generated part 5468 (unable, seeds 5,000 on): two holes 10.9 mm across
  through everything from a dome's surface, through its middle and out of
  its flat face round a boss 6.2 mm across standing there, cut the boss off
  the part. The generator's own shape was two solids, and every way to
  build it was too. On a flat face the generator never brings a cut
  through everything out where something is; from a curved face it does
  now too (`generator._everything_round`, the plan kept in
  `tests/v2_regressions.REFUSED`). Such a part is now a CAN'T, before it
  is built and when it is (revision 20).
- The exit pair on seeds 5,000 to 9,999 (f5cf6f5) found five more, each
  now fixed and kept as a regression:
  - 7920 read back from STEP: a fresh probe 0.1 mm off an M6 thread's
    crest, its nearest point on the crest's edge, was put inside by
    OpenCascade's classifier. On a part with a B-spline face, a point
    whose nearest point is on an edge is now on the side of the sum of its
    two faces' outward normals there, where that is clear
    (`view.BrepView._edge_way`; outside a convex edge, inside a concave
    one).
  - 5980 read back from STEP was refused as not the part written: its
    ball's face's optimal box, from the whole of its parameters'
    rectangle, reached 2.9 mm under the dome's base. A part's box is taken
    face by face, as a view's is (`measure.properties`).
  - 9126: the judge's placement stopped, asking whether a tube's ring of
    an end face lay over its host (a block turned on it). A ring is asked
    as its outer disc (`outlines.Outline.within`).
  - 6872, graded wrong: a boss leaning 60 degrees, its rounded top rim
    0.13 mm under its face on its low side. Its rounding, kept on the
    face's open side, ends against the face there, a zone in the truth as
    where roundings meet (`generator._dipping_rim_zones`).
  - 7270: a slot right through a rod's side had its angle measured from
    its walls' middle 0.76 mm out from the axis, which that middle runs
    through: inconclusive on its files, and blind to a turn on any view.
    Its walls are seen on the near side only, from its mouth to the axis
    (`compile.slot._near_wall`), and a slot turned 2 degrees is caught.
- And 8980, held: a hole through the next face from a dome's surface
  3 degrees from its pole, the dome standing on a block. The preview's
  optimal box of the dome's face missed its top along the hole by
  0.002 mm, found no material under the mouth, and left the hole's depth
  unfound; built only through the dome, the part was held where the spec
  took it on through the block. The preview measures each piece face by
  face, as a view does (`resolve._along`).
- 7920's truth, kept as a regression, put its mesh to the reference-part
  test: a thread's length, found by 64 lines cast down the rod, came out
  unmeasured, some line of each of the eight turns tried grazing an edge
  of the mesh's fine thread. The turn with the fewest that do is taken,
  those left out, where three in four are clear (`kinds.thread._length`).

Tests: `tests/test_v2_occ_agreement.py` (670), `tests/test_v2_occ_view.py`
(3610, 5035), `tests/test_v2_occ_export.py` and `tests/test_v2_checks_oracle.py`
(1880), `tests/test_v2_plan_build_generated.py` (1880, 5035, 5162),
`tests/test_v2_spec_touching.py`, `tests/test_v2_plan_open_sides.py`,
`tests/test_v2_spec_review4.py`, `tests/test_v2_spec_rounded_edges.py`,
`tests/test_v2_spec_placement.py`.

**A part that comes apart (revision 20).** A cut that takes a standing
item, or a piece of a body, off the part (5468: two holes through a dome's
middle and out round a boss on its flat face, cutting the boss off) was an
UNABLE: the spec's checks read each item on its face, not what all of them
leave, and the build refused every way to make the cut, the part two
solids after it, as it refuses OpenCascade's misreading (10517's plug kept
beside the part). Now it is told which:

- Where every way to make the refused item left the part in pieces, the
  part is built once more, all of its steps, and judged as any build is.
  Where it is more than one solid, a point well inside each piece is in
  the spec's material (its oracle), and the judge holds the pieces for
  nothing but their count (every check, every face accounted for on the
  spec's surfaces, the volume and fresh probes passed), the pieces are the
  spec's own shape: the part as drafted comes apart, a CAN'T, saying what
  cuts what off ("i1 would cut i0 off the part: as drafted it comes apart
  into 2 pieces, and a part is one piece"; `forge_occ.apart`). A piece
  where the spec has air (the misread plug) is not said, and the gap
  stands; so where it can't be told.
- `forge build` ends CAN'T so (`build._apart`), the build's refusal kept
  in the record.
- `forge spec` builds a spec with nothing left to settle once, before any
  code is shown or the draft is locked, and ends CAN'T on such a part
  (`spec._held_together`); a part that builds goes on to be confirmed.

And three faults of the corpus run, found replaying generated drafts
before the first paid one:

- `forge eval-corpus` locked a draft with a cut through the next face
  without the preview finding how deep it goes, and the lock refused it:
  the run stopped. It is resolved first, as `forge spec` resolves it.
- A cut through the next face the preview can't find was said and left,
  and the spec then couldn't be locked: `forge spec --auto` stopped with
  the lock's error. It is an UNABLE now (`spec.with_unresolved`), and
  OpenCascade refusing a step of finding it is said, not raised
  (`resolve.resolve_draft`).
- One brief's fault in Forge itself stopped the whole run, every brief
  after it left. It is that brief's error, its traceback in its folder's
  `error.json`, and the run goes on (`eval_corpus._faulted`); a build that
  ended CAN'T or UNABLE is reported with its why, not "every check passed".

Tests: `tests/test_v2_occ_apart.py`.

**2b's fourth step, planned (revision 21, 29 November 2026): a second
direction, the mid-plane, and where an item starts.** What is left of
item 2's protocol (4b plan, 2.2 item 2: "two directions with their own end
conditions, and start conditions (from a face, a vertex, an offset)", and
the symmetric end), and the rows V2-gaps.md gives this step. First the
rows, which change no schema (each is an end a draft can say today, which
Forge says it can't yet make there):

- **Up to a face from a curved face** (`placement._curved_end`): round a
  rod's side from outside, on a ball's or a dome's surface, on a cone's
  side, a cut goes up to the plane of a flat face square to its axis where
  it is, as from a flat face; each copy its own depth from its own point,
  a copy whose axis isn't square to the face asked about.
- **From inside a bore** (`placement._flat_end_only`): through everything,
  through the next face and up to a face, as from outside.
- **The preview's refusals said as what they are** (`resolve._first_out`,
  `_made_before`): a cut through the next face with no material under its
  mouth, or that never comes out, asked about or CAN'T as the solver says
  of a cut that does neither; what is made before it that doesn't place
  or build, that item's own ending, not the cut's.

**Up to a face from a curved face, as built (revision 21).** As planned,
for a hole. **The solver** works each copy's depth out from its own point
along its own way (`placement._up_to_from`, `_curved_up_to`), round a side
from outside, on a ball's or a dome's surface and on a cone's side, and
holds it as a blind one's (`_check_depth`'s `up_to`); a copy not square to
the face is asked about; a keyway, a hole into a tab's round end, and one
round what stands on a turned or leaning item's face are UNABLE, for now.
**The judge** works it out its own way (`place._up_to_at`), each copy's
span to it. **The planner** builds it from the solver's depth; its tool is
no longer carried past a floor that is in the material (`tools._comes_out`:
a hole down from a dome's top went 0.05 mm too deep, which the judge's face
accounting caught). **The generator** (stream "forge-eval up to round", 0.3
of blind holes round a side or at a ball's pole) squares a hole round a
side first, to the quarter turn nearest it, then cuts it up to a flat face
square to every copy and as far behind each, as deep as drawn (the offset
on the grid, the depth what is left); it reads each copy's depth from its
own faces again as it builds (`_curved_depths_hold`). A hole on a ball it
cuts so only where it is drawn at the pole: moved there, it crowded what
was round the pole, where OpenCascade's ball has its own, which the planner
turns the ball to keep clear of and couldn't (bc5e066's exit pairs: 2624
and 4338, a hole moved to a dome's top among bosses and posts round it,
cut, left the part in two pieces). A hole at a ball's pole has no angle
round it to move: its mutants don't.
Tests: `tests/test_v2_plan_upto_curved.py`.

**The preview's refusals, as built (revision 21).** A cut through the next
face with no material under its mouth is asked about ("where is it to
go?"), and one that never comes out of what is made before it is CAN'T
(`resolve._AskedError`, `forge_cli.spec.with_asked`): the draft's, not
Forge's gap, where both were UNABLE. What is made before it that doesn't
place is said by its own problem, which the report holds already, so the
UNABLE waits behind it (`with_unresolved`); what doesn't build is named.
Tests: `tests/test_v2_plan_throughnext.py` (`WhatThePreviewFindsWrong`).

**From inside a bore, as built (revision 21).** As planned, for a hole (a
keyway goes into a side from outside only, slot.md). **The solver** places
one out of a tube's bore or a hollowed cylinder's hollow as it places one
from outside (`placement._curved_end`, where `_flat_end_only` said UNABLE):
through everything from each copy's own point along its own way; up to a
face each copy from its own point (`_curved_up_to`), held as a blind hole
is, in the wall under its mouth, which is least at its rim across the
bore's axis. **The preview** carries its mouth from no farther out than
halfway to the axis (`resolve._comes_out`). **The judge** finds each depth
its own way (`place._round_hole`), its span from the axis. **The planner**
builds it from the axis to the solver's depth, as it did a hole through
the wall. **The generator** draws holes inside a tube's bore now and then
(stream "forge-eval bores", 0.2 of items where a tube is; it drew none
there before, blind or through): blind, out through the wall, through the
next face, through everything, or up to a face (at a quarter turn, as deep
as drawn). In the wall it keeps them apart from holes and what stands round
the side from outside as it keeps a hole through the wall from outside; its
own shape takes each from just inside the bore's air, past the curve of its
mouth, and what is made after it keeps clear of the bore's air its tool
runs through from the axis.
Tests: `tests/test_v2_plan_bore_ends.py`; `test_v2_plan_throughnext` (out
of a tube's bore through its wall).

**A body's second direction and mid-plane, designed (revision 22, 29
November 2026).** The first of the three minors (schema 1.14), as item 1
above has it, each choice made here:

- **One field, two forms.** `second` on a block, a post, a boss, a
  cylinder, a tube, a cone or an extrusion: a size, `{"value": 5, "unit":
  "mm", "from": ...}`, how far it goes on behind its foot along its axis,
  into the face and through what is under it, its section going on as it
  does in front of the face (a cone's side at its own slope); or `{"symmetric":
  true, "from": ...}`, its length half each way from the face, its own shape
  moved back along its axis by half its length. A body at its own place
  takes the symmetric form only, about its point (a size there would only
  move its point: the writer's to move it). The first body takes neither
  (it is where the part starts), nor a body round a side, on a ball or on
  a cone (a second direction is square to a flat face): faults. A cone
  whose side would meet its axis behind its foot is a fault too.
- **Not yet** (UNABLE, rows in V2-gaps.md, closed in 4b.1 with item 2's
  other directions): a leaning body's second direction, a hollowed one's,
  and anything standing on or cut into its sides or its far end behind
  the face (its sides run behind the face, through what is there, and
  where they are out of the part isn't told yet). Its far face in front
  takes things as any body's does, the material under it its own length
  and, where the host is deeper than its second direction, the host's.
- **Asked.** A second direction wholly within the material it stands in
  changes nothing: asked (where is it to come out?). Behind its foot, a
  cut made before it that it would fill, or whose way out under the face
  it would close, is asked about as at its own place (frame.md).
- **Each program its own way.** The solver reckons the body as standing
  that far behind the face, its length so much more, and its faces so;
  the judge places it so, holds its height from the face round its foot
  to its far face as now, and its second direction from that face to its
  far end behind where that end is out of the part (by face accounting
  where it is buried); the planner builds it from behind its foot; the
  generator draws, now and then from a stream of its own, a pin through a
  plate: a cylinder, a post or a boss standing on a block's face going on
  through it and out of its far face, or centred on it.

**A body's second direction and mid-plane, as built (revision 22).** As
designed. **The reader** reads `second` (`draft.Symmetric` for the
symmetric form), a fault below 1.14, not true or not more than 0; the wire
writes it back; the guide says it (GUIDE_VERSION 37); the words say "going
on 12 mm behind it" or "its length half each way from it"; a symmetric
form's "half" in the brief is its. **The solver** stands the body that far
behind its face, so much longer (`placement._second_of`, `_lengthened`: a
cone's base wider as its side goes on at its slope), its point kept on the
face; closes every face but its far one (`_behind_closed`), whose material
is its own length and, where the host is deeper, the host's past it
(`geometry.Over.behind`); keeps the box round what it goes on into behind
the face (`Layout.behind`), which a cut made before it there fills or
closes (`_check_filled`, as a body at its own place); asks where it goes on
wholly within material the same under all its foot (`_behind_shows`); and
says UNABLE where it leans, is turned in its face, is hollowed, rounded,
chamfered or threaded. A body at its own place, symmetric, is made from
half its length behind its point. **The judge** places it its own way
(`place._standing`, `_second_of`, `lengthened`), its far face's host
material past its own (`place.Over.behind`); the oracle builds it from its
far end behind (`items/oracle/protocol.py`); every leaf of it is held by
face accounting, as a body moved is (`compiler._moved`). **The planner**
builds it from behind its foot, so much longer (`tools.from_behind`), a
body's tool and a boss's or a post's alike. **The generator** draws a pin
through a plate now and then (stream "forge-eval pins", 0.05 of items
where the first body has a face a cut right through comes out of the far
side of, no more than 30 mm through): a cylinder, a boss or a post going on
through all the material under it and out of the far face by 1 to 8 mm, or
symmetric, as long as that brings it out, clear of what is on the far face
and of everything made before it but what it stands on
(`_through_its_face`); what is put on the far face after keeps clear of
where it comes out; its mutants move how far it goes on.
Tests: `tests/test_v2_plan_second.py`; the schema version's (1.14) in
test_v2_spec_versions, test_v2_spec_writer and test_v2_spec_contract.

**A cut's second direction and mid-plane, designed (revision 23, 29
November 2026).** The second minor (schema 1.15), as item 2 above has it,
each choice made here:

- **One field, three forms.** `second` on a hole, a slot or a pocket cut
  square to a flat face: a size, how far it goes on out of its face, back
  along its way in from its mouth, through what stands over its mouth (a
  hole through a plate and the boss standing on it, from the plate's
  face); `{"through_all": true}`, out through everything made before it in
  front of its face, and on past it, as through everything goes in; or
  `{"symmetric": true}`, a blind cut's depth half each way from its face.
  A leaning cut's, one round a side, on a ball or a cone, and a through
  cut's symmetric form: faults.
- **What stands over its mouth.** What is made before it there it cuts:
  over its mouth, the first thing out of the face that its mouth lies
  wholly within, and what stands on that, in turn, as far as its second
  direction goes. Ending within one of them all across its mouth, it is
  closed there: asked (should it go on out of it, or stop short?); with
  nothing over its mouth at all, it changes nothing: asked. A body made
  after it standing over its mouth, within its reach out of the face, fills
  it: asked, as a body at its own place over a cut's mouth is.
- **Without a second direction**, a cut whose mouth what stands on its face
  covers all across, made before it or after, leaves a hollow sealed in
  the part, which the solver let pass: it is asked about now (should it be
  cut into what covers it, or go on out through it, its second
  direction?), as a body at its own place over a cut's mouth already is.
- **Not yet** (UNABLE, rows in V2-gaps.md, closed in 4b.1): rounding or
  chamfering the rim of its mouth out of the face, a counterbore's or a
  countersink's second direction, and a cut through the next face's.
- **Each program its own way.** The solver reckons its reach out of the
  face from the face's footprints and what stands on each (its own
  copies' points, its way out); the judge places its span from the far end
  out of the face to its floor, and its oracle cuts so; the planner builds
  its tool from there, carried on into the air past it where that is
  proved; the generator draws, now and then, a hole through a plate and the
  boss standing over it, from the plate's face.

**A cut's second direction and mid-plane, as built (revision 23).** As
designed. **The reader** reads a cut's `second`, a size, `{"through_all":
true}` (`draft.Through`) or symmetric, a fault below 1.15; a body's through
everything is a fault; the words say "going on 10 mm out of it", "out
through everything in front of it" or "its depth half each way from it";
GUIDE_VERSION 38. A symmetric cut's depth in is half its own, as every
program reads its end (`ends.end_of`). **The solver** works out how far
each copy goes on out of its face (`placement._out_of_face`: through
everything, as far as all that is made before it reaches in front of its
face, and on past it), and what it meets there (`_comes_out_of`): over its
mouth, the first thing standing on the face that its mouth lies wholly
within, from the face's footprints, and what stands on that one's far face,
in turn; ending within one, closed: asked; with nothing over its mouth at
all, it changes nothing: asked. Its reach out of the face is the copy's
(`Instance.out`), which `_check_filled` asks a body at its own place, or
one going on behind its face, over it about. A cut whose mouth what stands
on its face covers all across, with no second direction, made before it or
after (`_check_mouth_covered`; `_Footprints.standing_over`, `cuts_under`):
asked about now, where the solver had let a hollow be sealed in the part;
a region isn't a solid, and doesn't cover it. Leaning, with a counterbore
or a countersink, through the next face, or rounding its rim: UNABLE for
now. **The judge** reads how far it goes on out its own way
(`place._out_of_face`), its copy's span from there to its floor, which its
oracle cuts; face accounting holds every leaf of it. **The planner** builds
its tool from its far end out of the face (`tools.cut_tool`), carried on
into the air past it where that is proved, the box round it its own.
**The generator** cuts, now and then after a part's other items (stream
"forge-eval out through"), a hole into a face of the first body under a
boss or a cylinder standing on it, narrower than it, blind or right
through the material under it, and on out of the face through that and
out of its far end, flush or past it, or out through everything
(`_onto_out_through`, `_out_through`).
Tests: `tests/test_v2_plan_cut_second.py`; the schema version's (1.15).

**Where an item starts, designed (revision 24, 29 November 2026).** The
third minor (schema 1.16), as item 3 above has it, each choice made here:

- **One field.** `start: {"offset": size}` on the kinds that take
  `second` (a block, a cylinder, a tube, a cone, an extrusion, a boss, a
  post; a hole, a slot, a pocket), standing or cut square to a flat face: its
  foot's or its mouth's offset along the face's outward normal, signed (+
  out of the face, - into it). Its sizes are measured from there: a body's
  height or length from its foot, its second direction behind its foot; a
  cut's depth from its mouth, its second direction out of its mouth.
- **A body** whose foot is out of the face reaches it only by its second
  direction (as far behind its foot, or further): one that doesn't meets
  nothing, and can't be made (CAN'T); one sunk into the face rises out of it
  by what is left of its length, and where all it goes on into the face is
  within material the same under all its foot, it changes nothing there:
  asked, as a second direction is. Sunk wholly, it is asked about too.
- **A cut** whose mouth is out of the face goes in from there: its depth
  less the offset into the face, the stretch out of it as a second
  direction (what stands over its mouth, made before it, it cuts; ending
  within one, closed: asked). One whose mouth is inside the material is
  closed at its mouth: asked. Through, through everything, up to a face or
  the next face, it goes on as far as it would from the face.
- **Not yet:** starting from a vertex, or up to one, waits for datums (4b.0
  item 8): the writer says so in `unable`. A leaning or turned item's start,
  a body's at its own place (its point is its start already: a fault), as a
  second direction's.
- **Each program its own way**, as the second directions are: the offset
  moves where each reckons the item from, and every one of their checks
  holds it so; the generator draws, now and then, a hole whose mouth is out
  of its face, and a body sunk into its face with a second direction out of
  the far side.

**Where an item starts, as built (revision 24).** As designed. **The
reader** reads `start: {"offset": size}` (`draft.Start`), a length, not 0,
a fault below 1.16; the wire writes it back; the guide says it
(GUIDE_VERSION 39); the words say "its foot 2 mm into it", "its mouth 3 mm
out of it". A cut's depth into its face is its depth less its offset (after
a symmetric one's is halved), as every program reads its end
(`ends.end_of`). **The solver** stands a body from its foot off the face
(`placement._second_of`: so much less behind it, or sunk into it): out of
the face and not back to it, CAN'T; sunk wholly, or gone on into the face
wholly within material the same under all its foot, asked
(`_behind_shows`); at its own place, or the first body, a fault. Before a
cut that starts off its face is placed (`_cut_starts`), its mouth inside
the material, or a depth no more than its offset, is asked about; its mouth
out of the face goes on as a second direction does (`_out_of_face`,
`_comes_out_of`), through what stands over it, and with nothing over it is
in the air, which changes nothing and isn't asked about. Leaning, turned in
its face, hollowed, with a counterbore or a countersink, through the next
face, or rounded, chamfered or threaded: UNABLE for now (V2-gaps.md).
**The judge** reads where it starts its own way (`place._second_of`,
`_out_of_face`); its oracle builds a body from its far end behind, so much
longer, where that is on the face itself too; face accounting holds every
leaf of it, as an item moved. **The planner** builds a body from behind its
foot (`tools.from_behind`), and a cut's tool from its mouth, as deep into
the face as `end_of` says (`_tools._cut_depth`, which had taken a symmetric
cut's whole depth into its face, schema 1.15's: no draft the generator
drew had one; it takes half now, built and judged in
`test_v2_plan_start`). **The generator** now and then, after a part's other
items (stream "forge-eval starts"), sinks a pin through a plate into its
face, its far end out of the far side as much further, or starts a plain
hole square to a flat face out of it, through the air there, clear of all
made before it, as deep into the face as it was
(`_started_now_and_then`, `_out_clear`); its mutants move how far a pin
is sunk. Tests: `tests/test_v2_plan_start.py`; the schema version's (1.16).

**The material along a direction, designed (revision 25, 29 November
2026).** With 2b's fourth step done, what V2-gaps.md gives 4b.0c's item
2b that is left: an item leaning on a face without the same material under
all of it (`placement._leaning_faults`, the judge's `_leaning_copy`); and a
turned item's far face over a turned or leaning item's face without it
(`_far_material`), which goes with 1b's step 5. Each choice made here:

- **The material under a face is a depth at each point of it**, from the
  face down to where it ends (frame.md, "The material under a face"): its
  own, falling away from a dome's or a cone's centre; where it stands, its
  host's too, where it is over its host's face; a pocket's floor's, less
  its depth. Every program reckons it already, over an outline
  (`geometry.least_material_under`, `most_material_under`; the judge's
  `place.least`, `most`; the generator's `_Flat.material_under`).
- **Along a lean.** A straight cut of radius `r` leaning `t` towards `w`,
  `D` along its axis from its point, goes deepest, at each distance `x`
  along `w` from its point (from `-r / cos t`, its mouth's back edge, to
  `D sin t + r cos t`), to `(x cos t + r) / sin t`, down to `D cos t + r
  sin t` under its floor's back edge, then `(D - x sin t) / cos t`, up to
  `D cos t - r sin t` at its floor's front edge; across its lean it is no
  wider than `r` either side. So a blind one stays in the material where,
  over each strip of the face square to its lean, the deepest it goes in
  the strip is no more than the least material under the strip: each
  program takes its reach in sixteen strips, the deepest of each at its
  deeper edge, which errs only short (by the strip's width times the
  slope), never past the material; the generator keeps its gap. What
  stands (a boss, a post) reaches back into the face from its foot by its
  half size along its lean times `tan t`: held to the least material under
  its foot, not the face's.
- **Right through**, a leaning cut goes as far along its axis as its whole
  circle is past the material: where the material under every strip it
  crosses is the same, as on a face with the same under all of it, that is
  `(T + r sin t) / cos t` with that `T`, and it comes out on the one far
  face there, as now. Where it isn't (it would come out on two far faces,
  or into a hollow and on), UNABLE for now: a later step of 4b.1's depth by
  geometry (V2-gaps.md).
- **A turned item's far face** on a turned or leaning item's face without
  the same material under all of it (`_far_material`) is what stands on a
  turned item's faces, whose material is read where its host is upright and
  then moved: it goes with 1b's step 5 rows (V2-gaps.md), designed with them.
- **Each program its own way**, as now: the solver per copy, from where it
  is on its face (`_leaning_copies`); the judge from its own material
  (`_leaning_copy`); the planner builds a leaning cut as deep along its axis
  as its copy says, through as far as the solver found; the generator
  draws, now and then, a blind hole, a boss or a post leaning on a dome's
  flat face or a flared cone's top, where its own model of the material
  under each point is the solver's (falling away from the centre); a
  standing item's far face over an overhang and a pocket's floor, which it
  doesn't model point by point, are the tests' (`test_v2_plan_lean_over`).

**What 16de24b's tests found (revision 25).** Schema 1.15's covered mouth
asked about a cut a body made after it covers all across, as well as one cut
under a body made before it: the reference parts' covered pocket (a lid over
a pocket, a hollow sealed under it, drafted so), and the oracle's voids
(posts filling a pocket under a lid), were asked about, and wouldn't lock.
What is made after a cut and covers its mouth is a lid, as the part is
drafted to be made, which every program makes: it isn't asked about now
(`placement._check_mouth_covered`); a cut under a body made before it is,
as before. A probe test taking an item away now passes over one the rest
isn't made without (a boss a hole goes on out of its face through). And
3f6da70's tests had found what its job's success hid: a seed (51) whose
row of holes round a rod's side holes inside a tube's bore had taken the
draws of (the test reads seed 78's), and a test of a hole out of a hollowed
cylinder's hollow reading its solved copies by the wrong item's name.

**The material along a direction, as built (revision 25).** As designed.
**The solver** leans an item on any flat face (`placement._leaning_faults`
no longer says UNABLE where the face hasn't the same material under all of
it); on such a face each copy's material is its own (`_leaning_over`):
`forge_spec.lean.strips` takes a leaning cut's reach in sixteen strips
square to its lean, `along_in` finds how far along its axis it stays in the
material (to a micrometre: doubling, then halving), which a blind cut's
depth, and its counterbore's, is held to; `through_in`, how far one right
through goes, where all it crosses has the same material (the copy's
`depth`), else UNABLE for now (V2-gaps.md). What stands is held to the
least material under its foot. On a face with the same material under all
of it nothing changes: the closed forms, as before. **The judge** reckons
the same its own way (`place._lean_strips`, `_leaning_through`,
`_foot_material`, from its own material under each strip). **The planner**
cuts a leaning hole right through as deep as its copy says, kept within the
`T` its copy found (`_tools.leaning_cut`). **The generator** now and then
leans a blind hole, a boss or a post on a dome's flat face or a flared
cone's top (`_leans_over`), held strip by strip to its own model of the
material there (`_lean_strips`). Tests: `tests/test_v2_plan_lean_over.py`
(a block overhanging its plate's end: blind towards the overhang, held to
it; away, to the 18 mm over the plate; right through over the plate; a boss
on the overhang; built and judged, a wrong one caught; the strips agreeing
with the closed form); a pocket's floor (`test_v2_spec_lean`).

**What c4aa705's exit pairs found (revision 26).** Eleven parts that
weren't failing before, seven on seeds 0 to 4,999 and four on 5,000 to
9,999:

- Two pins through a plate (schema 1.14) beside a counterbored hole
  through everything (2209) or through the next face (3381): the
  generator kept the pin clear of each of the hole's solids, its bore and
  its counterbore, as they are, but the solver asks of a body made after
  such a cut whether its box meets the box round the cut's mouth swept
  along its way, at its widest (its counterbore's) all along. The
  generator now keeps what it makes after clear of the box round all of
  a cut's solids together (`_made_boxes`), for a pin and a body at its own
  place alike.
- Five whose impossible part was a hole going on out of its face through
  the boss over it (schema 1.15), moved off its place or put in a row,
  which the generator doesn't make at all (1680, 1720, 1920, 3840, 4350),
  and three more so, a hole out of its face with nothing round over its
  mouth (6360, 8400) or one plain (9560): the generator now takes no hole
  with a second direction for an impossible part.
- A hole through the next face from the side of a post turned 135
  degrees on a plate, a pin through the plate made after it beside the
  post (5188): the solver asked whether the pin stood in the hole's way,
  reckoning that from the side's axes as the post stands upright against
  the hole as it is, moved, and so missed one truly in its way past a
  side turned 30 degrees; and from a curved face (round a side, a bore,
  on a ball or a cone) it didn't ask at all, a boss made after under a
  plate where a hole through a ball seated in it comes out unasked about.
  A cut through the next face from any of those faces is asked about now
  as one through everything from them is (item 2b's third step): the box
  round all it sweeps where it is, on past where it comes out by the
  millimetre a flat face's is, its mouth's widest a disc square to its
  way, reaching along each axis as far as that axis leans off it
  (`_check_closed_swept`, `past`; through everything, so too, its box no
  wider). The generator keeps such a cut's way so (`_comes_out_alike`
  keeps each copy's in `_Part.ways`, in place of `turned_ways`, which read
  it as the solver had), its mouth a tenth of a millimetre wider than the
  solver's (`_WAY_WIDER`; the gap kept generated part 4944's post off the
  cone's side beside its hole, which the solver lets stand). Generated
  part 2356's plan, kept in `REFUSED` since revision 16 for a revolution
  the solver asked about beside a hole from a turned tab's side, was
  refused by the same misreading: the revolution is 10 mm off the hole's
  way, the plan is a part now, and it is no longer kept. Tests:
  `tests/test_v2_plan_throughnext.py`
  (`AndKeepsItsWay`: a block past a turned post's side asked about, beside
  the post, by its mouth outside or made before it not; a boss under a
  ball seated in a plate where its hole comes out asked about, away from
  it not; the generator's way).

**1b's step 5, the rest, planned (revision 26, 29 November 2026).** What
V2-gaps.md gives 4b.0c's 1b step 5 that waited for 2b, in the order it is
built, each designed (and its decisions written here) when it is reached:

1. **A side wholly inside a leaning item's foot** (`_standing_turned`): not
   a gap: none of the side is clear of the foot, so there is nothing to
   place on; a fault now, as a face joined to its host is. Done.
2. **A round item turned with its face** (`_standing`; a round item can't
   be turned in its own face, which is a fault): its round side, and a
   tube's bore, which its turn leaves where they are, placed on as
   unturned and moved by its turn about its axis (`SideFace.local`, as
   the side of what stands on a turned item's face is), its angles round
   them so from its own turned axes; the judge so too (`_turned_copy`).
   Done: `tests/test_v2_plan_turned_round.py` (a hole and a boss round a
   boss on a turned block's far face, placed, built and judged, 5 degrees
   off caught). A cone's side, and hollowing it, wait with item 3; the
   generator puts nothing round a standing round item's side, turned or
   not.
3. **A leaning round item's other faces and hollow** (`_standing_turned`):
   of what leans, only a cylinder has other faces than its far face and its
   side, its hollow's (a tube, a cone, don't lean); a leaning cylinder
   hollowed as upright, its floor (its near end) raised clear of the face
   it leans on by as much as that face rises under its hollow's far side
   along its lean (its inner radius times its tilt's tan), then leaned, its
   inside floor, far end and side with it (as a leaning block is, step
   5.5): the solver (`_leaning_hollow`, the cylinder's hollow from its
   raised box), the judge (`_hollow`; its cylinder's hollow raised as far)
   and the planner (`cylinder._cylinder`, from the solver's cavity, then
   moved). Done: `tests/test_v2_plan_leancyl.py`. A block or a post turned
   in its face and leaning waits with its faces (V2-gaps.md); the
   generator hollows no standing cylinder, leaning or not.
4. **On a turned item's faces** (`_place_on_hosts`): an item concentric with
   another there, and what stands there hollowed, placed and hollowed
   upright, then moved, as everything on such a face is: the partner's axis
   seen as with that face upright, moved back by its motion (the solver's
   `_concentric_positions`, the judge's `_concentric`); the hollow made
   upright by every program, its faces and its cavity moved with it, as a
   turned body's are (the planner's and the oracle's already). Done:
   `tests/test_v2_plan_turned_host.py`.
5. **On a leaning item** (`_place_on_hosts`): what stands or leans round its
   round side, and what leans on its flat sides, as on an upright item's,
   clear of its foot, leaned with it; a cut right through its far face,
   through its own material along its axis and on through what it stands
   on, as through a standing item and its host.

   *Its first part, a cut right through its far face (designed 30 November
   2026).* A hole, a pocket or a slot right through a leaning boss's,
   post's, block's or cylinder's far face (not hollowed: hollowed, it comes
   out in the hollow already), or through a hollowed leaning block's inside
   floor, goes along its axis through the item's own material, from its
   point back to the face the item leans on (its far face's material
   there: its height on the axis, less tan(tilt) for each millimetre along
   the lean; its floor's, so), and on through that face's material as a
   leaning cut right through it does from where its axis meets it: until
   all of it is past the material, `(T + a sin) / cos`, `a` how far its
   outline reaches along the lean (a hole's bore's radius; any other cut's,
   the box round its outline, turned with it), where the material under
   all it crosses there is the same `T` (strip by strip, as revision 25's;
   else UNABLE, for now). So it is as deep, `D`, as one through the next
   face finds it where nothing is under the face it leans on: a hole 4 mm
   across through a boss 10 mm tall leaning 20 degrees on a plate 8 mm
   thick, `10 + (8 + 2 sin 20) / cos 20`, 19.24 mm. Each copy is its own.
   The solver (`_through_leaning_far`) and the judge (`_through_leaning_far`)
   each work `D` out where the copy is moved to, from the face the item
   leans on (its frame, its material, the item's lean on it); the planner
   cuts to the solver's `D`, as to a depth through everything; nothing
   else changes. It comes out of that face's far face, `T tan` on against
   the lean from where its axis meets the face, its section there drawn out
   along the lean by 1 / cos: what stands there over it is asked about, as
   what stands over where any cut right through comes out is
   (`_check_exits`, `_out_of_its_host`). Leaning on a turned or leaning
   item's face, UNABLE, for now. The same question was missing for a cut
   right through an upright standing item's far face and on through its
   host: it is asked now too (a hole through a boss and the plate under it,
   a block standing under the plate where it comes out). The generator cuts
   a hole, a pocket or a slot just drawn blind on a leaning item's far face
   right through now and then instead (`_through_leaning_now_and_then`,
   stream "forge-eval through leaning far faces", 0.35), as deep as its own
   faces say (`_through_leaning`: the far face keeps the face the item
   leans on, `_Flat.leant`), coming out wholly on that face's far face,
   clear of what is there and of what is cut into either, and keeps where
   it comes out. Done, as designed: `tests/test_v2_plan_leanthrough.py` (a
   hole, counterbored or not, through a boss, a post leaning towards -y, a
   cylinder; a pocket through a block, and turned in it; a slot through a
   post; a row of two along the lean, each its own depth: placed alike by
   both, built and judged, the second kernel agreeing; one cut only to the
   plate caught; on a dome's flat face and on a turned block's side said;
   under a block under the plate asked about, leaning, upright, and through
   a turned block, beside it not; generated part 622's hole as deep as the
   solver finds it), and `test_v2_plan_leanhollow.py` (right through a
   hollowed leaning block's inside floor and the plate, which was said).
   The generator draws it through a hollowed leaning block's floor too
   (its `leant`). And down through what stands on the far face or is cut
   into it (designed and built with the second part): a hole through a
   boss standing on a leaning post's top, or a block turned on it, or a
   pocket's floor in it, every program had going through the boss and the
   post's own material only, its far end at the plate's top, a hole closed
   there by the plate, though right through. The material under its mouth
   comes down to the leaning item's far face (the solver's
   `geometry.reaches_slant`, the judge's `_slant_under`: a pocket's floor
   to its face, a standing item's far face to its host's where its mouth
   is over it), and it goes on through what the item leans on as a cut on
   that far face does (`_through_leaning_far` from the leaning item down
   the stack, `_leaner_under`; its exit asked about so too): square to the
   far face, along the leaning item's axis; a leaning cut there, UNABLE,
   for now (V2-gaps.md). The generator draws no cut right through what
   stands on a leaning far face (its far face keeps no exit).

   *Its second part, what stands round a leaning item's round side
   (designed and built 30 November 2026).* A boss, a post, a tab or a rib
   stands round a leaning boss's or cylinder's side as round its side
   upright, less the band along its foot (the side as it already is for a
   hole round it), at any angle, then is leaned with the item: its box,
   its faces and what is on them moved so, as what stands on a turned or
   leaning item's face is. Every program already places, builds and judges
   it so once the UNABLE goes (the solver's `_place_on_hosts`, the judge's
   `_on_hosts`): what stands round a side placed upright, then moved by
   the face's motion. What reaches down to the face the item leans on is
   asked about, as what stands on a leaning box's side (`_clear_of_the_lean`:
   every corner of the box round it upright, leaned). Nothing leans round a
   side at all (a tilt is square to a flat face): the solver said so; the
   judge refuses it now too, round a side, on a ball or on a cone. The
   generator stands a boss or a post round a leaning boss's or cylinder's
   side now and then (`_onto_leaning_side`, stream "forge-eval standing
   round leaning sides", at any angle now and then), placed as round its
   side upright and leaned with it (`_standing_round`'s `leaned`), kept
   clear of the face the item leans on as the solver asks
   (`_round_clear_of_the_lean`). A keyway round a leaning cylinder's side,
   or round the side of what stands on a turned item's face, which every
   program placed alike, failed its judge: the oracle made it upright, then
   moved, but read its axis from its side as moved already, so moved it
   twice (`OracleKind.steps` now hands it the side as upright, as a flat
   face). Tests: `tests/test_v2_plan_leanround.py` (a boss with a hole in
   its far end, a post, a tab, a rib, a circle of bosses, a keyway; a post
   round a leaning boss; a keyway round a shaft on a turned block's side:
   placed alike, built and judged, the second kernel agreeing, leaned a
   degree more caught; reaching down to the plate asked about; a tilt
   round a side a fault, the judge refusing it).

   *Its third part, what leans on a leaning box's side (designed and built
   30 November 2026).* A hole, a boss or a post leans on a leaning box's
   side (or on a hollowed one's inside walls) as on that side upright,
   then is leaned with the box: its own lean placed upright on the side
   (its foot, its material, the box's size across the side, a hole right
   through coming out on the side across, where it comes out on it as on
   any face), then moved, its faces with it. Every program already does
   so once the UNABLE goes (`_place_on_hosts`, `_on_hosts`); what reaches
   down to the face the box leans on is asked about, as what stands on the
   side is. The generator leans what it draws on a leaning box's side now
   and then (`_onto_leaning_side`, its `around` stream, `_leaned_now_and_then`
   on a side that `leans`), as on any face with the same material under
   all of it (`_on_flat_leaning`), kept clear of the face the box leans on
   by the box round its foot's and its top's corners, upright, leaned with
   the box (`_leaning_side_clear`). Tests:
   `tests/test_v2_plan_leanonside.py`. Item 5 is done: V2-gaps.md's
   `_place_on_hosts` row keeps an item standing at an angle and the bound.
6. **A turned item's floors and far faces over material that isn't the same
   under all of it** (`_turned_floor`, `_far_material`): its host's
   material, read where its host is upright and moved, under it, as over
   any other flat face. Done (30 November 2026): a turned pocket's floor on
   a face without the same material under all of it (a ledge's top over an
   edge, a dome's flat face) is what was under its face less its depth,
   read along that face's axes (the solver's `Less.turn`, read through
   `_into_host` as a turned far face's host is; the judge's `Less.turn`,
   through `_on_host` and `_host_outline`), where it was closed. A turned
   item's far face on a turned or leaning item's face was already read so:
   it stands as on that face upright (both programs place it on the face
   with its `local` undone), so `_far_material`'s two closings for a moved
   host never ran; they are gone, and what is left closes it round a side,
   on a ball or on a cone, where nothing is turned (a guard: V2-gaps.md).
   Tests: `tests/test_v2_plan_turnedfloor.py` (holes into and right through
   a turned pocket's floor over a ledge's edge and on a dome's flat face, a
   hole into and right through a block turned on a leaning post's top:
   placed alike, built and judged, the second kernel agreeing; read
   unturned, a blind hole there would be asked about). The generator
   draws nothing in a pocket's floor.
7. **What Forge doesn't turn yet, on a turned face** (`_flat_instances`),
   and **up to a face round the side of what stands on a turned or leaning
   item's face** (`_curved_end`): each kind's outline turned with its face;
   the side's axis, where it is moved to, square to the face it is cut up
   to. Its second half done (30 November 2026): a hole up to a face round
   the side of what stands on a turned or leaning item's face, round a
   leaning cylinder's or boss's own side, or on a ball or a cone there,
   where it was UNABLE, goes from each copy's point where it is moved to,
   as from any curved face: the solver moves the points `_curved_up_to`
   reads by the face's motion (`_curved_end` is gone); the judge finds the
   depth after moving each copy, as through the next face and through
   everything there. And the judge read the face it is cut up to as with
   its item upright, so a hole up to a turned item's own side (from its
   other side, or from a dome on it) wasn't square to it where every
   other program had it so: it reads where the face is now
   (`_up_to_at`'s `placed_frame`). Tests: `tests/test_v2_plan_uptomoved.py`.

   *Its first half's first part, a revolution (designed and built 30
   November 2026).* A revolution is its half outline turned about its
   axis: round about its point, the same however it is turned, as a boss
   is. The solver took it as an outline that doesn't turn (`_round` read
   its parts, which a profiled body has none of) and said it turns one in
   a later step; it reads a profiled kind's own word now (`SolveKind.spun`:
   a revolution's, not an extrusion's). And the judge closed the far end of
   a cylinder, a tube, a cone or a revolution standing on a turned item's
   face, which every other program kept: it took its far face as the one
   its face's normal names (`PlaceKind.far`, which only a boss's entry
   overrides), which such a body hasn't; it takes its `+end` there, as it
   already did leaning (`_turned_copy`, as `_leaning_copy`). The planner,
   the oracle and the compiler already made and held each so. The
   generator stands a revolution on a turned item's far face now and then
   (`_onto_turned`, from its own stream, "forge-eval revolutions turned").
   Tests: `tests/test_v2_plan_turnedfarends.py` (a knob on a turned block's
   top or side, or on a leaning post's top, a hole into its far end or
   right through; a cylinder, a tube or a cone so: placed alike, built and
   judged, the second kernel agreeing).

   *Its first half's second part, an extrusion (designed and built 30
   November 2026).* An extrusion turns in its face's plane as an outline of
   lines does, about its point (`place.turn`, where a turn on one was a
   fault), and stands on a turned item's face turned with it, where it was
   UNABLE: its outline turned is what it is placed, fitted and held apart
   by, and what is under its far face is read on (the solver's
   `SolveKind.turned_shape`, read by `turned_outline` and `_far_material`;
   the judge's `Extrusion.turnable`, its footprint an outline of lines,
   which `_turned` already turns). Its far end is its outline in its own
   turned axes, the middle of the box round it turned about its point with
   it (the solver's `_standing_turned`, the judge's `_turned_copy`); its
   `-end` is joined to its face, and its side takes nothing, as upright.
   The planner draws its outline turned (`_extrusion`, the solver's own
   outline as a turned box's is) and finds its edges along its turned axes;
   the oracle makes its arcs along them too (`copy_axes`, as its
   polygons' prisms already were); the compiler reads how far its far end
   reaches from its point in that end's own turned coordinates. Where it is
   held, as every turned item's place is, is by its faces. The generator
   turns one now and then (`DrawKind.turns_its_outline`: its extent, its
   foot and its box its outline's turned, `_turned_profile`), from the
   turns' stream as it turns a box, and stands an extrusion or a revolution
   on a turned item's far face now and then, turned there too now and then
   (`_onto_turned`, "forge-eval profiles turned"). The guide says an
   extrusion turns, and that a profile pushed out of a turned item's far
   face no longer waits (GUIDE_VERSION 40). Found on the way: the
   judge compared an outline's end on a turned item's side (an extrusion
   standing there, placed upright and moved, which every program already
   made alike) with the solver's from where it is upright against where it
   is moved to, and called them 11.7 mm apart (`_profile_gap` reads both
   where it is moved to now). Tests: `tests/test_v2_plan_turnedextrusion.py`
   (an L turned 30 degrees, a hole into its far end or right through, a
   boss there; a D turned -50 degrees; an L on a turned block's top or
   side, and turned 20 degrees more there: placed alike, its far end where
   its turn takes it, built and judged, the second kernel agreeing, a
   degree more caught; turned off its face asked about; generated parts
   273 and 365 placed where drawn). Item 7's first half is done; a region,
   whose shape is designed at stage 5, waits for it there (V2-gaps.md).

**1b's step 5, what is left after the seven, planned (revision 27, 30
November 2026).** The rows V2-gaps.md still gives 4b.0c's 1b step 5, in
the order they are built, each designed when it is reached:

8. **A round item turned with its face, the rest** (`_standing`): a cone's
   side and a ball's surface, and a round item hollowed there.
9. **An item turned in its face and leaning** (`_standing_turned`): its
   far face and its sides, and hollowing it.
10. **A turned cut's other faces** (`_turned_floor`), **a turned round
    item's other faces** (`_standing`) and **a turned or leaning item's**
    (`_standing_turned`): a cut has no face but a pocket's floor, a round
    item none but its far face, its side and its joined end, and a turned
    or leaning box none but its far face, its sides, its inside faces and
    its joined face, so none of the three closings is reached once item 9
    is built (a leaning item's joined face closed as joined, not as a
    later step): each is kept as a guard. Done with items 8 and 9.
11. **Leaning past 75 degrees** (`_leaning_faults`): the foot drawn out by
    1 / cos(tilt) (four times as long at 75 degrees, eleven at 85): a design
    bound to be confirmed by the owner (V2-gaps.md, section 9), or built.

8. *A round item turned with its face, the rest (designed and built 30
   November 2026).* A cone standing on a turned item's face has its side,
   and a dome or a ball its surface, where they were: placed on as
   unturned, then moved by its turn about its axis (`ConeFace.local`,
   `BallFace.local`), as its round side is (item 2), its angles round it
   from its own turned axes, where they were UNABLE (the solver's
   `_standing`, the judge's `_turned_copy`). A cylinder or a cone standing
   there is hollowed as it stands unturned, which is the same hollow, its
   inside faces then placed on so and moved, its far face over the hollow
   its wall, turned with it; the rim an open end leaves takes nothing, as a
   turned box's doesn't, where hollowing it was UNABLE. Found on the way:
   the judge made the rim of a box standing on a turned item's far face,
   hollowed open at its top, which the solver closes as a turned box's (it
   took the box as unturned, its own turn none: `_hollow` takes the face's
   turn too now). The planner, the oracle and the compiler already made
   and held each so. The generator puts nothing on a cone's side or a
   ball's surface that stands on a turned face, and hollows no standing
   cylinder. Tests: `tests/test_v2_plan_turnedfarends.py` (a hole round a
   cone's side, into a dome's surface; a cylinder hollowed open at its
   end, a boss on its floor inside, a hole through its wall; sealed, a hole
   into its end; a box hollowed open at its top: placed alike, built and
   judged, the second kernel agreeing).

9. *An item turned in its face and leaning (designed and built 30 November
   2026).* A post or a block turned in its face and leaning (it leans along
   its own turned axis) has its far face and its sides, where none of its
   faces took anything: each placed on as with it upright and unturned, its
   lean then along one of its face's axes, then turned and leaned with it,
   as a leaning item's are (one motion: leaning along its own turned axis
   after the turn is turning after leaning along it unturned). The
   material under its far face is its own back along its axis, its slant
   read in that face's own (unturned) axes; what stands on its sides is
   kept clear of the face it leans on; a block so is hollowed as upright
   and unturned, its floor raised along its unturned lean, then moved (the
   solver's `_standing_turned` and `_unturned`, the judge's `_leaning_copy`
   and `_hollow`, `_unturned_lean`). The planner already made such an item
   upright and unturned and moved it (`leaning_standing`), and moves what
   is on it with it; the oracle and the compiler hold it so. A leaning
   item's joined face is closed as joined (a fault), where it was closed
   as a later step. The generator, which already turned and leaned a post
   or a block now and then, keeps its far face and its sides now, named as
   upright and unturned and oriented as turned then leaned
   (`_leaning_far`, `_leaning_sides`, `_unturned_way`), so what it puts on
   a leaning item's far face and sides goes on one turned too. Tests:
   `tests/test_v2_plan_turnedlean.py` (a hole into a turned leaning post's
   top, right through it off its middle, into its side; turned 150 and -70
   degrees; a block on its top, a hole down through both; a block turned
   250 degrees hollowed, a boss on its floor, one on its side: placed
   alike, its top where the turn then the lean take it, built and judged,
   the second kernel agreeing, turned or leaned a degree more caught;
   reaching down to the plate asked about; generated part 68 placed where
   drawn).

**3b's later steps, planned (revision 28, 30 November 2026).** What V2-gaps.md
gives 4b.0c's item 3b, in the order it is built, the most asked for first,
each designed when it is reached:

1. **The far face of what stands on a ball's or a dome's surface**
   (`_curved_footed`): a hole into a boss on a domed cover, a boss on it.
2. **The far face of what stands on a cone's side** (`_curved_footed`).
3. **The other faces of what stands round a side, on a ball or on a cone**
   (`_round_footed`, `_curved_footed`): a boss's round side, a post's
   sides.
4. **More kinds on a round side, a ball and a cone** (`_side_instances`,
   `_ball_instances`, `_cone_instances`): a pocket, a slot round it, a
   keyway through the next face or everything; a hole into a tab's round
   end through everything or up to a face; a hole right through a ball
   that stands on something.
5. **A torus** (a rounded edge's face), with 4b.0d1's certified
   face-face intersections.

1. *The far face of what stands on a ball's or a dome's surface (designed
   and built 30 November 2026).* A boss or a post standing on a ball's or
   a dome's surface has its far face, where its faces took nothing:
   placed on as with it standing at the ball's pole, then moved down to
   its latitude and round its pole with it, as what is on a turned item's
   face is. The material under it is held as the least along its axis
   over all of it, its own height and the ball's (the axis runs through
   the ball's centre, ``R`` in): through a free ball, the line farthest
   off its axis (its outline's reach ``rho``) leaves by its far side,
   ``sqrt(R^2 - rho^2)`` past the centre; through a dome, or a ball seated
   in what it stands on, by the plane through the centre square to its
   pole, ``rho cot(latitude)`` short of the centre on its side nearer the
   rim, where that is first: ``h + R + min(-rho cot(latitude),
   sqrt(R^2 - rho^2))``, ``h + R`` at the pole (the solver's
   `_on_ball_under`, the judge's `_ball_under`; what stands on a dome
   standing on a face is held to the dome's, a deeper cut asked about). A
   cut goes in to a depth, through the next face or through everything
   (found where it is, as from any moved face), or up to a face; right
   through a flat face of it, or of what stands on it, is UNABLE for now
   (V2-gaps.md: the least over all of it is no through's way out), and the
   judge refuses it too (`_on_a_ball`). The planner, the oracle and the compiler
   already made and held what is on a moved face. The generator keeps
   that far face (`_ball_far`): named as at the ball's pole, oriented
   south and east as the solver moves it, its material the same least, no
   way out through it; what it puts there goes on it as on a turned
   item's face. Tests: `tests/test_v2_plan_ballfar.py` (a hole into the
   far face of a boss on a dome at latitude 50 or at its pole, or through
   everything, a boss on it; a post on a free ball at latitude -20: placed
   alike, the least under each, built and judged, the second kernel
   agreeing; deeper asked about, right through said and refused;
   generated parts 31 and 148 placed where drawn).

2. *The far face of what stands on a cone's side (designed and built 30
   November 2026).* A boss or a post standing on a cone's side has its far
   face, placed on as at the frame axis at or below its angle, standing
   out along the radius there, then leaned with the slope and turned
   round the axis with it, as it is placed: the material under it held as
   its own height alone, a deeper cut asked about (what of the cone is
   under it along its axis, a chord that leaves by the cone's far side or
   an end, is 4b.1's depth by geometry; held so, nothing is ever cut deeper
   than there is material for). Right through a flat face of it, or of
   what stands on it, is UNABLE, as on a ball (the solver's
   `_curved_footed`, given the way it stands as placed, and
   `_stands_on_a_ball`; the judge's `_body` and `_on_a_ball`). Its sides
   take things as step 3's do. The generator keeps that far face
   (`_cone_far`), named as at the frame axis and oriented as the solver
   moves it, its own height under it, no way out through it: of seeds 0
   to 499, 29, 97, 98, 99, 261, 374, 465 and 479 change, each passing the
   exit harness. Tests: `tests/test_v2_plan_conefar.py` (a hole into a
   boss's far face at 0 and 40 degrees round, into a post's at 200, into
   the boss's side and the post's: placed alike, built and judged, the
   second kernel agreeing; deeper than its height asked about, right
   through said and refused; generated parts 99 and 261 placed where
   drawn).

3. *The other faces of what stands round a side, on a ball or on a cone,
   its first part (designed and built 30 November 2026).* A boss's round side,
   standing round a side or on a ball's surface, from its point out, is
   clear of what it stands on where its foot follows the curve below it,
   as a post's flat sides there are: it takes things as a round side does
   (the solver's `_round_footed` and `_curved_footed`, `_clear_sides`; the
   judge's `_body`), where it took nothing; on a ball or a cone, a post's
   flat sides so too. `_round_footed`'s and `_curved_footed`'s closings are
   guards now: what stands round a side, on a ball or on a cone has no
   other face. Tests: `tests/test_v2_plan_roundfooted.py` (a
   hole into a boss's side round a rod at 0 and 30 degrees, low on it,
   right through it: placed alike, built and judged, the second kernel
   agreeing); `tests/test_v2_plan_ballfar.py` (into a boss's side and a
   post's side on a ball, right through the boss's). The generator puts
   nothing on them yet. (Revision 28, step 4's sixth part: now and then,
   from a stream of its own, a hole into a boss's round side round a rod's
   side, at a quarter turn round the rod, from its point out, blind or
   right through it, `_onto_footed_round`; on what stands on a ball or a
   cone, nothing yet.)

4. *More on a round side, its first part: a round-ended tab's end
   (designed and built 30 November 2026).* A hole into a tab's round end
   goes through everything, or up to a face, found where it is as from any
   round side (the solver's `_side_instances`, the judge's `_round_hole`),
   where each was UNABLE; right through it still waits (V2-gaps.md: it
   comes out of the tab's side, or down through its foot into what it
   stands on). A turned tab's round end, half a rod, is placed on as with
   the tab upright, then turned with it, as its flat faces are (the
   solver's `_standing_turned`, the judge's `_turned_copy`), where it took
   nothing. Tests: `tests/test_v2_plan_tabendmore.py` (through everything
   at 30 degrees round and at its tip, up to the plate's top less 2; a
   turned tab's end, a hole into it, a boss at its tip, a hole through
   everything there: placed alike, as deep, built and judged, the second
   kernel agreeing, turned a degree more caught).

5. *More on a round side, its second part: a keyway's depth found where it
   is (designed and built 30 November 2026).* A keyway goes through the next
   face, through everything or up to a face, where each was UNABLE, each
   copy from its own point as a hole's round a side is: through the next
   face, until it is out of the part all across its outline for the first
   time (into a tube's bore until it is in it all across; across a solid
   rod, out of its far side; one as wide as the bore on out of the far
   wall, not asked, which only right through asks about), the preview
   finding how deep that is on what is made before it (`forge_occ.resolve`,
   its outline on the plane touching the side, its width round it and its
   length along the axis), the judge on the oracle's shape (`_next_keyway`);
   through everything, as far as all made before it reaches behind its
   mouth, and past it; up to a face, to the plane of a flat face square to
   it, its floor there, held to the material under it as a blind one is
   (`_check_depth`). The planner builds it as deep as the solver found it,
   its tool carried past where it comes out (`_keyway_air_boxes`). A keyway
   round the side of what stands on a turned or leaning item's face was
   already placed, built and judged as on that face upright, then moved
   (the refusal that named it was never reached: each program hands a
   moved face's items the face upright); slot.md said otherwise, and says
   so now. A hole through everything as wide as a tube's bore isn't asked
   whether through one wall or both either. The generator now and then, from
   a stream of its own, cuts a keyway right through a solid rod's side
   through everything instead (`_onto_keyway`, `_everything_round` given
   its outline). Tests: `tests/test_v2_plan_keywaydepths.py` (through the
   next face into a tube's bore and across a shaft, through everything
   through a tube and a shaft, up to a block's top from a rod lying across
   it, through the next face round a boss on a turned block: placed alike,
   as deep, built and judged, the second kernel agreeing, half a millimetre
   shallower caught; as wide as the bore not asked, deeper than the
   material asked; the generator's drawn as its own shape, where the solver
   places it).

6. *More on a round side, its third part: a pocket (designed and built 30
   November 2026).* A rectangular or round pocket is cut into a rod's, a
   boss's or a tube's side from outside, as a keyway is: its outline on the
   plane touching the side along the line through its point, its length
   round the side and its width along its axis (the side's own frame there:
   `u` round it, `v` along it), its corners rounded, or a circle; square to
   that plane to its depth, right through (a window in a tube's wall),
   through the next face, through everything or up to a face, each as a
   keyway's (the solver's `_side_instances`, its flat-floored branch; the
   judge's `round_floored`, each kind giving its outline round a side,
   `round_mouth`; the oracle's `round_side_prism`; the planner's
   `round_floored` and `round_depth`, made upright at the quarter turn round
   the side at or below it, then turned; the compiler's `_round_checks`,
   its length between its two walls facing round the side or from one
   rounded end's fitted axis to the other's, its width so along the axis,
   each corner, its depth to its floor, its angle from the middle of its
   walls, its place along the axis from its ends). A hexagonal one or one
   of its own outline there is UNABLE, and its floor takes nothing
   (`_side_numbered`: the material under it falls away round the side).
   The generator now and then, from a stream of its own, cuts one into a
   rod's side (`_onto_round_pocket`; its draw shares the keyway's,
   `round_floored`): rectangular or round, now and then a circle of them,
   blind, right through or through everything. Tests:
   `tests/test_v2_plan_roundpocket.py` (ten parts: placed alike, as deep,
   built and judged, every field checked, the second kernel agreeing,
   turned five degrees or half a millimetre shallower caught; its own
   outline, its floor and deeper than the material said; the generator's
   own shape, placed where drawn).

7. *A cut's rim rounded round a side, measured past its zone (found and
   fixed 30 November 2026).* The oracle bounds a rounding of a cut's rim
   round a side, on a ball's surface or on a cone's side by a zone (within
   four times its size of the face, near the mouth), not a surface of its
   own. A keyway, a hole or a pocket shallow enough that its sides lay
   wholly within the zone failed its own checks, its part correct (a keyway
   6 wide and 1.5 deep round a rod 20 across, its rim rounded 0.5: no built
   face where the spec could say one was). The compiler measures each such
   side past the zone now (`rim_zone`: a point `t` in from the mouth and
   `u` across the cut's axis is `sqrt((R - t)^2 + u^2)` from the rod's
   axis, the ball's centre, past the zone once that is `R - 4s`; `4s` out
   of a bore; round a cone, the zone's depth along the cut), and where less
   than half a millimetre lies past it, says the field isn't measured, for
   now (V2-gaps.md: 4b.3, roundings there made exactly), instead of failing
   it. A pocket's floor's edge round a side was taken for its rim; it is
   round its flat floor (`flat_cut_chains`). Tests:
   `tests/test_v2_plan_rimzone.py`.

8. *More on a ball: right through a dome standing on nothing (designed and
   built 30 November 2026).* A hole right through a dome that is the first
   body goes along its axis, which runs through the dome's centre on its
   flat face, until it is out of that face all across, `R + r
   cot(latitude)` in (`R` at its pole; its foot kept clear of the rim keeps
   all of it coming out of the flat face), where it was UNABLE (the
   solver's `_ball_instances`, the judge's `_ball_copies`; the planner
   builds it as deep as the solver found it). Coming out of the flat face
   under what stands there is asked about (`_check_dome_exit`, the ellipse
   it comes out in held to the disc `r / sin(latitude)` round the centre).
   Right through a dome standing on something waited (V2-gaps.md: through
   it and on through what it stands on, as through a leaning item's far
   face, at a slant, out of that item's far side or one of its sides): part
   12 below. The generator draws it now and then, where it would draw
   one on a dome (not where something is on its flat face where it comes
   out, which it takes there). Tests: `tests/test_v2_plan_domethrough.py`
   (at its pole, at latitude 50, a circle of three: placed alike, as deep,
   built and judged, the second kernel agreeing, a millimetre short
   caught; standing on something said and refused; under a boss on its
   flat face asked, beside it not; the generator's own shape, placed where
   drawn).

9. *More on a round side: a keyway or a pocket out of a bore (designed and
   built 30 November 2026).* A keyway or a pocket is cut out of a tube's
   bore, or a hollowed cylinder's hollow, from inside (an inside keyway, a
   hub's keyseat), where it was UNABLE: its outline on the plane touching
   the bore along the line through its point, out square to that plane,
   away from the axis, its depth from the bore's surface there; cut from
   the bore's axis, through its air, as a hole from inside is (the judge's
   span from `-r`, `round_floored`; the planner's tool from the axis); held
   to the least of the wall under it, at its outline's edges round the bore
   (`side_material` from inside); right through, out of the wall, its tool
   carried past the plane touching the outside (`_keyway_air_boxes`);
   through the next face, through everything and up to a face as from
   outside. A cut moved with what it is on keeps where it starts
   (`_with_depth`: a hole from inside a bore on a turned item's face started
   at the bore's surface). The generator, where it would cut a hole out of
   a bore, now and then cuts a keyway or a pocket there instead, from a
   stream of its own (`_onto_bore_keyway`, `bore_floored`): blind or out
   through the wall, a circle of them. Tests:
   `tests/test_v2_plan_borekeyway.py`.

10. *More on a cone: a hole right through its side (designed and built 30
   November 2026).* A hole right through a cone's side goes in along its
   normal until it is out of the cone all across, where it was UNABLE. The
   cone is convex and the same either side of the plane through the
   hole's point and its axis, so how far each line of the hole is in it is
   concave across the hole and most on that plane; there each line starts
   on the side (the plane touching a cone touches it all along its slope)
   and leaves by the far side's line or an end's, each a straight function
   of where up the slope it starts: the most of their least, at an edge of
   the hole or where two change over, is its depth (the solver's
   `ConeFace.through`; the judge's `_cone_through`, from the cone's section
   as half-planes). It comes out of the far side or a free end; where its
   tool would go on through the end the cone stands on, into what it stands
   on, it is UNABLE, for now (through the next face or through everything
   is how), and out of a free end under what stands there is asked about
   (`_check_cone_exit`, the disc ``r / |sin|`` round where its axis crosses
   that end, its half angle's sine). The planner builds it as deep as the
   solver found it, its tool carried past where it is out all across
   (`side_air_boxes`). The generator, where it has drawn a blind hole alone
   on the side of a cone that is the first body, now and then sends it
   right through instead, from a stream of its own
   (`_right_through_now_and_then`): out of its far side or an end, as deep
   as the most of its lines up the slope, found by thirds. Tests:
   `tests/test_v2_plan_conethrough.py` (at the middle of a cone that is the
   first body, under its middle out of its free foot too, a circle of
   three, on a cone widening upwards, near the top of one standing on a
   plate, on one pointing down: placed alike, as deep as the most of a
   thousand of its lines, built and judged, the second kernel agreeing, a
   millimetre short caught; near the end it stands on said and refused;
   under a boss on its free foot asked, beside it not; the generator's own
   shape, placed where drawn).

11. *More on a round side: a slot running round it, and a cut too shallow
   there (designed and built 30 November 2026).* A slot round a side
   `along` an axis square to the side's runs round it, where it was
   UNABLE: its outline on the plane touching the side along the line
   through its point, its length round the side and its width along its
   axis, as a rectangular pocket's there (its ends round all across, or
   square); to a depth, right through, through the next face, through
   everything or up to a face, a circle of them, as a keyway is (the
   solver's flat-floored branch, its outline's first axis named by the axis
   it runs along; the judge's `round_mouth`, given the side's axis; the
   oracle's prism and floor's edge so; the planner's `round_halves` and
   `_keyway`, its length along the way round at the quarter turn it is
   made at; the preview's mouth so; the compiler's checks as a rectangular
   pocket's round a side, `_runs_round`). From outside, a keyway's, a
   pocket's or such a slot's walls facing round the side start where the
   side falls away under its edges round it, `R - sqrt(R^2 - h^2)` in
   (`h` half its size round it): one no deeper than that has them in the
   air, a flat narrower round the side than it says, and failed its own
   checks, its part as made (a keyway 6 wide and 0.3 deep round a shaft 20
   across: no built face where its walls would be). The solver asks now,
   and the generator keeps every such cut deeper than that. The generator,
   where it would cut a keyway into a rod's side and no pocket, now and
   then cuts a slot running round it, from a stream of its own
   (`_onto_round_slot`): blind or right through, now and then a circle of
   them. Tests: `tests/test_v2_plan_slotround.py` (six parts: placed
   alike, as deep, built and judged, every field checked, the second
   kernel agreeing, turned five degrees or half a millimetre shallower
   caught; too shallow asked, of a keyway and a pocket too; the
   generator's own shape, placed where drawn).

12. *More on a ball: right through a dome standing on a flat face
   (designed and built 30 November 2026).* A hole right through a dome
   standing on a flat face goes along its axis to the dome's centre, on
   that face (its radius), and on through that face's material from there
   as a leaning cut right through it goes, tilted from the face's normal by
   `90 - latitude` (the solver's `_through_standing_dome`, by
   `through_in`; the judge's, by `_leaning_through`, or `(T + r cos) /
   sin` where the same material is under all the face; square to it at the
   pole), where it was UNABLE: `R + (T + r cos(latitude)) / sin(latitude)`
   through a slab `T` thick. Where the dome stands on a face that isn't
   flat, or is moved with what it stands on, or the material under all it
   crosses isn't the same, it is UNABLE, for now; coming out under what
   stands on the far face of what it stands on is asked about
   (`_check_standing_dome_exit`). Right through a whole ball standing on a
   face (its lower half in what it stands on) still waits. The planner
   carries its tool past where it is out all across. The generator, where it
   drew a blind hole alone on a dome's surface, now and then sends it right
   through, from a stream of its own (`_right_through_now_and_then`, as a
   cone's): out of a free dome's flat face, or on through the level face a
   dome stands on, out across that face's far face (`_Ball.host`). Tests:
   `tests/test_v2_plan_domethrough.py` (standing on a block, at its pole, at
   latitude 50, a circle of three: placed alike, as deep, built and judged,
   the second kernel agreeing, a millimetre short caught; out of the block's
   underside under a boss asked, beside it not; a whole ball standing said
   and refused; the generator's own shape through one standing on a block,
   placed where drawn).

13. *More on a round side: right through a tab's round end (designed and
   built 30 November 2026).* A hole right through a round-ended tab's end
   goes past the end's axis and on until it is out of the tab's far flat
   side all across, where it was UNABLE: in the tab's section across its
   thickness (the half-disc and the strip behind it down to its foot), the
   farther of its edges' lines, `R + R / sin(a) + r cot(a)` at `a` from the
   tip (the solver's `SideFace.half_through`, by `_tab_exit`; the judge's
   `_tab_through`, by the side's own plane). Where any of its lines would go
   on down the tab and through its foot, or past the side down into what the
   tab stands on, to that depth (at or near its tip), it is UNABLE, for now.
   The planner carries its tool past where it is out. The generator, where it
   drew a blind hole into a tab's round end, now and then sends it right
   through, from a stream of its own (`_right_through_now_and_then`;
   `_Round.through_end`), its tool and the air past it above the tab's foot
   and clear of all else made but the tab and what it stands on. Tests:
   `tests/test_v2_plan_tabendmore.py` (right through at 60 and -70 degrees
   round, and so on a turned tab: placed alike, as deep, built and judged;
   at 30, down the tab, said and refused; the generator's own shape, placed
   where drawn); `tests/test_v2_plan_tabend.py` as it reads now.

14. *More on a round side: a keyway or a pocket into a tab's round end
   (designed and built 30 November 2026).* A keyway (across the tab's
   thickness, along the end's axis), a slot running round the end, or a
   rectangular or round pocket goes into a round-ended tab's end as into a
   rod's side, all of it on its half, where it was UNABLE: blind, held to
   the least of what the tab holds under its edges' lines (`_half_exits`);
   right through, out of the tab's far flat side as a hole there goes
   (`half_through`, its half size round the end for the hole's radius; the
   judge's `_tab_through`); through the next face, through everything and
   up to a face as from any round side. The planner carries its tool past
   its mouth and, right through, past where it is out (`_keyway_air_boxes`:
   the tab's section is convex, as a rod's is). The generator, where it
   would put something on a tab's round end, now and then cuts a keyway or
   a pocket there instead, from a stream of its own (`_onto_end_flat`;
   `round_floored` on a half, held to the tab's section, `end_exits`):
   blind or right through. Tests: `tests/test_v2_plan_tabendmore.py` (a
   keyway at its tip and right through at 60, a pocket at 30, a slot
   running round it, a keyway on a turned tab: placed alike, as deep, built
   and judged; the generator's own shape, placed where drawn).

15. *More on a round side: a hexagonal pocket, or one of its own outline
   (designed and built 30 November 2026).* A hexagonal pocket, or one of
   its own outline, goes round a side as a rectangular one does, where it
   was UNABLE: its outline on the plane touching the side along the line
   through its point, its first axis round the side the way the side's
   frame goes round there (the side's axis across its way out), its second
   along the axis, a hexagon's two corners round it; its least material at
   its outline's farthest reach round the side (the box round it). The
   oracle's prism round a side now runs its first axis that way
   (`round_side_axes`, as the compiler's `_round_ways` and the planner's way
   round at the quarter turn always did: for a rectangle or a circle
   either way is the same), and pushes one of its own outline's convex
   pieces so (`_profile_node`); the planner draws its outline on the plane
   it is made on upright (`_outline_along`, a `profile_outline`, each of the
   outline's ways a frame axis's there). The compiler checks a hexagon's
   across its flats, its depth and its place along the axis from its flats
   facing along it; its angle round the side, and an outline's sizes and
   place, are held by face accounting, as on a flat face. The generator,
   where it would cut a pocket into a rod's side, now and then cuts a
   hexagonal one or one of a drawn outline (an L, a T, a stadium, a plate's
   corner) instead, from a stream of its own
   (`_onto_outlined_round_pocket`; its truth pushed, `round_floored`'s
   ``outline``): blind or right through. Tests:
   `tests/test_v2_plan_roundoutlined.py`.

16. *More on a ball: right through a whole ball standing on a face
   (designed and built 30 November 2026).* A hole right through a whole
   ball standing on a flat face goes as through a dome standing there
   (part 12), where it was UNABLE: along its axis to the ball's centre, on
   that face, and on through that face's material as a leaning cut right
   through it goes. The ball's lower half is in that material, or out of
   its far side where the face is thinner than its radius (sphere.md): the
   hole's axis, through the centre, is in the ball a radius on from there,
   every other line of it less, so it goes the more of the two, `R +
   max(R, (T + r cos(latitude)) / sin(latitude))` through a slab `T` thick
   (the solver's and the judge's `_through_standing_dome`); 30 into a ball
   30 across on a block 10 thick at its pole, out of the ball's lower half
   below the block. Coming out under what stands on the far face of what
   it stands on is asked about, as of a dome. The planner already carried
   a standing ball's tool past where the solver found it out all across.
   The generator draws a whole ball only on a face thicker than its radius;
   where it drew a blind hole alone on one, it now and then sends it right
   through, out across that face's far face, as through a dome standing
   there (`_right_through_now_and_then`): of seeds 0 to 499 none change
   (650 is one that does, passing the exit harness). Tests: `tests/test_v2_plan_ballthrough.py`
   (on a block 10 thick at its pole and latitude 60, out of the ball below
   it; at 40, out of the block past it; on one 25 thick at latitude 50 and
   three at 60: placed alike, as deep, built and judged, the second kernel
   agreeing, a millimetre short caught; out of the block's underside under
   a boss asked, beside it not; the generator's own shape, placed where
   drawn).

17. *More on a round side: a pocket's floor (designed and built 30 November
   2026).* A pocket's floor round a side is a face of its own, where it
   took nothing: flat, its depth in from the plane touching the side along
   the line through its point; made as with that point at the side's
   frame's first axis's angle (out of a bore, half a turn round), where the
   outline's first axis round the side, the side's axis across its way
   out, is the frame's second axis's way, then turned with the side about
   its axis to its own angle, as a turned item's faces are moved (the
   solver's `_side_numbered`, by the pocket's own `floor` on that plane;
   the judge's `round_floor`, by `_pocket_floor`). What goes on it is
   placed along its own `u` and `v`, as on a turned item's face. The
   material under the plane is read along each line square to it through
   the side's section (`Across`, the solver's and the judge's own): from a
   solid rod's, `R + sqrt(R^2 - s^2)`, `s` round the side from its point;
   over a tube's bore, `R - sqrt(r^2 - s^2)`; out of a bore,
   `sqrt(R^2 - s^2) - r`; the floor's is that less its depth (a `Less` of
   it), the least under an outline at its farthest round the side (over a
   bore, its nearest), the most at its nearest (its farthest). Into a
   round-ended tab's end or a hollowed body's side, up to a face round the
   side of what stands on a turned or leaning item's face (its depth found
   where it is moved to, after), or into a tube's from outside where the
   floor is over the bore and past it round the side
   (what is cut into it would come out into the bore and through the far
   wall at once), it takes nothing, for now. The planner, the oracle and
   the compiler already made and held what is on a moved face (its sizes
   and place by face accounting, as on a turned item's). The generator
   keeps a blind rectangular or round pocket's floor round a rod's side, or
   a tube's over its bore (`_RoundFloor`), and now and then, from a stream
   of its own, puts a hole into it (`_onto_round_floor`): blind, or right
   through at its middle round the side. Of seeds 0 to 499, 21, 67, 95,
   140, 248, 289, 402 and 485 change, each passing the exit harness. Tests: `tests/test_v2_plan_roundfloor.py`
   (right through the shaft from a floor at 90, 5 deep at 30, into a tube's
   bore at 45, out of the bore at 200, a boss on a floor, a pocket in one:
   placed alike, as deep, built and judged, the second kernel agreeing, a
   millimetre short caught; deeper than the material asked about; over a
   bore and past it said; the generator's own shape, placed where drawn).

18. *More on a cone: right through its side and on through the end it
   stands on (designed and built 30 November 2026).* A hole right through a
   cone's side whose tool reaches past the end the cone stands on goes on
   through that end and what it stands on, where it was UNABLE, where all
   of it leaves the cone so: the ellipse its circle crosses that end's
   plane in (`r / cos` along its lean from where its axis does, `cos` its
   tilt's from the face's normal) within the end's circle. Then along its
   axis to that plane, and on through the face's material as a leaning cut
   right through it goes from where its axis meets it (the solver's
   `_through_standing_cone`, by `through_in`; the judge's, by
   `_leaning_through`, or `(T + r sin) / cos` where the same material is
   under all the face): 45.70 into a cone 24 across at its foot, 8 at its
   top and 25 long on a plate 8 thick, 3 across at 160 degrees 8 mm under
   its middle, `4.5 / sin + (8 + 1.5 cos) / sin` (`sin` its half angle's).
   Some of it out of the far side and some on through that end, or on into
   a face that isn't flat or is moved, or where the material under all it
   crosses isn't the same, it is UNABLE, for now; out of what it stands
   on's far face under what stands there is asked about, as of a dome
   standing there (`_check_standing_dome_exit`). The planner already
   carried a cone's tool past where the solver found it out all across. The
   generator, where it would send a hole on a cone's side right through
   (`_right_through_now_and_then`), now does so on a cone standing on a
   level face too, where all of it goes on through its foot and that face,
   out across that's far face (`_on_through_foot`; `_Cone.host`): of seeds
   0 to 499, 392 changes, passing the exit harness. Tests:
   `tests/test_v2_plan_conethrough.py` (on through its foot at 160 and at
   30, and through a cone hanging under the plate: placed alike, as deep,
   by hand, built and judged, the second kernel agreeing, a millimetre
   short caught; some each way said and refused; out of the plate's
   underside under a boss asked, beside it not; the generator's own shape
   through a cone standing on a block, placed where drawn, some each way
   not drawn).

19. *More on a round side: right through a tab's round end, on down the tab
   (designed and built 30 November 2026).* A hole, a keyway or a pocket
   right through a round-ended tab's end that reaches the tab's foot first
   (near its tip) goes on down the tab, through its foot and what the tab
   stands on, where it was UNABLE, where all of it reaches the foot within
   the tab: its axis meets the foot's plane `behind |tan a|` off the tab's
   middle (`a` its angle off the half's middle), its edges `r / cos a`
   either way along its lean from there, within the end's radius. Then
   along its axis to that plane, `(behind + R cos a) / cos a`, and on
   through the face's material as a leaning cut right through it goes from
   where its axis meets it, `(T + r sin a) / cos a` through a slab `T`
   thick (the solver's `_through_tab_foot`, by `through_in`, a keyway's or
   a pocket's half size along the tab's thickness ``across`` its lean; the
   judge's `_tab_down`, by `_leaning_through`): 22 into a tab 14 long and
   12 wide on a plate 8 thick, at its tip. Some of it out of the tab's side
   and some down it, or on into a face that isn't flat or is moved, or
   where the material under all it crosses isn't the same, it is UNABLE,
   for now. The planner already carried a tab's end's tool past where the
   solver found it out all across. The generator, where it sends a hole,
   a keyway or a pocket right through a tab's round end, now goes on down
   the tab where the solver would (`_Round.down_the_tab`), all of it into
   the foot by the gap, out across the far face of the level face the tab
   stands on (`_Round.host`, `_out_of_tab_foot`): of seeds 0 to 499, 209
   (a pocket), 271, 307 and 436 change, each passing the exit harness. Tests:
   `tests/test_v2_plan_tabendmore.py` (a hole at 30 and at its tip, a
   keyway at its tip, a pocket at 20, on down the tab: placed alike, as
   deep, by hand, built and judged; some each way said and refused; the
   generator's own shape on down the tab, placed where drawn).

20. *More on a round side: a pocket's floor round a hollowed cylinder
   (designed and built 30 November 2026).* A pocket's floor round a
   hollowed cylinder's side takes things, where it took nothing (part 17):
   its side is bored only along its hollow, its inner side's stretch
   (`Across.span`, the solver's and the judge's): under a footprint all
   along the hollow, as over a tube's bore; all past it, as a solid rod's;
   some each way, its least over the hollow, and right through refused
   (what is cut into it would come out into the hollow and through the far
   wall at once), and the floor itself, some over the hollow and some
   past its end, takes nothing, as a tube's floor over its bore and past it
   round the side. Out of a hollow, a pocket's floor takes things as out of
   a tube's bore. The generator keeps a pocket's floor round a hollowed
   cylinder's side where it is over the hollow all along by the gap, and
   puts a hole into it as on a tube (its hollow's shell kept out of what
   the hole is held clear of). Of seeds 0 to 499, 86 changes, passing the
   exit harness. Tests:
   `tests/test_v2_plan_roundfloor.py` (right through a floor into the
   hollow, 1.5 deep: placed alike, as deep, built and judged; over the
   hollow and past its end said; the generator's own shape).

21. *More on a ball and a cone: right through what stands there (designed
   and built 30 November 2026).* A hole right through the far face of a
   boss or a post standing on a ball's surface or a cone's side, on its
   axis, goes through the item's height to where it stands and on through
   the ball or the cone as a hole there along that axis goes, where it was
   UNABLE (steps 1 and 2 held the material under the far face as the least
   over all of it, no through's way out): across a free ball, `2R`; out of
   a dome's flat face, `R + r cot(latitude)`; on through what a dome or a
   ball stands on (part 12, part 16); out of a cone's far side or a free
   end, or on through the end it stands on (part 18). `r` is the hole's
   radius, or a cut's reach round its point (the solver's and the judge's
   `_through_curved_far`). Off the item's axis, through another face of
   it, through a face of what stands on it, or leaning, it is UNABLE, for
   now. The generator keeps the far face's ball or cone, the item's point
   and way there and its height (`_Flat.far_of`), and now and then sends a
   blind hole just drawn alone on its axis right through
   (`_through_far_now_and_then`, `_through_curved_far`): out across the
   dome's flat face or what it stands on, or a free ball's far side clear
   of all else on it; an impossible part is never made of one (off its
   axis or in a row it isn't drawn: generated part 10's). Of seeds 0 to
   499, 100 changes, passing the exit harness. Tests: `tests/test_v2_plan_curvedfar.py` (on a dome at
   latitude 50 and at its pole, on a free ball, on a ball standing on a
   block, on a cone: placed alike, as deep, by hand, built and judged, the
   second kernel agreeing, a millimetre short caught; the generator's own
   shape); `tests/test_v2_plan_ballfar.py` and
   `tests/test_v2_plan_conefar.py` (off its axis, or on what stands on it,
   said and refused).

22. *More on a ball: a hollowed ball's surface (designed and built 30
   November 2026).* A hollowed ball's or dome's surface takes what a
   ball's surface takes, where it took nothing (shell.md; place.md, "On a
   ball's surface"): its wall is the material under it, and what goes
   there goes only where all of it is over the hollow, every line of it
   along its axis meeting the hollow's sphere, `R - t` round the centre,
   over a sealed dome's floor (`BallFace.into_hollow`, the judge's
   `RoundBall.into_hollow`: its line nearest the rim, `r` off its axis,
   meets that sphere `sin(latitude) sqrt((R - t)^2 - r^2) - r
   cos(latitude)` over the flat face, no lower than the floor). A hole
   there is blind, no deeper than the wall on its axis, `t`, or right
   through into the hollow all across, `R - sqrt((R - t)^2 - r^2)` (3.09
   into a dome 50 across hollowed 3 thick, a hole 4 across); through the
   next face, the preview finds the same. A boss's or a post's foot is in
   the wall, the material under its far face its height and the wall, and
   a hole right through its far face on its axis goes on into the hollow
   so (the solver's and the judge's `_through_curved_far`). Near a sealed
   dome's rim, where it would meet the floor or the wall over it first, it
   is UNABLE, for now. The generator keeps a hollowed dome's surface
   (`_Ball.inner`, `_Ball.floor`; draw/sphere.py), where it dropped it,
   and draws a hole, a boss or a post there all over the hollow by the gap:
   blind into the wall, or right through into the hollow; the hollow's own
   shell kept out of what they are held clear of. Of seeds 0 to 499,
   164, 191 and 288 change, each passing the exit harness. Tests:
   `tests/test_v2_plan_hollowball.py` (right through a sealed and an open
   dome, a hollowed ball, a circle of three, 2 into the wall, right through
   and 7 into a boss's far face: placed alike, as deep, by hand, built and
   judged, the second kernel agreeing, a millimetre short caught; near the
   rim said; deeper than the wall asked; the generator's own shape).

23. *More kinds on a ball: a pocket (designed and built 30 November
   2026).* A pocket goes on a ball's or a dome's surface, where it was
   UNABLE (pocket.md, "On a ball's surface"): placed as a hole there is,
   by a latitude and an angle round the pole, or a circle of them, as at
   the pole and then moved; its outline on the plane touching the ball at
   its point, its length round the pole and its width along its meridian
   (a post's), or a circle, a hexagon or its own outline; in along the
   radius to a flat floor. Its depth fits in the least material under its
   outline, as a hole's does by its outline's reach `rho`; no deeper than
   the ball falls away under that reach, `R - sqrt(R^2 - rho^2)`, its
   floor would come out of the ball, which is asked about. Right through,
   it goes as a hole `rho` round does: across a free ball, out of a dome's
   flat face, on through what a dome or a ball stands on, or into a
   hollowed one's hollow. Its floor, `bottom`, takes things: made at the
   pole on that plane and moved with it (the solver's `_ball_numbered`,
   the judge's `after_cut` on the plane, `_ball_plane_under`), the
   material under it held as the least under the plane over all its
   outline, as under the far face of a boss there, less its depth; right
   through it on its axis a hole goes on as from that plane (part 21's
   `_through_curved_far`, its height the floor's depth back). The planner
   cuts it at the pole as a turned outline is, on the standard plane there
   (`_ball_pocket`, by `turned_cut`; its axes seen swapped where the
   pole's way names them so; a round one as a hole is, a cylinder, its
   seam turned off its meridian: drawn as a circle, its seam would run
   through where it comes out of a dome's flat face, generated part 196),
   then moves it; the oracle's `flat_cut_node` takes it from that plane,
   and its floor's edge, rounded, is round its outline on its floor, found
   at the pole and moved with it (`flat_cut_chains`). The generator, now
   and then from a stream of its own, draws a rectangular pocket, its
   corners rounded now and then, or a round one, in the place of a blind
   hole on a ball's surface that the streams sending one on left blind
   (`_pocket_now_and_then`; `_on_ball`, its reach as a hole's radius), and
   now and then, one alone, right through. Of seeds 0 to 499, 100, 148,
   164, 178, 210, 282, 328, 406, 492 and 499 change, each passing the exit
   harness. Tests:
   `tests/test_v2_plan_ballpocket.py` (3 deep on a dome at latitude 50, a
   round one at its pole, a hexagonal one, right through a dome, a free
   ball, a ball standing on a block and a hollowed dome, a hole into its
   floor and right through it: placed alike, as deep, by hand, built and
   judged, the second kernel agreeing, a millimetre short caught; too
   shallow and too deep asked; the generator's own shape).

24. *More kinds on a cone: a pocket (designed and built 30 November
   2026).* A pocket goes on a cone's side, where it was UNABLE (pocket.md,
   "On a cone's side"): placed as a boss or a post there is, by a position
   along the axis and an angle round it, or a circle of them, as at the
   frame axis at or below its angle, cut in as into the plane square to the
   radius there, then leaned with the slope and turned round the axis with
   it; its outline on the plane touching the side along its slope through
   its point, its length round the cone and its width up its slope (a
   post's), or a circle, a hexagon or its own outline; in along the normal
   to a flat floor. Its depth fits in the least material under it, by its
   outline's reach; no deeper than the side falls away under its edges
   round it, where the cone is narrowest under it (`cone_sag`; up its slope
   the side is straight), its floor would come out of the cone, which is
   asked about. Right through, it goes as a hole as wide as its reach does:
   out of the far side or a free end, or on through the end it stands on.
   Its floor takes things, made at the frame axis and moved with it (the
   solver's `_cone_numbered`, the judge's `after_cut` on the plane there),
   the material under it held as the least under the plane over all its
   outline, less its depth; right through it on its axis, a hole goes on
   through the cone (`_through_curved_far`). The planner cuts it at the
   frame axis as on a ball (`_ball_pocket`) and moves it; the oracle and the
   rounding of its floor's edge as on a ball. Through the next face, on a
   ball or a cone, it is found along its own outline's axes moved with it:
   the preview's (`forge_occ.resolve._comes_out`) and the judge's
   (`_next_outlined`, which `_next_floored` round a side now calls). The
   generator, now and then from a stream of its own, draws a pocket in a
   blind hole's place on a cone's side too (`_pocket_now_and_then`;
   `_on_cone`), blind or now and then right through. Of seeds 0 to 499,
   24, 253, 356, 373, 445, 448 and 476 change, each passing the exit
   harness. Tests:
   `tests/test_v2_plan_conepocket.py` (3 deep at 30, 0 and 135 degrees, a
   round one, a hexagonal one, a circle of three, right through, right
   through a cone standing on a block, a hole into its floor and right
   through it: placed alike, as deep, by hand, built and judged, its rim and
   its floor's edge rounded, the second kernel agreeing, a millimetre short
   caught; through the next face as the preview finds it; too shallow and
   too deep asked; the generator's own shape);
   `tests/test_v2_plan_ballpocket.py` (on a ball off the block's middle,
   and through the next face, too).

25. *More on a cone: a hollowed cone's side (designed and built 30 November
   2026).* A hollowed cone's side takes what a cone's side takes, where it
   took nothing (shell.md, "cone"; place.md, "On a cone's side"): its wall
   is the material under what is cut there, which goes only where all of
   it is over the hollow. The hollow's side is parallel to the cone's,
   `t` in, so in the plane through a cut's point and the axis its lines
   meet it `t` in, `t sin` of the half angle on along the axis, its edges
   up and down the slope the farthest along it: within the hollow's
   stretch, clear of its ends' walls (`ConeFace.into_hollow`, the judge's
   `RoundCone.into_hollow`; nearer an end it is UNABLE, for now). Blind,
   no deeper than `t`; right through, into the hollow all across, as far
   as the most of its lines' ways in, off that plane a little deeper, the
   most on its rim (the hollow is convex): found round the rim every
   degree and then by thirds about the most, the solver's through its
   hollow's own cone (`ConeFace.inner`, `entry`), the judge's by the
   quadratic along each line (`hollow_through`). What stands there has its
   foot in the wall, and a hole right through its far face on its axis
   goes on into the hollow so (`_through_curved_far`). The generator keeps
   a hollowed cone's side (`_Cone.wall`, `_Cone.hollow`), where it dropped
   it, and draws on it as on a cone's, all of a cut over the hollow by the
   gap, blind or right through into it (`_Cone.hollow_through`), the
   hollow's own shell kept out of what it is held clear of. Of seeds 0 to
   499, 45, 50, 133, 162, 189, 212, 314, 335, 379, 471 and 473 change,
   each passing the exit harness. Tests:
   `tests/test_v2_plan_hollowcone.py` (a hole right through at 30 and at
   200 with its ends open, 2 deep, three 2 deep, a pocket right through
   and 2 deep, right through a boss's far face: placed alike, as deep, by
   hand (halving along each of a thousand lines round the rim), built and
   judged, the second kernel agreeing, a millimetre short caught; near an
   end said; deeper than the wall asked; the generator's own shape).

26. *What goes on a pocket's floor on a ball or a cone (designed and built
   30 November 2026).* A pocket's floor on a ball's surface was named along
   the pocket's own axes there, its length round the pole first: on a ball
   whose pole is +z, (y, x). Faces facing the same way share their axes
   (FACE_AXES), which what stands on one keeps to, so a boss standing on
   such a floor stopped the solver (an assertion in `_standing`). It is
   named along the part's axes for its way now, the pocket's length along
   the second of them where they run so (the solver's `_seen_swapped`, its
   sizes, corners, outline and where it is on the plane swapped with them;
   the judge's, its outline mirrored, its sides run the other way); on a
   cone's side the pocket's axes already were. The generator puts things on
   such a floor (`_ball_floor`, `_cone_floor`: named so, oriented as the
   solver moves it, the material under it the least under the plane over
   all the pocket's outline less its depth, a hole right through it on its
   axis going on as from the plane, `far_of`), as on a turned item's far
   face. Of seeds 0 to 499 none change: what it draws there fits rarely,
   most floors too small for it.
   Tests: `tests/test_v2_plan_ballpocket.py` (a boss on its floor, the
   floor's axes the part's; a hole into a hexagonal one's floor; the
   generator's hole into its floor and right through it, a boss on it);
   `tests/test_v2_plan_conepocket.py` (the generator's, likewise).

27. *More kinds on a ball and a cone: a slot (designed and built 30 November
   2026).* A slot goes on a ball's or a dome's surface and on a cone's side,
   where it was UNABLE (slot.md, "On a ball's surface", "On a cone's side"),
   as a pocket there does: placed so, its outline on the plane touching the
   ball at its point (the side along its slope through its point), cut in
   square to it to a flat floor, its ends round or square. `along` names the
   way it runs as round a side: the ball's pole's axis (the cone's), along
   its meridian (up its slope); either other axis, round the pole (the
   cone), whichever it is (a circle of them round a cone crosses the frame
   axes, and at each a different one of the two runs round it). Each
   program draws its outline along the axes it runs
   along, the first round the pole and the second along the host's axis,
   and reads them as its copy's (the solver's and the judge's
   `_runs_round`; the oracle's `flat_cut_node`, given them; the planner's
   `_ball_slot`; the generator's `_drawn_on_curved`). Its depth fits as a
   pocket's, by how far its outline reaches (half its length with round
   ends, to a corner with square ones); no deeper than the ball (the side)
   falls away under that, it is asked about; right through, it goes as a
   hole as wide as its reach. Its floor takes nothing (slot.md, "Faces"),
   and its rim is rounded or chamfered as a pocket's there is. ``u`` and
   ``v`` name a flat face's own axes, and on a ball's surface are a fault
   now too, as round a side or a cone's (`_names_fit`). The planner's pocket
   and slot there are one way now (`curved_cut`, on `curved_plane`). The
   generator, now and then from a stream of its own, draws a slot in the
   place of a blind hole on a ball's surface or a cone's side that the
   streams before it left a hole (a pocket's among them:
   `_slot_now_and_then`), as wide as the hole, along the host's axis or
   round it, and now and then, one alone, right through. Of seeds 0 to 499,
   13, 68, 119, 133, 142, 172, 178, 395, 456 and 492 change, each passing
   the exit harness. Tests: `tests/test_v2_plan_curvedslot.py` (along a
   dome's meridian, round its pole by x and by y, square-ended, right
   through a dome, a free ball, into a hollowed dome's hollow; up a cone's
   slope, round it, right through it: placed alike, as deep, by hand, built
   and judged, its rim rounded, the second kernel agreeing, a millimetre
   short caught; built, air along the way it runs and material across it,
   the ways worked out by hand; too shallow and ``u`` said; the generator's
   own shape).

28. *More on a round side: a pocket's floor over a tube's bore and past it
   (designed and built 1 December 2026).* A pocket's floor round a tube's
   side wider round it than the bore (a flat on a thick-walled hollow
   shaft), or round a hollowed cylinder's over its hollow and past its
   end, takes things, where it took nothing (pocket.md, "Round a side"):
   each line under it is read as it is, over the bore to it and past it
   across the section (`Across`, as before). A blind cut into it fits in
   the least under its outline, which is at an end of its run round the
   side (the material grows to the bore's edge, then falls away). Right
   through goes as far as the most where all of it is over the bore or all
   past it; where some of it is over the bore and some past it, it would
   come out into the bore and go on through the wall at once, out of the
   part all across nowhere, and is UNABLE (V2-gaps.md: depth by geometry,
   4b.1): the solver's `across_astride`, said where the copies are found;
   the judge's `_over_bore_and_past`. The generator keeps such a floor
   (its edge clear of the bore's by the gap), and what it draws into it
   right through is all over the bore (`_RoundFloor`: past the bore its
   lines are read across the section). Of seeds 0 to 499, none change (a
   pocket wider round a tube than its bore is drawn rarely).
   Tests: `tests/test_v2_plan_roundfloor.py` (a thick tube 30 across with
   a 12 mm bore, a pocket 16 round it and 4 deep: a hole 2 deep at its
   floor's middle and over the bore's edge, right through into the bore
   from its middle and, 1.5 across, out of the tube's far side 7 round from
   it; a hole 1 deep in a hollowed cylinder's floor over its end's wall and
   its hollow: placed alike, as deep, by hand, built and judged; right
   through over the bore and past it said and refused; the generator's own
   shape).

29. *More kinds on a ball and a cone: a rib and a tab (designed and built 1
   December 2026).* A rib or a tab stands on a ball's or a dome's surface
   and on a cone's side, where it was UNABLE (rib.md, tab.md; place.md, "On
   a ball's surface", "On a cone's side"), as a post there does: placed so,
   as at the ball's pole (the cone's frame axis at or below its angle),
   its foot carried into the ball (the cone) and following its curve, then
   moved; a tab's end square or round. What it runs along (a rib's
   `along`, a tab's `thickness_along`) is named as a slot's there: the
   host's own axis, along its meridian (up its slope: a fin); either other,
   round it. Each program reads the item so named by its copy's own axes
   there, once (the solver's and the planner's `curved_named`, the judge's
   and the oracle's `forge_checks.place.curved_named`): the slot's outline
   (step 4's twenty-seventh part) now so too, where it was drawn along axes
   named for it. Its far face and its sides from its point out take
   things as a post's do; a round end takes nothing yet. The judge's tab
   rises by its length (`rise`), as the solver's does; the planner's round
   section turned an eighth on a ball or a cone is a boss's
   (`round_section`), not any that isn't a box (a round-ended tab's isn't);
   the oracle's round-ended tab stands from the plane through the ball's
   centre (from as deep as its foot goes on a cone), outside it. The
   generator, now and then from a stream of its own, stands a rib or a
   square-ended tab in the place of a post just drawn on a ball's surface
   or a cone's side (`_rib_now_and_then`), along the host's axis or round
   it. Of seeds 0 to 499, 45, 50, 62, 128, 207, 261, 282, 288, 291, 311,
   314, 323 and 354 change, each passing the exit harness. Tests: `tests/test_v2_plan_curvedrib.py`
   (a rib along a dome's meridian and round its pole, a tab its thickness
   along and round, a round-ended tab, a hole into a rib's far face; a fin
   up a cone's slope, a rib round it, four fins round it, a tab, a
   round-ended tab: placed alike, built and judged, the second kernel
   agreeing; built, material along the way a rib runs and air across it, a
   tab's across its thickness and along its width, the ways worked out by
   hand; ``u`` said; the generator's own shape).

30. *More kinds round a side, on a ball and a cone: a block and a cylinder
   (designed and built 1 December 2026).* A block or a cylinder (a body)
   stands round a round side, on a ball's or a dome's surface and on a
   cone's side, where it was UNABLE (block.md, cylinder.md; place.md,
   "Round a side", "On a ball's surface", "On a cone's side"): a block as a
   post there does, a cylinder as a boss does, its axis out along the
   radius (an `axis` given is that one, or a fault), its foot carried into
   what it stands on and following its curve; its far face and its sides
   from its point out take things as theirs do (a cylinder's far face is
   its `+end`: each program's `far`). Hollowed there it waits (the
   solver's `_standing`: a body is hollowed standing on a flat face, for
   now), and a lean, a second direction or a start off its face is a
   fault there, as for a post. The solver reads what a body adds as what it
   makes solid (`entry.solid`, where it read `adds`); the judge no longer
   refuses a body round a side in `_standing`, its kinds held by
   `goes_round_side` and `goes_on_ball`; the planner's cylinder is a round
   section (`round_section`), its prism round a side as a boss's, and a
   body on a curved face stands as what stands there does
   (`BodyPlan.tool`). A block's or a post's joint with a ball rounded was
   held by OpenCascade 2.9e-3 mm loosely and refused, as the after-check
   refuses anything looser than 1e-4 mm (V2-stage3.md, 8.1): a fillet
   that loose is made again with its surfaces and curves approximated to
   1e-8 mm, and kept where that holds it closer (`forge_occ.make._CLOSER`:
   none so is loose). The generator, now and then from a stream of its own,
   stands a block in the place of a post and a cylinder in the place of a
   boss just drawn on a ball's surface or a cone's side
   (`_body_now_and_then`, `_as_body`), and round a rod's side
   (`_round_body_now_and_then`). Of seeds 0 to 499, 27 change, each
   passing the exit harness; a fuzz of this part (blocks, cylinders, posts
   and bosses round rods and tubes, on balls and cones, hollowed or not,
   holes into their far faces): 219 parts of 286 seeds drawn, every one
   solved where drawn, judged, built and graded as its own shape. Tests:
   `tests/test_v2_plan_curvedbody.py`
   (a block and a cylinder on a dome, a cone and a rod, three round a cone,
   a block round a tube; holes into a cylinder's far end, a block's far
   face, a block's side and a cylinder's round side; on a hollowed dome,
   cone and rod; a block's and a post's joint with a dome rounded: placed
   alike, built and judged, the second kernel agreeing; built, material
   round the way a block's length runs and air along its width, a
   cylinder's within its radius, the ways worked out by hand; hollowed,
   leaning, a second direction, a start and an axis across said; the
   generator's own shape).

31. *Roundings of what stands round a side, on a ball and on a cone, and
   a rounding as big as fits (designed and built 1 December 2026).* A fuzz
   of roundings and bevels of what stands round a rod's or a tube's side,
   on a ball and on a cone (a block, a post, a cylinder, a boss, a rib, a
   tab; hollowed hosts or not; each edge set), 200 drawn: nine failed to
   build, each a part the spec accepted.
   - *A bevelled joint* (a post's with a rod and with a ball, a tab's with a
     hollowed cone): OpenCascade's chamfer held it 4e-4 to 1.9e-3 mm
     loosely, or made none. A fillet or a chamfer made looser than the
     after-check takes (V2-stage3.md, 8.1), or not made, is made again
     approximated closer (`forge_occ.make._CLOSER`, in turn); a chamfer by
     OpenCascade's own chamfer builder, which its wrapper gives no
     tolerances to (`_Chamfer`, read as the wrapper reads it).
   - *A box's vertical edges on a cone rounded* (20.5 degrees round):
     OpenCascade's fillet on the part made an invalid solid. Round a side,
     on a ball and on a cone, the vertical edges are rounded early, on the
     item's own prism (V2-stage4.md, 5.5), its tool being that prism less
     what it stands on.
   - *A round-ended tab's top or vertical edges*: each runs on smoothly into
     the other, and no construction rounds some of them and stops there
     (on a flat face as well): UNABLE, said by the spec
     (`checks.tab.edges_missing`), where it was a gap at the build.
   - *A rounding as big as fits* (a rib's top rounded half its thickness, a
     tab's): it takes all of a face beside its edges, which OpenCascade
     doesn't make, or the judge can't read a size by the face that went (a
     hole's rim bevelled its whole depth, a tube's end rounded half its
     wall, a pocket's floor its whole depth, a dome's rim its radius, a
     boss's joint its height: tried on a flat face, each failed). It is
     UNABLE now (`checks._common.check_rounding`) but where the shape it
     leaves is a whole one, each tried and made (each kind's
     `rounds_whole`): a box's, a rib's or a tab's vertical edges rounded
     (its ends round), a rod's or a cone's end rounded or bevelled whole
     where its length leaves some of its side, a round pocket's floor (a
     bowl) and a rounded corner's floor. Within 0.05 mm of it, a rounding
     leaves a sliver of a face too narrow for the judge's points (a rod's
     end bevelled 2.99 mm of its 3: its size's face unread): it is asked
     about (`SLIVER`). The gaps register's scan finds a problem of kind
     UNABLE too now, as it says it does (`tests/test_v2_gaps.py`).
   The fuzz made again on this, 400 drawn: 352 built and judged, the other
   48 said (a round-ended tab's edges, a rounding as big as fits, a
   rounding that doesn't fit, a rib's `along` across the side), none
   failing. Its CI (035e14d) read the rule too wide at a joint: a bar's
   joint with the post under it rounded all down the post's side, which a
   test of the third blind review holds made, was said. At a joint, as big
   as fits is made (a block's, a post's, a cone's, a rib's or a tab's
   rounded, each tried and made), but round a boss, a cylinder or a tube
   (their straight round side gone, OpenCascade makes none) or bevelled
   round a rib or a tab (each kind's `joint_whole`).
   Tests: `tests/test_v2_plan_curvedrounding.py` (the four bevelled joints
   and the two boxes on a cone as the fuzz drew them: accepted, built and
   judged, made on the part or early; a round-ended tab's edges said, on a
   ball and on a flat face, its joint not);
   `tests/test_v2_plan_wholerounding.py` (ten as big as fits said, seven
   made, three slivers asked about, a little less made);
   `tests/test_v2_occ_ops.py` (a chamfer by its own builder reads as its
   wrapper's: its solid, its contours, what it modifies, removes and
   generates).

32. *More bodies round a side, on a ball and a cone: a tube and a cone
   (designed and built 1 December 2026).* A tube stands round a round
   side, on a ball's or a dome's surface and on a cone's side, and a cone
   on a ball's or a dome's surface, where they were UNABLE (tube.md,
   cone.md; place.md), as a cylinder there does, its axis out along the
   radius, its foot carried into what it stands on and following its
   curve: a tube's bore open down to what it stands on (which shows
   there), a cone's foot as wide as its base. Round a side and on a cone's
   side, straight along their axis, a cone's foot's rim would touch them
   there, where its foot has no height: a fuzz's part had two of its edges
   touching where they weren't joined (the judge's topology), and it
   waits there (UNABLE: the solver's ``on_cone``, the judge's
   ``goes_on_cone``). Its far end (`+end`: a tube's ring, a cone's top,
   none where it comes to a point) and a tube's side from its point out
   take things as a cylinder's do; a tube's bore and a cone's side take
   nothing there, nor does a cone's far end wider than its base, its rim
   over its own flare, not over what it stands on (each program's
   `far_over_foot`). Hollowed it waits, as a cylinder there does. The
   judge's tube and cone rise by their length (`rise`); the oracle's tube
   is its rod less its bore's, each outside what it stands on, and its
   cone itself with its foot carried; the planner's tube and cone are
   round sections (`round_section`), its prism a tube's rod less its bore,
   a cone's foot carried under it, and a round section's foot on a cone's
   side as wide as `foot_radius` (a tube's outside). The generator, now
   and then from the stream that makes a boss a cylinder there (part 30's
   `_body_now_and_then`, `_round_body_now_and_then`), makes one 3 mm
   across or more a tube, its bore half as wide, or on a ball a cone, its
   top half as wide (`_as_body`), drawn as a cylinder there is (each
   kind's `foot_radius`, `standing_truth`, `far_end`, `side_is_round`).
   Of seeds 0 to 499, 24, 142, 148, 196 and 403 change, each passing the
   exit harness. A fuzz of this part (tubes and cones round rods and
   tubes, on balls and cones, hollowed hosts or not, holes into their far
   ends): 103 parts of 300 seeds drawn, every one solved where drawn,
   judged, built and graded as its own shape, the cone whose rim touched
   a cone's side said where it was drawn.
   Tests: `tests/test_v2_plan_curvedtube.py` (a tube and a cone on a dome,
   one come to a point, one wider at its top; a tube on a cone, three
   round a cone, round a rod and a tube; holes into a tube's ring and a
   cone's top; a tube on a hollowed dome: placed alike, built and judged,
   the second kernel agreeing; built, material in a tube's wall and air in
   its bore, a cone's within its taper, the ways worked out by hand; a
   flared cone's far end, a hollowed cone, and a cone round a rod and on a
   cone said; the generator's own shape).

33. *A ball round a side, on a ball and a cone; a dome on a ball; what
   stands there has no base (designed and built 1 December 2026).* A ball
   stands round a round side, on a ball's or a dome's surface and on a
   cone's side, where it was UNABLE (sphere.md; place.md), its centre on
   its point, its lower half in what it stands on: what of it is outside
   that is joined to it (the oracle's `outside_host`, the planner's tool
   less what it stands on), so it fills no hollow of it, nor a tube's
   bore. A dome stands on a ball's or a dome's surface as a boss does, its
   flat face's disc carried into the ball and following its curve. A cone's
   base's rim or a dome's flat face's lies on the plane touching what it
   stands on at its point: round a side and on a cone's side, straight
   along their axis, it would touch them there, where its foot has no
   height, and it waits there (UNABLE, `_RIM_ON_STRAIGHT`: each program's
   `rim_on_straight`, the solver's, the judge's and the generator's; the
   solver's and the judge's lists of what goes there now name cones and
   balls, and not a cone there is said so). Its surface takes nothing
   there, and hollowed it waits, as a cylinder there does. The planner
   makes the ball with its poles along its way out (four balls round a rod:
   the one at 90 degrees, made about z, had its seam running along the
   rod's cut, tangent to it, and was held 1.3e-3 mm loosely), and names a
   cone's and a dome's carried foot's side its side: its joint with the
   ball is round its foot (a cone's joint on a dome, rounded, had found no
   edges, part 32's gap). The oracle reads a dome's ball there by its cap
   alone (`forge_checks.shapes.Ball.cap`): its rim runs on into its foot's
   side, tangent to it, and the ball's points just under the rim were read
   as on the part's surface, within `OFF`, a hair past the judge's
   tolerance from the side built there (a fuzz's part).
   What stands round a side, on a ball or on a cone has its foot carried
   into it: it has no base, nor edges round one (edges.md). Its `bottom`
   edges are asked about, as a body's standing wholly on a face are
   (`checks._common.base_edges_missing`); a cylinder's, a cone's or a
   dome's were a planner's error (a KeyError), a block's a gap. An edge
   set that holds them (`both`, `all`, a tube's `outer` or `bore`) rounds
   the rest, as on a face (the planner's `Chain.carried`). A cone's foot's
   side, carried down to the ball, meets its own side at a crease round its
   base: a rounding of its joint runs up that side no further than it is
   high at the least, less 0.05 mm (`checks._common.foot_band`, each
   kind's `creased_foot`); a 1 mm one on a cone 8 across on a dome 50
   across (0.322 mm) was a gap, and waits now (UNABLE), 0.2 mm made.
   The generator, now and then from the stream that makes a boss a body
   there, makes a boss it leaves so a ball of its diameter, or on a ball a
   dome (`_as_ball`), drawn centred on its point, its lower half in the
   material it stands on (each kind's `foot_depth`), or a dome as a boss
   is; never a cone or a dome round a side or on a cone (`rim_on_straight`).
   The exact model a part is graded by makes a whole ball OpenCascade's own
   (`tests/v2_truth_occ.py`): its revolution's two faces, fused with a cone
   it stood on, left the cone as it was, unwarned (a fuzz's part).
   Of seeds 0 to 499, 0, 24, 76, 78, 156, 163, 169, 191, 199, 230, 270,
   279, 325, 328, 329, 369, 379, 397, 445, 450 and 453 change (a boss there
   a ball now and then), each passing the exit harness. A fuzz of this part
   (balls and domes round rods and tubes, on balls and cones, hollowed
   hosts or not, a hole into what they stand on before or after them): 198
   parts of 300 seeds drawn, every one solved where drawn, judged, built
   and graded as its own shape; two had failed, before the dome's cap and
   the exact model's ball.
   Tests: `tests/test_v2_plan_curvedball.py` (a ball on a dome, a cone, round
   a rod and a tube, three round a cone, four round a rod, on a hollowed
   dome and cone, a dome on a dome, joints rounded and bevelled, a
   cylinder's both ends, a block's every edge and a tube's bore's rims on a
   dome: placed alike, built and judged, the second kernel agreeing; built,
   material within the ball and the dome's hollow air where it would reach,
   the ways worked out by hand; a dome round a rod and on a cone, a hole
   into a ball there, a hollowed ball, a ball as wide as the rod and the
   bottom edges said; the generator's own shape, a dome round a rod not
   drawn); `tests/test_v2_plan_curvedtube.py` (a cone's joint rounded up
   its foot's side made, past it said); the unable tests that named a ball
   (`test_v2_plan_ballsurface.py`, `test_v2_plan_coneside.py`,
   `test_v2_plan_ballpocket.py`, `test_v2_plan_conepocket.py`,
   `test_v2_spec_review5.py`) name an extrusion or a dome round a rod now.

   **What 422df88's exit pairs found** (10,000 seeds, against main's
   318595b): nineteen parts failed there that main's code passed, and
   nineteen that main's failed passed.
   - Thirteen parts' impossible parts (1720, 2050, 2130, 2810, 3090, 3490,
     3740, 4750, 5770, 8300, 9100, 9620, 9780) were a KeyError: the cut
     the generator chose to misplace was a hole into a pocket's floor round
     a rod's side, which is no flat face of the part's. It chooses among
     cuts on flat faces only (`generator.impossible`).
   - 1534: a hole through the next face from a pocket's floor on a dome
     came out into an earlier hole's way through the next face, which the
     preview had made as deep as the material under its mouth, not yet
     found: 2.5 mm short of where the judge's oracle found it. The preview
     finds each in turn as the part is made, on what is made before it with
     those before it found (`forge_occ.resolve.resolve_draft`).
   - 3202: a post turned on the base of a cone that is the first body
     stood over where a hole right through its side came out of the base,
     filling its end. Where such a hole comes out of an end is taken, as it
     is where it comes out of what a cone stands on (`generator._on_cone`).
   - 9326, 9861: a slot running round a hollowed rod's side, right through
     into the hollow, was asked about as running past the hollow's end: the
     solver's check of what goes right through into a hollow took its
     length along the axis. It takes the slot's outline as it places it, its
     length round the side (`placement._round_outline_axes`, which the box
     round what a cut sweeps takes too).
   - 8375: a hole right through a sealed cone's side, into its hollow, was
     asked about as coming out of its base under a tab there: hollowed, it
     comes out of no end (`placement._check_cone_exit`).
   - 9359: a mutant's cut that removed nothing; the seed draws balls on its
     cone now, and its exit harness passes.
   Tests: `tests/test_v2_eval_pairfinds.py`.

34. *An extrusion round a side, on a ball and a cone (designed and built 1
   December 2026).* An extrusion stands round a round side, on a ball's or a
   dome's surface and on a cone's side, where it was UNABLE (extrusion.md;
   place.md), as a block there does: its axis out along the radius, its
   outline on the plane touching what it stands on at its point, carried
   into it and following its curve. Its outline's two coordinates run along
   the axes a flat face facing its way out has (at the frame axis at or
   below its angle round a side or a cone, at a ball's pole: FACE_AXES), as
   it stands on such a face, then moved there: each program's
   `flat_outline` (the solver's, the judge's and the generator's), where a
   block's length runs round the side and its width along it (round the
   pole and along its meridian on a ball). Its +end takes things as a
   block's far face does there; its side takes nothing, its -end is none
   there, and hollowed it waits. What it covers there is the box round its
   outline about its point (`placement._standing_outline`; the judge's foot
   and reaches from its point, not its outline's middle). The planner
   pushes its outline from as deep as it is carried (`_extrusion`'s
   `behind`; its `section` the reach a cone's side takes); the oracle
   carries its outline's bulges as its pieces' prisms are, outside what it
   stands on, and rounds its edges along it from as deep as it is carried,
   found upright and moved (`oracle._extrusion_chains`, `_carried`). The
   generator, now and then from the stream that makes a boss a ball there,
   makes a post it leaves so an extrusion as tall, its outline a stadium as
   long and as wide (`_as_extrusion`), drawn as on a flat face facing its
   way out (each kind's `halves_along`, `curved_truth`); its far end takes
   nothing the generator draws, for now. A rounding's message names an
   extrusion with its article now. Facing along a frame axis, where the
   judge fits its place along the side (turned off one, face accounting
   holds it), that place is its point's, as on a flat face: its outline's
   box's middle less how far that is from its point
   (`compiler._along_side`, `_shift_along`); a fuzz's L facing -y round a
   tube, 5.5 mm below its middle, was measured 1.55 mm off and failed.
   Of seeds 0 to 499, 25, 72, 188, 225, 268, 340, 393, 422, 450 and 497
   change (a post round a side, on a ball or on a cone an extrusion now
   and then), each passing the exit harness. A fuzz of this part
   (stadiums, Ls, Ts and corners round rods and tubes, on domes, balls on
   blocks and cones, hollowed hosts or not, a hole into what they stand on
   before or after them, two to four in a circle now and then): 190 parts
   of 300 seeds drawn, every one solved where drawn, judged, built and
   graded as its own shape; one had failed, before the judge's place along
   the side above.

   b_uv126's CI (5179538): every file passing but one,
   `tests/test_v2_plan_alternatives.py`: generated part 0's hole across
   its rod (75 mm across, the hole 1.5 mm, through), its round tools
   turned a quarter turn (V2-stage4.md, 5.7), OpenCascade's subtract
   warned of. Its bore touches the rod along the line through its point,
   along the rod, and a quarter turn puts its end circles' vertex on that
   line; from a round side, a bore or a cone's side the turn is an eighth
   now (the planner's `turned_by`), of 60 holes across rods and 60 out of
   bores drawn at random, none warned of, where 4 and 2 were turned a
   quarter (V2-stage4.md, 5.7).
   Tests: `tests/test_v2_plan_curvedextrusion.py` (a D and an L on a dome,
   round a rod along z and along x at 100 degrees, a D on a cone, three
   round a cone, round a tube, an L round a tube off its middle facing -y,
   on a hollowed dome, a hole into its far end, its edges along it rounded,
   every edge rounded, its far end bevelled: placed alike, built and
   judged, the second kernel agreeing; built, within the D's outline and
   air past it, the ways worked out by hand; its place along the tube its
   point's; its base's edges, hollowed, one as wide as the rod and a
   revolution there said; the generator's own shape);
   `tests/test_v2_plan_alternatives.py` (an eighth of a turn from a rod's
   side, a bore and a cone's side, part 0's hole the same solid so); the
   unable tests that named an extrusion (`test_v2_plan_ballsurface.py`,
   `test_v2_plan_coneside.py`, `test_v2_plan_ballpocket.py`,
   `test_v2_plan_conepocket.py`) name a revolution then.

35. *A revolution round a side, on a ball and a cone (designed and built 1
   December 2026).* A revolution stands round a round side, on a ball's or
   a dome's surface and on a cone's side, where it was UNABLE
   (revolution.md; place.md), as a cylinder there does: its axis out along
   the radius, heights from the plane touching what it stands on at its
   point, its -end's disc (or ring) carried into what it stands on, a rod
   (or a tube) as wide, following its curve. Round a side or on a cone's
   side its sides leave its -end's rims square to it, straight along its
   axis (each program's `turned_foot_square`, its `rim_on_straight`): one
   that slopes or curves away there has its rim on that plane, touching
   them along their axis where its foot has no height, and waits there (a
   cone's sloping outline stands on a dome). Its +end, no wider than its
   -end (`far_over_foot`), takes things as a cylinder's far end does, the
   material under it its outline's own and, where the line runs right
   down through it, what it stands on's (the solver's `under_far`,
   `turned_depth`; the judge's `under_far`, a `Turned` with that extra; a
   ball's least under its outline, the solver's `foot_outline` and the
   judge's footprint its -end's disc); its side takes nothing, its -end is
   none there, and hollowed it waits. The planner turns its half outline
   with its -end's piece carried down `reach` in one revolve
   (`_carried`): made apart and joined, a rod's seam lay a quarter turn
   from the revolve's, and OpenCascade, joining the two faces round it
   after the subtract of the ball, held a flange 8 across on a dome 5.66
   mm loosely (4 root 2), which the after-check refuses. The oracle joins
   it to a rod (less its ring's bore) from as deep as it is carried,
   outside what it stands on; in a bore, from the plane touching it, it
   carries nothing (the judge asks whether the part tells one round a
   tube's side from one there: generated part 369, where the oracle's foot
   there was a prism of no length). Its `bottom`
   edges there, and a body's standing wholly on a face, are said, not asked
   about, where it has no `joint` to round instead (an extrusion's, a
   revolution's: checks._common.base_edges_missing; its joint is a gap
   still, schema). The generator, now and then from the stream that makes
   a boss a ball there, a third of the time, makes a boss a flange as wide
   and as tall (`_as_revolution`: its disc a third of its height, its hub
   half as wide, half the time a bore a quarter as wide where it fits),
   drawn as a cylinder there is, its truth its half outline carried down
   (each kind's `foot_radius`, `standing_truth`); its far end takes nothing
   the generator draws, for now. The exact model a part is graded by
   (`tests/v2_truth_occ.py`) turns it an eighth about its axis, as the
   planner does, its seam off the planes of symmetry of what it stands on
   (`truth.Turned.seam`): a pulley on a cone's side at 269 degrees had its
   seam all but in the cone's plane through its axis there, and its union
   warned, the part held elsewhere than its truth (a fuzz's). What isn't
   placed there yet is text.
   The material under a revolution's end (each program's own: the solver's
   `outline.turned_depth`, the judge's `outlines.turned_range`) was asked
   just inside each run between its outline's pieces' ends, a billionth of
   the run in: a run 1 mm long, a flange's hub on its disc, was asked 1e-9
   mm from the hub's edge, within the outline's tolerance of the disc's
   top, and the hub held 4 mm of its 6 (a hole into it 5 deep asked about);
   each asks more than 4 times the tolerance in now.
   Of seeds 0 to 499, 0, 156, 230, 369, 450 and 453 change (a ball there a
   flange now), each passing the exit harness (369 and 453 after the
   oracle's foot in a bore). A fuzz of this part (flanges with a bore or
   not, pulleys and knobs, round rods and tubes, on domes, balls on blocks
   and cones, hollowed hosts or not, a hole into what they stand on before
   or after them, two to four in a circle now and then): 275 parts of 300
   seeds drawn, every one solved where drawn, judged, built and graded as
   its own shape; one had failed, before the exact model's seam above.
   Tests: `tests/test_v2_plan_curvedrevolution.py` (a flange, a ring, a
   knob and a cone's outline on a dome, a flange round a rod at 30 and 90
   degrees, a ring round a rod, a flange round a tube at 45 and 180 degrees
   and in its bore, a flange on a cone, three round a cone, a ring on a
   cone, on a hollowed dome, a hole into a flange's far end and a ring's
   hub on into the dome, its far end rounded, a ring's bevelled: placed
   alike, built and judged, the second kernel agreeing; built, within its
   disc and hub and air past them, the ways worked out by hand; under the
   hub its own height, each program's way; a cone's outline round a rod,
   its base's edges, hollowed, one as wide as the rod, a knob's far end and
   text there said; the generator's own shape); the unable tests that named
   a revolution (`test_v2_plan_ballsurface.py`, `test_v2_plan_coneside.py`,
   `test_v2_plan_ballpocket.py`, `test_v2_plan_conepocket.py`,
   `test_v2_plan_curvedextrusion.py`) name text now, and an extrusion's
   base's edges said.

36. *A hollowed body round a side, on a ball and a cone (designed and built
   1 December 2026).* A block, a cylinder or a cone standing round a round
   side, on a ball's or a dome's surface or on a cone's side is hollowed,
   where it was UNABLE (shell.md; place.md), as it stands on a flat face:
   its floor its wall above the plane touching what it stands on at its
   point, which is under that plane all round, so its foot, carried below,
   is solid. It has no foot there to leave open (a fault: the solver's
   `_standing`, the judge's `_body`); its far face, closed, takes things
   over its wall alone (the solver's `_curved_footed` keeps it, where it
   held the far face its own height and the ball's); its inside, and an
   open end's rim, take nothing there, for now, in both programs. Right
   through its far face comes out into its hollow, as on a flat face (each
   program's way through the far face of what stands on a ball or a cone,
   which went on through its floor and the ball, as through an unhollowed
   one's, all three programs alike, is for an unhollowed one); through
   everything goes on through them. A ball or a dome so waits (each kind's
   `hollow_over_foot`): its hollow would reach below that plane. The judge
   hollows it from its point out (its bounds before its foot's carry, where
   it had hollowed down into its foot: a box on a dome 0.5 mm too deep, a
   box round a rod 0.54 mm). The planner makes a cylinder's or a cone's
   hollow as it stands upright and moves it with it, as a block's already
   was (where it had made it where it is moved to, along no frame
   direction: a planner's error). The generator draws no hollowed body
   standing on what it stands on, as before.
   b_uv126's exit pairs (5179538, seeds 0 to 5000 against main's 318595b,
   and 5000 to 10000, none): one part failed that main's code passed, 2211,
   graded wrong: a ball on a flared cone's side, the exact model
   (`tests/v2_truth_occ.py`) held its 58.2 mm3 twice over, OpenCascade's
   union of it with the cone having left it apart, unwarned; a union that
   leaves a whole ball apart is made again with its seam turned about its
   pole, a fifth of an eighth more each time, at most seven times, until it
   fuses (an eighth fused it on one machine, not on CI's: b_uv129's CI). It
   passes the exit harness now.
   Tests: `tests/test_v2_plan_curvedhollow.py` (a cup on a dome, closed and
   open, round a rod at 30 degrees and at 90 open, on a cone, in a tube's
   bore; a box on a dome, one round a rod at 90 degrees open at a side; a
   funnel on a dome; a hole into a cup's far end, into its wall, right
   through into its hollow, through everything: placed alike, its far
   face's material its wall, built and judged, the second kernel agreeing;
   its hollow, its floor and its wall where they say, the ways worked out
   by hand, and a hole right through its far end into its hollow, one
   through everything on through it and the dome; its foot left open, a
   ball hollowed there, a hole deeper than the wall and one into its inside
   said); `test_v2_plan_curvedbody.py`, `test_v2_plan_curvedtube.py`,
   `test_v2_plan_curvedball.py`, `test_v2_plan_curvedextrusion.py` and
   `test_v2_plan_curvedrevolution.py` say what they say now;
   `tests/test_v2_eval_pairfinds.py` (2211's exact model one solid).

37. *A cone round a side and on a cone, its foot following its taper
   (designed and built 1 December 2026).* A cone stands round a round side
   and on a cone's side, where it was UNABLE (cone.md; place.md), as a
   cylinder there does but for its foot: one as wide as its base had its
   rim on the plane touching the side at its point, touching the side
   along its axis there, where it has no height (a touch OpenCascade
   doesn't join); its foot follows its taper instead, one cone with it
   carried down until it meets the side all round, `d` below its point,
   the smaller root of `(1 + k^2) d^2 - 2 (R - r k) d + r^2 = 0` (its
   base's radius `r`, its taper `k`, the side's radius `R`; each program's
   own `taper_meets`: the solver's `solve._common`, the judge's `place`,
   the generator's `_taper_meets`; each kind's `taper_foot`). Where there
   is none, a steep one on a thin rod, its foot outgrowing the side before
   it meets it all round, or it all but runs along it (the two roots, where
   it meets the side and where a widening one would come out of it again,
   less than 0.1 mm apart), it waits (UNABLE), as on a cone's side where it
   is narrowest over its foot; a flared one's, narrowing, always meets it.
   It is carried 0.05 mm past where it meets the side (the planner's
   `taper_reach`, the judge's `taper_carried`, the generator's truth):
   carried to a rod's axis, as a cylinder's foot is, a steep one's taper
   came out of the rod again and hung down past its sides (a fuzz's, round
   a tube: the part made 3 solids, or graded wrong), and carried halfway on
   to where it would come out again, a cone on a cone near its end came
   out past that end (another).
   What it covers round the side is as wide as its foot is there (the
   solver's `_side_instances`). On a ball it keeps its foot as wide as its
   base (its thirty-second and thirty-third parts: the crease round its
   base, and a rounding of its joint up its foot's side no further, there
   alone); in a tube's bore, from the plane touching it, it carries nothing
   (a flared one too). A dome, and a revolution whose side slopes away from
   its -end, still wait there (`_RIM_ON_STRAIGHT`). The planner makes it one
   cone from as deep as it is carried (each kind's `side_prism`, a
   cylinder's or a revolution's its `round_side_prism`; on a cone's side
   the narrowest curve under its foot found with it as wide as it is
   carried: each kind's `foot_radius(item, depth)`); the oracle carries its
   taper down outside what it stands on (a flared one's no further than its
   apex). The generator's stream that made a boss standing round a side
   or on a cone a cylinder or a tube makes it a cone a third of the time
   now, as on a ball (`_as_body`), where its taper meets the side (its own
   check), its truth its taper carried 0.05 mm past where it does (each
   kind's `side_truth`).
   Of seeds 0 to 499, 24 changes (a tube round a rod a cone now), passing
   the exit harness.
   A fuzz of this part (cones, tapering, come to a point or flared, round
   rods and tubes, on cones and cones on blocks, on domes and balls on
   blocks, hollowed hosts or not, a hole into what they stand on before or
   after them, one into their top now and then, two to four in a circle
   now and then): 257 parts of 300 seeds drawn, every one solved where
   drawn, judged, built and graded as its own shape; three had failed,
   before its foot was carried just past where it meets the side.
   The guide: GUIDE_VERSION 63.
   Tests: `tests/test_v2_plan_curvedcone.py` (a cone round a rod at 30 and
   90 degrees, come to a point, flared and steep, round a tube (steep too)
   and in its bore (flared too), on a cone, three round a cone, a row along
   a rod, on a hollowed rod, hollowed round a rod (open or not) and on a
   cone, its joint and its top rounded, a hole into its top and one through
   everything: placed alike, built and judged, the second kernel agreeing;
   each program's meeting depth the one worked out by hand, the first, a
   flared one's too, and none for a steep one on a thin rod nor for one all
   but along it; how deep the planner and the judge carry it; built, come
   to a point round the rod, material past its base's rim down its taper
   and air past that, a steep one's foot not hanging out past the rod's
   sides, the ways worked out by hand; a steep one on a thin rod and on a
   cone's side said; the generator's own shape, round a rod, a tube and a
   cone, steep ones too, where the solver places it);
   `test_v2_plan_curvedtube.py` no longer says a cone waits there.
   `.github/test_seconds.txt`: the new file estimated.

38. *A dome round a side and on a cone, its foot following its curve
   (designed and built 1 December 2026).* A dome stands round a round side
   and on a cone's side, where it was UNABLE (sphere.md; place.md), as a
   ball there does: centred on its point, the ball it is half of, what of
   it is outside what it stands on joined to it. Its flat face's disc, on
   the plane touching the side at its point and carried down as a boss's
   foot is, had its rim touch the side along its axis, where it has no
   height (a touch OpenCascade doesn't join: its thirty-third part); below
   that plane its foot follows its own curve instead, as a cone's follows
   its taper (its thirty-seventh part), and that is the ball's lower half.
   Its faces are a dome's there: its surface takes nothing, it has no
   `-end`, nor `bottom` edges (its joint is meant), and hollowed it waits,
   as before. On a ball its flat face's disc is carried down still (its
   thirty-third part). Neither program's `rim_on_straight` holds for a
   sphere now: a revolution whose side slopes away from its -end alone
   waits there. The planner makes it the ball (the sphere's `side_prism`,
   its `round_side_prism` whole); the oracle reads it as the ball outside
   what it stands on (`outside_host`), as a ball's; the generator's stream
   that makes a boss there a ball makes it a dome where its pick says, as
   on a ball (`_as_ball`, on every host now), its truth the ball (the sphere's
   `side_truth`), as deep in what it stands on as a ball's
   (`side_foot_depth`: a tube's wall holds it).
   Of seeds 0 to 499, 76, 199, 270, 325, 329, 397 and 445 change (a ball
   round a side or on a cone a dome now), each passing the exit harness.
   A fuzz of this part (domes, and balls, round rods and tubes, on cones and
   cones on blocks, on domes and balls on blocks, hollowed hosts or not, a
   hole into what they stand on before or after them, two to four in a
   circle now and then): 230 parts of 300 seeds drawn (114 domes round a
   side or on a cone), every one solved where drawn, judged, built and
   graded as its own shape.
   The guide: GUIDE_VERSION 64.
   Tests: `tests/test_v2_plan_curveddome.py` (a dome round a rod at 30 and
   90 degrees, a big one, one round a thin rod, round a tube and in its
   bore, on a cone, three round a cone, round a hollowed rod, its joint
   rounded: placed alike, built and judged, the second kernel agreeing;
   built, the big one's foot within its ball below the plane and air past
   it, where a foot as wide as its flat face would be material, its top,
   the ways worked out by hand; its bottom edges, hollowed and a hole into
   its surface said; the generator's own shape, round a rod, a tube and a
   cone, where the solver places it); `test_v2_plan_curvedball.py` no
   longer says a dome waits there, and the generator makes a boss a dome
   or a ball by its pick alone; `test_v2_spec_review5.py`'s spec that
   can't be made is a steep cone on a thin rod's now.
   `.github/test_seconds.txt`: the new file estimated.

39. *A revolution whose side slopes away from its -end, round a side and on
   a cone (designed and built 1 December 2026).* A revolution whose side
   leaves its -end's outer rim sloping or curving away (a cone's outline, a
   spire, a cap) stands round a round side and on a cone's side, where it
   was UNABLE (revolution.md; place.md): a rod as wide as its -end, carried
   down, had its rim touch them along their axis, where it has no height
   (a touch OpenCascade doesn't join: its thirty-fifth part); its foot
   follows its side from that rim instead, the cone along its tangent there
   (an arc's too), as a cone's follows its taper (its thirty-seventh part:
   each kind's `taper_foot`, a revolution's its -end's radius and its
   side's slope there, each program's own `turned_rim_slopes`, the
   generator's `_rim_slope`, where `turned_foot_square` was), carried
   0.05 mm past where it meets them all round, and waiting where it
   doesn't (a steep one on a thin rod). A ring whose bore so leaves its
   inner rim still waits there (`rim_on_straight`, now its inner rim's
   alone). On a ball it stands as before, its foot a rod or a tube as wide
   as its -end. The planner turns its half outline with its foot carried
   down its side's tangent from its outer rim in the one revolve
   (`_carried`'s spread; each kind's `taper_reach`, `foot_radius(item,
   depth)`), a straight side one line on down (two, OpenCascade cutting a
   spire's from a cone held it 0.127 mm loosely); the oracle joins it to
   that cone, outside what it stands on (the judge's `taper_carried`; a
   flaring one's no further than its apex). The generator, from the stream
   that makes a boss there a flange, makes it a spire the last twelfth of
   the time (`_as_revolution`: a foot as wide narrowing to half as wide two
   thirds of the way up, a stem on up; a new turned outline, `spire`), its
   truth its foot following its slope (each kind's `side_truth`).
   Of seeds 0 to 499, 230 and 369 change (a flange with a bore round a side
   a spire now), each passing the exit harness.
   A fuzz of this part (spires, and flanges, round rods and tubes, on cones
   and cones on blocks, on domes and balls on blocks, hollowed hosts or
   not, a hole into what they stand on before or after them, two to four
   in a circle now and then): 228 parts of 300 seeds drawn (106 spires
   round a side or on a cone), every one solved where drawn, judged, built
   and graded as its own shape.
   The guide: GUIDE_VERSION 65.
   Tests: `tests/test_v2_plan_curvedslope.py` (a cone's outline round a rod
   at 30 and 90 degrees, a spire, a cap, one flaring and a ring round a
   rod, round a tube and in its bore, on a cone, a spire and a cap on a
   cone, three round a cone, a hole into a spire's top: placed alike, built
   and judged, the second kernel agreeing; each program's slope at the rim,
   a line's and an arc's, the ways worked out by hand; built, the spire's
   foot within its slope below the plane and air past it, its slope and its
   stem, the ways worked out by hand; a ring whose bore slopes, and a steep
   one on a thin rod, said; the generator's own shape, round a rod, a tube
   and a cone and on a dome, where the solver places it, and what it makes
   a boss); `test_v2_plan_curvedrevolution.py` says a ring whose bore
   slopes waits there, where a cone's outline did.
   `.github/test_seconds.txt`: the new file estimated.

40. *A ring whose bore slopes away from its -end, round a side and on a cone
   (designed and built 1 December 2026).* A revolution whose ring's bore
   leaves its -end's inner rim sloping (widening up its axis, or
   narrowing) stands round a round side and on a cone's side, where it was
   UNABLE (revolution.md; place.md): its foot's bore, a rod as wide as the
   rim carried down, had a crease at the rim the side touched along its
   axis; it follows the bore's own slope from that rim instead, the cone
   along its tangent there, as its outer rim's foot follows a sloping side
   (its thirty-ninth part: each kind's `bore_taper` beside its
   `taper_foot`, the outer rim's now wherever either slopes, square ones
   included, a rod or a tube's bore as wide). It is carried 0.05 mm past
   where the deeper of the two meets the side all round (the solver's
   `bore_meets`, the judge's `bore_carried`, the planner's `taper_reach`,
   the generator's `_bored_carry`), where it was carried past where its
   side met it alone. Where the bore doesn't meet the side, or closes, or
   runs out through the foot's wall first (a thin wall flaring out so its
   foot, narrowing, passes its bore), it waits (`_BORE_PAST`). What still
   waits there is a side leaving the -end's rim along it (a lip curling out: `rim_on_straight`, the solver's and the
   judge's, now that alone; the generator's is gone). The planner's half
   outline carries the bore down its tangent in the same revolve, a
   straight bore one line on down where it starts at that rim too (two,
   OpenCascade cutting a ring's flaring bore from a cone held it 1.08e-4 mm
   loosely); a round body standing round a side or on a cone's side has a
   last construction too, as a hole there has, its round tools turned about
   their axes, a revolution's revolve among them (`_turned`, `_stands_round`:
   a fuzz's socket round a rod at 10.5 degrees, OpenCascade's union warning
   of a self-intersection, which 10 and 11 degrees didn't); the oracle
   takes that cone from its foot. The generator draws
   a socket (a new turned outline, its side and its bore each sloping from
   its -end's rims) where it is asked to, not from its streams, its truth's
   straight side and bore one line on down too (two, the exact model's
   union of a socket with a cone held it 0.006 mm loosely, its volume
   0.6 mm3 off: a fuzz's; a spire's so too now). The exact model
   (`tests/v2_truth_occ.py`) makes again any turned solid its union leaves
   apart, its seam turned, as it did a whole ball (a fuzz's socket on a
   cone's side, 16 mm3 twice over).
   Of seeds 0 to 499, none changes (the generator draws no socket from its
   streams); 230 and 369 (spires) pass the exit harness, their exact
   model's foot one line on down.
   A fuzz of this part (sockets, and spires, round rods and tubes, on
   cones and cones on blocks, on domes and balls on blocks, hollowed hosts
   or not, a hole into what they stand on before or after them, two to
   four in a circle now and then): 239 parts of 300 seeds drawn, every one
   solved where drawn, judged, built and graded as its own shape; four had
   failed, before the exact model's straight foot and its turned seam and
   the planner's last construction above (5, 11, 209, 289).
   The guide: GUIDE_VERSION 66.
   Tests: `tests/test_v2_plan_curvedslope.py` (a ring whose bore slopes
   round a rod, a tube and on a cone, one whose bore alone slopes: placed
   alike, built and judged; the bore's slope each program's way; how deep
   the planner carries it, past where the deeper of its side and its bore
   meets the side, worked out by hand; a lip curling out, and a ring whose
   wall flares so its foot's bore would run out through it, said; the
   generator's socket round a rod and a tube, on a cone and on a dome, as
   its own shape, and two of the fuzz's, its exact model fused and its last
   construction); `test_v2_plan_curvedrevolution.py` says a lip curling out
   waits there, where a ring whose bore slopes did.

41. *The far end wider than the foot, round a side, on a ball and a cone
   (designed and built 1 December 2026).* The far end of a cone wider at
   its top than its base, or of a revolution wider at its +end than its
   -end (a knob), standing round a round side, on a ball's or a dome's
   surface or on a cone's side, takes things, where it took nothing (its
   rim over its own flare, not over what it stands on: cone.md;
   revolution.md). The material under it is as on a flat face: a cone's
   own falling away past its base's radius to nothing at its rim, what it
   stands on's under it within its base alone (the solver's `Taper`, kept
   where `_curved_footed` set none; the judge's `Over` of its `Taper` and
   the side's, `_far`, a cone's `under_far` on a ball or a cone); a
   revolution's its outline's own line by line, what it stands on's where
   the line runs right down through it (the solver's turned depth model,
   kept with the side's material, where it held the least over all of it;
   the judge's `Turned`). `far_over_foot` is gone from both programs. The
   generator keeps a flared cone's top so there (`_Flat.flare`, each kind's
   `far_flare`), though its streams draw no flared cone there yet. The
   exact model (`tests/v2_truth_occ.py`) makes again a turned solid its
   union leaves out of what it makes, not only apart (`_left_out`: of 200
   points spread through the box round it, one in it and not in the part
   before that isn't in the part after; a fuzz's four cones round a cone,
   one left out, 14 mm3 short).
   Of seeds 0 to 499, none changes.
   A fuzz of this part (cones, most flared, round rods and tubes, on cones
   and cones on blocks, on domes and balls on blocks, hollowed hosts or
   not, a hole into what they stand on before or after them, and into
   their top, two to four in a circle now and then): 257 parts of 300
   seeds drawn (162 with a hole into the cone's top), every one solved
   where drawn, judged, built and graded as its own shape; one had failed,
   before the exact model's `_left_out` (168, above).
   The guide: GUIDE_VERSION 67.
   Tests: `tests/test_v2_plan_curvedflare.py` (a hole into a flared cone's
   top round a rod, on through it into the rod, through everything, off
   its middle into its flare, on a dome and on a cone; into a knob's top
   round a rod, on through it, off its middle into its overhang, on a dome
   and on a cone: placed alike, built and judged, the second kernel
   agreeing; the material under it each program's way, worked out by hand;
   a hole deeper than its flare or its overhang there said; the
   generator's flared tops round a rod, on a dome and on a cone, their
   flare, as their own shape); `test_v2_plan_curvedtube.py` and
   `test_v2_plan_curvedrevolution.py` no longer say a flared cone's or a
   knob's far end takes nothing there; `test_v2_plan_curvedcone.py` (the
   fuzz's four cones round a cone, the exact model whole).
   `.github/test_seconds.txt`: the new file estimated.

42. *The generator draws into a revolution's far end round a side, on a ball
   and a cone (designed and built 1 December 2026).* The generator draws
   into the +end of a revolution standing round a round side, on a ball's
   or a dome's surface or on a cone's side what it draws into a flat face
   (a hole, a pocket, a boss and the rest), where it drew nothing there
   (its thirty-fifth part; the solver and the judge took them since): its
   +end a disc or a ring (`far_end`, from `_turned_ends`), over the least
   of its outline's own under it (each kind's `far_material`, a
   revolution's that of its +end, the solver and the judge reading it line
   by line), and over what it stands on's too on a ball where every line
   down through it runs right through to its foot (`far_through`: a
   flange's hub, a spire's stem; not a knob's overhang nor a pulley's
   groove). The judge had a revolution's ends, their outlines and the
   material under them, at its axis along the axes it stands with there
   (on a ball, east and then its meridian; round a side, round it and then
   along it), not their own: a hole into its +end on a ball standing off a
   block's middle was refused, as running past its edge
   (`forge_checks.items.place.revolution`, its axis in its ends' own axes'
   order: a fuzz's, eleven of them).
   Of seeds 0 to 499, 0, 369, 450 and 453 change (0 a hole into a
   flange's far end round a rod, 450 a pocket into one on a dome; 369 and
   453 drawn on otherwise), each passing the exit harness.
   A fuzz of this part (flanges, knobs, pulleys, spires and sockets round
   rods and tubes, on cones and cones on blocks, on domes and balls on
   blocks, hollowed hosts or not, a hole into what they stand on before or
   after them, and into their +end, two to four in a circle now and then):
   360 parts of 600 seeds drawn (210 with a hole into a +end), every one
   solved where drawn, judged, built and graded as its own shape; eleven
   had failed, before the judge's ends above.
   Tests: `tests/test_v2_plan_curvedrevolution.py` (a hole into a
   flange's far end on a ball standing off a block's middle, off its axis
   and on into the ball: placed alike, built and judged; the generator's
   +ends round a rod and a tube, on a dome and on a cone, a disc or a ring
   over the least of its own under it, worked out by hand; a hole into a
   flange's round a rod, on through one into the dome, into a pulley's
   ring there and into a knob's on the cone, at its middle and off it,
   where the solver places it and as its own shape; one deeper than the
   knob's disc less the generator's gap not drawn).
   `.github/test_seconds.txt`: that file estimated again.

43. *The generator draws into an extrusion's far end round a side, on a
   ball and a cone (designed and built 1 December 2026).* The generator
   draws into the +end of an extrusion standing round a round side, on a
   ball's or a dome's surface or on a cone's side what it draws into a flat
   face, where it drew nothing there (its thirty-fourth part; the solver
   and the judge took them since): its +end its outline as it was drawn
   there, along the axes it was drawn along (as on a flat face facing its
   way out, then moved: `_profile_far`), over its own length, and on a ball
   the ball's least under it too, as under a post's far face there; a hole
   right through it on its axis, on through what it stands on, on a ball
   and a cone, where its point is its outline's box's middle (a
   stadium's). The solver held none of an extrusion's own length under its
   far end there (it rises by its `length`, not a `height`, which its
   entry's `under_far` read): a hole 2 deep into one on a cone was asked
   about as in no material, and on a ball or a dome it held the ball's
   alone (the solver's extrusion `under_far`).
   Of seeds 0 to 499, 25, 72, 188, 225, 393, 422, 450 and 497 change (225
   and 393 holes into an extrusion's far end round a rod and a tube, 422 a
   pocket into one and text on another, 450 a pocket and a hole into two
   on a dome, 497 a pocket and an extrusion on one round a tube; the rest
   drawn on otherwise), each passing the exit harness.
   A fuzz of this part (stadiums, Ls, Ts and cut corners round rods and
   tubes, on cones and cones on blocks, on domes and balls on blocks,
   hollowed hosts or not, a hole into what they stand on before or after
   them, and into their +end where it lies on its outline, two to four in
   a circle now and then): 308 parts of 450 seeds drawn (154 with a hole
   into a +end), every one solved where drawn, judged, built and graded
   as its own shape.
   Tests: `tests/test_v2_plan_curvedextrusion.py` (a hole into a D's far
   end on a cone, on through one into the dome and into the rod: placed
   alike, built and judged; the material under its far end on the dome,
   the cone and the rod, each program's way, worked out by hand; the
   generator's far ends, a stadium's outline over its length and the
   dome's least, worked out by hand; a hole into one at its middle, off
   it, and right through on its axis on the dome and the cone, where the
   solver places it and as its own shape).
   `.github/test_seconds.txt`: that file estimated again.

44. *A ball's or a dome's surface round a side, on a ball and a cone takes
   things (designed and built 1 December 2026).* A ball or a dome standing
   round a round side (from outside it: in a tube's bore it waits), on a
   ball's or a dome's surface or on a cone's side has its surface take
   things as one standing on a face does (sphere.md; place.md), where it
   took nothing (its thirty-third part): placed on as with it standing
   upright (round a side and on a cone's side, at the frame axis at or
   below its angle; on a ball, at its pole), then moved with it, as what is
   on a turned item's ball is (the solver's and the judge's surface kept,
   moved by its `local` motion: `_stood_surface`); above its equator (a
   ball's lower half, a dome's carried foot, in what it stands on: what
   reaches below it runs into what the ball stands on, a fault), nothing
   right through it (it stands on no flat face: UNABLE, as on a moved one),
   a hole past its centre or through everything as on a face. The planner,
   the oracle and the compiler already made and held what is on a moved
   ball; a pocket cut into a round side, a ball or a cone has a last
   construction now, as a hole there has, its round tools turned about
   their axes, an eighth of a turn (a hole's from a ball's surface so too:
   `turned_by`): a fuzz's round pocket on each of four balls round a tube,
   made upright and moved, its seam where OpenCascade puts it, left the one
   at 120 degrees held 1.05e-4 mm loosely, and turned a quarter, those at
   30 and 210. What stands on a ball or a cone is cut by it as the part has
   it, seen from where it is placed before it is moved; one moved with what
   it stands on was taken from where it stood upright
   (`forge_plan.tools._back`: a fuzz's post on a dome on a ball seated on a
   block, its foot cut by a ball 3.3 mm off, a sliver of it left out; a
   boss on a ball on a cone, cut off it). The generator keeps that surface
   (each kind's `stood_surface`, a ball's and a dome's; `_Ball.oriented`,
   its frame as it stands, its axes named as upright), and what it draws on
   a ball's surface goes there too.
   Of seeds 0 to 499, 24, 78, 156, 163, 270, 325, 329 and 397 change
   (holes, a slot, cylinders and a tab on balls and domes round rods and
   tubes and on a dome), each passing the exit harness.
   A fuzz of this part (balls and domes round rods and tubes, on cones and
   cones on blocks, on domes and balls on blocks, hollowed hosts or not, a
   hole into what they stand on before or after them, and on their surface
   a hole, one past their centre, a boss, a post or a round pocket, two to
   four in a circle now and then): 359 parts of 600 seeds drawn, every one
   solved where drawn, judged, built and graded as its own shape; five had
   failed, before the pocket's last construction (71) and the planner's
   ball moved as the part has it (328, 373, 410, 437).
   The guide: GUIDE_VERSION 68.
   Tests: `tests/test_v2_plan_curvedsurface.py` (a hole and a boss on a
   ball round a rod, on a dome and on a cone, a hole into a dome on a dome,
   into each of four balls round a rod, one past the ball's centre, one
   through everything: placed alike, built and judged, the second kernel
   agreeing; the hole's point round the rod worked out by hand; one below
   its equator and one right through it said; the fuzz's four pockets,
   built in their last construction, and its post on a dome on a ball; the
   generator's balls and domes, their surface kept as they stand, a hole
   and a boss on each, where the solver places them and as their own
   shape); `test_v2_plan_curvedball.py` no longer says their surface takes
   nothing, `test_v2_plan_curveddome.py` says so of a dome in a tube's bore
   alone.
   `.github/test_seconds.txt`: the new file estimated.

45. *A cone's side and a tube's bore round a side, on a ball and a cone take
   things (designed and built 1 December 2026).* A cone standing round a
   round side (from outside it), on a ball's or a dome's surface or on a
   cone's side has its side take things as one standing on a face does
   (cone.md; place.md), and a tube there its bore, from its point out
   (tube.md), where they took nothing (their thirty-second and
   thirty-seventh parts): placed on as with it standing upright, then
   moved with it, as what is on a turned item's cone or bore is (the
   solver's `_stood_surface` and `_clear_sides`, the judge's `_body`);
   nothing right through a cone's side on through its foot into what it
   stands on (no flat face: UNABLE, as on a moved one), a cut out of the
   bore no further down than its foot. The planner, the oracle and the
   compiler already made what is on a moved cone or bore (what stands on
   a cone cut by it as the part has it: the forty-fourth part's `_back`).
   The generator keeps a cone's side there (each kind's `stood_side`, a
   cone's; `_Cone.oriented`, its frame as it stands, and `_Cone.upright`,
   as its names give it: what is named round it, and its far face's and a
   pocket's floor's axes, read from that, where they had read its frame,
   the same for a cone along a frame axis), and a tube's bore where it
   stands round a side along a frame axis unturned.
   Of seeds 0 to 499, none changes.
   A fuzz of this part (cones, flared or pointed too, and tubes round rods
   and tubes, on cones and cones on blocks, on domes and balls on blocks,
   hollowed hosts or not, a hole into what they stand on before or after
   them; on a cone's side a hole, a deep one, one right through, a boss or
   a post, out of a tube's bore a hole blind, out through its wall or
   through everything, two to four in a circle now and then): 240 parts of
   450 seeds drawn (149 with something on a cone's side or out of a bore),
   every one solved where drawn, judged, built and graded as its own
   shape.
   The guide: GUIDE_VERSION 69.
   Tests: `tests/test_v2_plan_curvedsides.py` (a hole and a boss on a
   cone's side round a rod, on a dome and on a cone, a hole into a flared
   one and right through one, a hole out of a tube's bore round a rod, on
   a dome and on a cone, out through its wall, near its foot and through
   everything: placed alike, built and judged, the second kernel agreeing;
   the hole's point and way out on a cone round a rod worked out by hand;
   right through a cone's side on through its foot, a cut out of a bore
   below its foot and a cone's side in a tube's bore said; the generator's
   cones and tubes, their side and bore kept as they stand, a hole and a
   boss on each cone, a hole out of each bore, where the solver places them
   and as their own shape).
   `.github/test_seconds.txt`: the new file estimated.

46. *The inside of a body hollowed round a side, on a ball and a cone takes
   things (designed and built 1 December 2026).* A block or a cylinder
   standing round a round side, on a ball's or a dome's surface or on a
   cone's side, hollowed (its thirty-sixth part), has its inside faces and
   an open end's rim take things as on a flat face (shell.md; place.md),
   where they took nothing: placed on as with it standing upright, then
   moved with it, as what is on its far face is (the solver's
   `_round_footed` and `_curved_footed`, the judge's `_body`, keep them);
   under its floor its wall alone, under its rim its own length and what it
   stands on's, as under its far end unhollowed. Nothing right through its
   floor: its foot, carried below it, is solid, so such a cut would end in
   it (UNABLE in both programs, `Layout.floors`); into it to a depth,
   through the next face (the preview finds how deep: through its foot and
   what it stands on) or through everything, as on a flat face. The
   planner, the oracle and the compiler already made what is on a moved
   body's inside (a turned item's). The generator draws no hollowed body
   standing round a side, on a ball or on a cone, as before.
   Of seeds 0 to 499, none changes (the generator is as it was).
   A fuzz of this part (cups and blocks on domes, round rods and on cones,
   at any angle, sealed or open, 0.6 to 1.5 thick; a hole into its floor, a
   boss on it, a hole into an inside wall or into an open end's rim):
   239 parts of 240 seeds drawn, every one solved where drawn, judged,
   built and graded as its own shape.
   The guide: GUIDE_VERSION 70.
   Tests: `tests/test_v2_plan_curvedinside.py` (a hole into its floor on a
   dome, round a rod at 30 and 90 degrees and on a cone, a boss on its
   floor, a hole into its inside wall and into its open end's rim, into a
   sealed one's floor and a block's, through everything from its floor:
   placed alike, built and judged, the second kernel agreeing; the material
   under its floor and its rim; through the next face from its floor round
   the rod, the preview finding 31, built as found; right through its floor
   said in both programs, deeper than its floor a question);
   `test_v2_plan_curvedhollow.py` no longer says its inside takes nothing.
   `.github/test_seconds.txt`: the new file estimated.

47. *A ball's or a dome's surface, or a cone's side, in a tube's bore
   takes things; what stands on a body in a bore keeps clear of its wall
   (designed and built 1 December 2026).* A ball or a dome standing in a
   tube's bore (or a hollow's inside) has its surface take things, and a
   cone there its side, as from outside a round side (sphere.md; cone.md;
   place.md), where they took nothing (their forty-fourth and forty-fifth
   parts): placed on as with it standing upright, then moved with it.
   There the bore's wall rises round it from where it stands, where a
   rod's side falls away: what stands on a body standing in a bore, on any
   face of it, keeps within the bore, the corners of its box as it stands
   upright, where the part has them, each clear of the wall; and what is
   cut into its ball's or cone's surface so too, its mouth from where its
   farthest reach meets the surface (a cone's, as far as a foot there is
   carried into it) out to its point, as far round as it reaches (the bore
   is convex: within it at those, within it all). One that would run into
   the wall is asked about, and the judge refuses it (the solver's
   `_into_bore_wall`, `_stands_into_bore_wall`; the judge's own). The
   planner, the oracle and the compiler already made what is on a moved
   ball or cone. The generator stands nothing in a tube's bore.
   Of seeds 0 to 499, none is solved or judged otherwise (the generator is
   as it was).
   A fuzz of this part (balls, domes, cones, flared or not, and cylinders
   in the bore of a tube alone or of one standing round a rod, on their
   surface, side or far face a hole, blind or through everything, a boss,
   a post or a round pocket): 240 parts of 300 seeds drawn solved where
   drawn, judged, built and graded as their own shape; 34 said to run
   into the bore's wall, the judge refusing each.
   The guide: GUIDE_VERSION 71.
   Tests: `tests/test_v2_plan_curvedbore.py` (a hole and a boss on a ball
   in a tube's bore, a hole into a dome there, a hole and a boss on a
   cone's side there, a hole past the ball's centre and one through
   everything, a boss 3 high along the bore's axis, one 13 high on a
   cylinder's far face, past the bore's axis, a boss on a ball in the bore
   of a tube standing round a rod: placed alike, built and judged, the
   second kernel agreeing; the boss 3 high round the bore worked out by
   hand, its top's centre in the wall; it, a hole there, a boss 5.5 high on
   the cone, 14.5 high from the ball's pole and on the cylinder's far face,
   across the bore, and one on the ball round the rod said in both
   programs); `test_v2_plan_curveddome.py` and
   `test_v2_plan_curvedsides.py` no longer say that a ball's surface or a
   cone's side in a bore takes nothing.
   `.github/test_seconds.txt`: the new file estimated.

48. *A pocket's floor up to a face round a moved side takes things; what
   stands on a floor round a side along x; what stands on a pocket's floor
   or a hollow's inside within its walls (designed and built 1 December
   2026).* A pocket cut up to a face round the side of what stands on a
   turned or leaning item's face has its floor take things (pocket.md,
   "Round a side"), where it took nothing: as deep as from where it is
   moved to, which the solver found already (`_curved_up_to`, from the
   point moved by the side's motion) and the judge now finds so too, its
   floor made with it (`round_floored`), as a blind one's is. And a round
   body, a boss, a cylinder or a cone, standing on the floor of a pocket
   round a side along x, whose floor is named round the side first where
   faces facing its way are named along x first, failed the solver's
   assertion that what stands on a face shares its axes (an
   AssertionError, not a problem: a boss on a pocket's floor round a boss
   on a block's x side). Its far face is named as that floor is, in both
   programs (the solver's `_standing`; the judge's `_named_as_host`, its
   outline, its own material's centre and what it is over seen swapped,
   its host's as the host has them).
   A body standing on a pocket's floor or a hollow's inside, whose edges
   are walls, lies wholly on it, its flat sides flush with a wall at most,
   or is asked about (the solver's `_check_fits`; frame.md): it overhung
   them as a body may overhang a face (a broad fuzz of the solver and the
   judge, every kind on every face, found a block on a pocket's floor wider
   than it filling the pocket, which the part then hadn't: its graded part
   failed, three times in 400). And whether a body meets a face with
   rounded corners (a round-ended tab's flat side) is read against the
   face's outline as it is (`outline_meets_face`): the solver read a
   rectangle there, which said a tube just past the end's rounding met it
   where the judge said it didn't (a random spec of
   `test_v2_checks_compiler.py`'s, drawn anew once the walls were asked
   about).
   Of seeds 0 to 499, none is solved or judged otherwise (the generator is
   as it was).
   A fuzz of this part (pockets round bosses and cylinders along x, y and
   z on a block upright or turned, and round a leaning cylinder, round or
   rectangular, blind or up to a face; on their floor a hole, a boss, a
   cylinder, a cone or a post, now and then a hole into that one's far
   face): 200 parts of 200 seeds drawn, every one solved where drawn,
   judged, built and graded as its own shape.
   The guide: GUIDE_VERSION 72.
   Tests: `tests/test_v2_plan_roundfloorupto.py` (a hole and a boss on the
   floor of a pocket up to the plate round a boss on a turned block, a hole
   into one up to the plate's side round a leaning cylinder, as deep as
   from where each is moved to; a boss, a cylinder and a cone on the floor
   of one round a boss along x, at 0, 30 and 90 degrees, a hole into that
   boss's far face off its middle: placed alike, the floor and what stands
   on it named alike, built and judged, the second kernel agreeing; a hole
   deeper than the floor said; a block on a pocket's floor and on a
   hollow's inside, flush with their walls, placed and built, wider than
   them, and a cylinder so, said).
   `.github/test_seconds.txt`: the new file estimated.

49. *A pocket's floor in a round-ended tab's end takes things (designed and
   built 2 December 2026).* A pocket cut into a round-ended tab's end has
   its floor take things (pocket.md, "Round a side"; tab.md), where it took
   nothing: made as a floor round a side is, the material under a point of
   it read along the line through it square to it across the tab's section
   (the half-disc of its end and the strip as wide behind it, down to its
   foot) to where the line leaves it, by the tab's flat sides or its foot
   (what the tab stands on, past that, isn't counted: the least), so far
   round from its half's middle (the solver's `Across`, its `half` and
   `behind`, read with `_tab_exit`; the judge's, read with its own
   `_tab_out`). The section is convex: the least under a run of lines is at
   one of its ends, the most where they stop rising (a golden section in
   the solver, thirds in the judge). Right through it goes as far as the
   most where every line comes out of the tab's sides; where some would go
   on down the tab through its foot, into what the tab stands on, it is
   UNABLE in both programs (`across_down_the_tab`, `_down_the_tab`: each
   line's way down there a straight function of where it starts), as right
   through a pocket's floor over a tube's bore and past it is. And a pocket
   into a tab's round end no deeper than the end falls away under its
   edges round it is asked about, as round a side (its walls facing round
   it would be in the air): a fuzz's, 0.5 deep at the tip where the end
   fell 0.555 under its edges, was built with its length nowhere on the
   part (the solver's `_side_instances` asked it of a round side only).
   And what runs under the foot of something standing on a face, cut into
   the face or standing on it, leaves its joint no whole edge to round: a
   rounding or a bevel of that joint is asked about (the solver's
   `joint_reached_into`; edges.md), where it was taken and OpenCascade
   made it with its tolerance far too loose or not at all (a broad fuzz's
   bevel round a ball's foot over a pocket, the part unable to be built).
   Of seeds 0 to 499, six (209, 304, 306, 424, 429, 439) have a pocket in
   a tab's round end whose floor takes things now; none is placed or judged
   otherwise, nor asked anything (the generator is as it was: it draws
   pockets into tabs' round ends, and nothing on their floors).
   A fuzz of this part (tabs 8 to 16 wide, upright or turned, a round or
   rectangular pocket into the end at its tip or up to 75 degrees round it;
   on its floor a hole blind or right through, a boss, a post or a
   cylinder): 142 parts of 200 seeds drawn, every one solved where
   drawn, judged, built and graded as its own shape; 20 right through
   down the tab said, the judge refusing each.
   The guide: GUIDE_VERSION 73.
   Tests: `tests/test_v2_plan_tabendfloor.py` (a hole into the floor of a
   pocket 30 degrees round a tab's end, at its middle or 1 off it, a boss on
   it, a hole right through the floor of one at 60 degrees, a hole 3 deep
   into one at its tip, one in a turned tab's: placed alike, built and
   judged, the second kernel agreeing; the least under the hole at 30,
   down to the tab's foot, and how deep right through at 60 goes, out of
   the tab's far side, worked out by hand; right through the floor at its
   tip, down the tab, said in both programs; a pocket 0.3 deep at the
   tip, no deeper than the end falls away under its edges, said);
   `test_v2_spec_rounded_edges.py`, a hole under the foot of a boss whose
   joint is rounded said).
   `.github/test_seconds.txt`: the new file estimated.

50. *What a rounding of a cut's rim runs into; what a rounding of a boss's,
   a post's or a tube's edges runs into; what is lost in other material,
   or fills a cut (designed and built 2 December 2026).* A cut's rim (its
   `top` edge) is rounded or bevelled after what is cut into the face round
   it or stands there (frame.md), its round
   running out over the face by its size all round the mouth: another
   copy's mouth within twice its size (each rounded), another cut's mouth
   or what stands there within it (and further, by as much as a rounding of
   that one's rim or of its joint runs out), the face's edge within it, or
   where a rounding of the face's edges starts on it, is asked about now
   (the solver's `rim_reached_into`; edges.md): further apart, or a smaller
   rounding. A broad fuzz of the solver and the judge, every kind on every
   face (its rounded cuts' rims now and then), found two holes 1.5 apart in
   a pattern, their rims rounded 0.9 mm, and two 0.15 apart rounded 0.8 mm,
   accepted and not built (OpenCascade couldn't make the rounding); where
   it made one (a hole 0.5 from a boss, its rim rounded 1 mm), the part
   wasn't what the definitions say. On a flat face what each covers is its
   outline where it is (turned or leaning as it is, letters their ink's
   box), and how far apart two are is found exactly, piece by piece
   (`forge_spec.outline.apart`: two lines nearest at an end of one, an arc
   and a line at the arc's point square to the line, two arcs on the line
   through their centres); the face's edge a mouth lies along (a pocket
   flush with it: a step) is no rim's, the round stopping there, and is
   built. Round a side, so on the side unrolled flat, which keeps how far
   apart things on it are (`_unrolled`: what is cut or stands square to
   the side at its point, its outline `w` across from it there, meets the
   side `R asin(w / R)` round it; a circle's ellipse as wide holds its
   outline), its ends' edges too, and a round-ended tab's end's where its
   half meets the tab's flat sides.
   And a hole near a boss's, a post's, a rib's, a tab's or a tube's
   rounded edges is asked about as near a block's or a cylinder's
   (`reached_into`: only a block's, a cylinder's, a
   cone's and a ball's edge sets were read, so
   a hole 0.5 from a tube end's bore, its rim there rounded 1 mm, was
   accepted and not built; one 0.5 from a boss's rounded rim was built
   with its rounding running into it). A tube's end as a rounding of its
   rims leaves it: its rim round its side further in, round its bore
   further out (`_rounded_face`).
   And what is lost in other material, or fills a cut, is asked about (the
   same fuzz found each accepted and not what was drafted): what sinks into
   the face it stands on (a whole ball, half sunk into it), over a cut made
   there before it, where its foot meets the cut's mouth, fills the cut
   (`_check_sunk_fills`; frame.md, sphere.md: a ball over a slot, its
   walls filled where the judge measured its width); what is on a face
   where the face lies inside another body (a copy of a block beside it in
   a row overlapping it, or a body standing elsewhere over it), cut there,
   has its mouth closed, and standing there all within it (its foot and as
   far out as it reaches, along its way), is lost in it (`_check_buried`:
   a ball on the face of a block's copy inside the copy beside it, nowhere
   on the part); what stands there and comes out of it is one solid with
   it, as anything meeting another body is. Whether a point is inside a
   body is its kind's to say (`SolveKind.holds_point`: a box's, a rod's, a
   tube's wall, a cone's, a ball's, a dome's, an extrusion's by its +end's
   outline, a revolution's by its half outline), moved with what it stands
   on where it is upright, a box turned within its turned outline straight
   out to its height (`prism`), hollowed, not in the box round its hollow,
   a round one leaning along its lean; a box leaning isn't said yet
   (V2-gaps.md, 10). And a joint lying wholly inside
   another body (a post's foot on a boss's end, both under a dome: the
   fuzz's fillet of it, OpenCascade's queries finding no edge) has no edge
   to round: asked about (`joint_buried`; edges.md), the corners of the box
   round each part of the foot each inside the same body (convex, so all
   the foot is); one only some of which is inside it is rounded where it
   is. The boss's, the post's, the rib's, the tab's and the tube's edge sets
   are their kinds' own now (`SolveKind.edges`: a box's but its bottom, a
   rim, a tube's four), as a block's and a cylinder's were.
   Of seeds 0 to 499, none is asked anything otherwise, nor placed or
   judged otherwise (the generator is as it was).
   Tests: `tests/test_v2_spec_rim_roundings.py` (two holes 1 apart, their
   rims rounded 0.8 or bevelled 0.6 said, 0.4 built; a hole 0.5 from the
   face's edge, its rim rounded 1, said, 1.5 from it built, and said where
   the block's top edges are rounded 1 too; a boss and another hole 0.5
   from it said; two holes 1.5 apart, each rim rounded 1, said, naming the
   other's; a pocket near the face's edge said, one flush with it built;
   round a rod's side, two holes 0.5 apart along it and one 0.5 from its
   end said, one 2.5 from its end with the rod's rim rounded 1 too built,
   1.5 from it said, six holes 4 across round it, their rims rounded 0.8,
   built; a hole 0.5 from a boss's, a post's or a tube's rounded edge
   said); `tests/test_v2_spec_buried.py` (a ball sunk over a slot or a
   hole said, beside one or with the hole made after it built; a hole and a
   ball on a block's face inside the block beside it in a row said, a post
   there coming out of it built; a hole on a block's face inside a block
   turned 30 degrees over it said, one on its face out of it built; a
   post's joint with a boss, rounded, under a dome said).
   `.github/test_seconds.txt`: the new files estimated.

51. *A rod, a boss or a tube made with its seam cleared, a ball or a dome
   with its poles out; a rim's rounding no higher than its wall round a
   side (designed and built 2 December 2026).* OpenCascade makes a rod's
   side with its seam where its frame's first axis points, square to its
   axis (round z, +x: where a hole at angle 0, the angle Forge takes where
   a brief gives none, is), and a ball about z. A hole 8 across into a rod
   20 across at angle 0, its rim rounded 0.5 mm, the seam through its
   middle, was held 1.9e-4 mm loosely and refused (of 67 such rims, holes
   10 to 60 percent of the rod across, rounded 0.3 to 1 mm, 8 were); and
   three of 400 parts of the broad fuzz (a dome on a rib's side as wide as
   the rib is long, a dome with a rod along its axis through it, balls half
   sunk into both faces of a hollowed block's wall), a ball or a dome on a
   face that isn't +z cut by the face's plane through its poles and along
   its seam, warned of the union. Each is built now by a last construction
   (V2-stage4.md, 5.8): a rod, a boss or a tube where something on its side
   (or a tube's bore) comes near its seam, made turned about its axis so
   that nothing does, as a cone always is (`forge_plan.seams.cone_motion`,
   over its faces round its axis: `seam_faces`), what stands round its side
   cut by its side turned alike; a ball standing on a face or a dome, its
   way out not +z, made with its poles along it (`_poles_out`), the face's
   plane cutting it along its own equator. Each is the same solid, tried
   only where the constructions before it are refused; a rounding refused
   after them, the search tries it among the earlier items its edges'
   boxes meet. And a rounding of a cut's rim round a rod's side from outside
   is no bigger than its wall where it is lowest, where it faces round the
   rod: its depth less how far the side falls away under its mouth's edges
   round it (`cut_rounding_limit`); 3 of the 67 rims, holes as shallow as
   that, their walls nothing there, were refused, and 2 more, as big as
   their walls there or bigger, were built with the round running down past
   them; each is said now.
   Of seeds 0 to 499, none is asked anything otherwise (the generator is
   as it was).
   Tests: `tests/test_v2_plan_seamcleared.py` (a hole 8 across into a rod
   20 across at angle 0, its rim rounded 0.5, and one 4 across into a rod 10
   across rounded 0.6; the fuzz's three parts: each item's last
   construction clears it, and each built so and judged, the second kernel
   agreeing on two; a hole 18 across and 3 deep into a rod 30 across, its
   rim rounded 0.3, said).
   `.github/test_seconds.txt`: the new file estimated.

52. *Cuts that overlap, and bodies that fill another's bore; a cut wholly
   within another's mouth; what stands on a turned pocket's floor within
   its walls; what stands over a rounded edge (designed and built 2
   December 2026).* A broad fuzz of the
   solver and the judge (400 parts more, built and graded) found parts
   built as the spec has them whose faces the judge measured a size by
   weren't there, and failed: a slot's side in a round pocket as deep, a
   keyway's end in another as wide in a tube's bore, the bores of tubes in
   a grid filled by the copies beside them (and, written for its tests, a
   pocket's end in a round pocket it crosses). What is cut is cut, and what
   stands joins: such a face is nowhere on the part's surface. The judge
   now finds whether each face a check measures or locates is on the part's
   surface as the spec has it before it makes the check (`_surfaces_of`,
   `_on_surface`: a wall's own rectangle as `seen` tries it, a round
   surface over three of the 24 turns `seen_round` tries it at, at least,
   a ball, a cone), and where one isn't, gives the field no check of its own
   there, face accounting holding the surface (`Buried`), as for a box's
   side inside another (V2-stage4.md, 9.3). A round end lying along another
   cut's walls, as wide, is on the surface only along the two lines where
   it meets them: none of it to measure.
   And a cut wholly within another's mouth on the same face, no deeper, made
   after it or before, is nowhere on the part, all of it the other's: asked
   about (`_check_cut_within`; frame.md): a hole within a deeper round
   pocket was refused, OpenCascade's cut removing nothing. And what
   stands on a turned pocket's floor lies within its walls, or is asked
   about, as on an unturned one's (the solver read the floor's walls by its
   material, which a turned floor on a face the same all over doesn't keep:
   `FlatFace.walled` now; the fuzz's three rods on a turned pocket's floor,
   past its edge, were built filling its walls, its length nowhere to
   measure). And what stands on a face wider than it, over an edge a
   rounding rounds, is asked about as what stands within its size of it
   (`_over_rounded_side`: a fuzz's tube on a post's side, the post's
   vertical edges rounded, OpenCascade's solid invalid); one over sides no
   rounding takes in is left. And what is on an item moved with what it
   stands on (on a ball, a cone or a side, on a turned or leaning item's
   face) is asked about so as it stands upright (`reached_into` read only
   unmoved faces: a hole near a rounded vertical edge of a post on a ball
   wasn't). And what is in a cut's room (on a pocket's floor, or on what
   stands there) isn't asked about as lost in the bodies round it, nor its
   joint as lying inside one (`_in_a_cut`): the fiftieth part read their
   material alone, which the cut takes away, and asked about a hole into a
   boss on a pocket's floor round a rod's side, the part
   `tests/test_v2_plan_roundfloorupto.py` builds.
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_plan_overlapcuts.py` (a slot's side in a round
   pocket as deep, a pocket's end in a round pocket it crosses, a keyway's
   end in another in a tube's bore, tubes in a row each one's bore filled by
   the next, a hole half in a deeper round pocket, a hole within a round
   pocket deeper than it, a rod within a turned pocket's floor: built and
   judged, the slot's width held by face accounting; a hole within a deeper
   round pocket, a round pocket within a rectangular one as deep made after
   it and before it, a rod on a turned pocket's floor past its edge, said);
   `test_v2_spec_rim_roundings.py` (a tube on a post's side wider than it,
   its vertical edges rounded, or its top edges, said, one on its top
   within it not; a hole near a rounded vertical edge of a post on a ball,
   said).
   `.github/test_seconds.txt`: the new file estimated.

53. *What stands on a pocket's floor, as high as its walls rise; a hollowed
   body's rim rounded round an edge rounded before it; a cut coming out
   near a rounding; a face pressed against another's; a ball's bevel turned
   round its axis (designed and built 2 December 2026).* The broad fuzz
   again (seeds 1000 to 1599, built and graded: 600 parts) found seven
   parts accepted and not built as the spec has them. A cone wider at its
   top than its base, as wide at its base as the pocket it stood in, ran
   into the pocket's walls above its floor: what stands on a pocket's floor
   (or a hollow's inside) lies within its walls as high as they rise
   (`FlatFace.walls`: a pocket's depth, across a hollow), as wide as it is
   there (`SolveKind.widest`: a cone wider at its top, a revolution flaring
   above its -end), and leaning, its section by the face drawn along its
   lean as far, or to its axis's end where that is lower
   (`_leaning_within`, `Shape.swept`: a post leaning into a pocket's wall
   wasn't asked about), or is asked about. A ball as wide as the round
   pocket it stood in touched its wall along a circle, OpenCascade making
   the wall's foot there where the spec has none: what stands on a pocket's
   floor touching its wall from within is asked about now, as on a hollow's
   inside (`_against_a_wall`), and a round body as wide as a round floor
   that leaves the wall at its foot (a ball, a dome, a tapering cone or
   revolution: `SolveKind.rises_square`) touches it all round; a rod as
   wide rises along the wall, flush, and joins it. Such a rod, in a round
   pocket round a rod's side, was built as the spec has it and failed: the
   judge found the pocket's wall on the part's surface where the rod's
   side lay on it, the part on both sides. A round surface, a ball or a
   cone is on the part's surface now only where the part is behind it and
   air ahead, as a flat face's is (`_parted`), the pocket's diameter held by
   face accounting. A block, its bottom edges rounded, hollowed open at a
   side, wasn't built: rounded after the hollow, round the rim (frame.md,
   "The order"), the rim's bottom edge runs on smoothly round the end of
   its side's bottom edge's round, made before, and up the rim's side,
   which the spec doesn't round (OpenCascade asked to round edges no query
   names): asked now (`_rim_runs_on`; edges.md), round that edge too or
   leave one; where another rounding rounds it, the first made would round
   both: UNABLE (V2-gaps.md, 4). A dome's joint with a block, bevelled
   1 mm, ran into a hole right through the block from its far face, coming
   out within 1 mm of the dome's foot: where a cut made into another face
   comes out on this one (`coming_out`: square to its face, its way in
   crossing this one's plane within its length; a hole's bore, not its
   counterbore: `SolveKind.far_outline`) is asked about as what is cut into
   it, near a joint's rounding, a body's rounded edge or a cut's rounded
   rim; one coming out within a mouth comes out into it. And a dome's
   joint bevelled, wherever it stood, failed with no hole near it:
   OpenCascade's chamfer set its leg round the ball some 2e-3 mm off the
   definitions' (by arc length, as the oracle has it), and on a face whose
   way out isn't z its edge on the face up to 0.04 mm in. The bevel of a
   ball's joint with the flat face it stands on, or of a dome's rim, is
   made first as its section turned round the ball's axis now
   (V2-stage4.md, 5.9; `PlanKind.bevel_section`), the ball made with its
   poles out. And a tube's `top` edges bevelled, then its `outer`, both
   holding its far end's rim round its side, wasn't built, the second
   finding no edge there: edge sets sharing an edge by other names share
   it (`earlier_roundings`, by each kind's `edges`). And rods standing on a
   rod's end past its rim, the rim rounded, were held 0.022 mm loosely:
   what overhangs a round end's rounded rim is asked about, as what
   overhangs a box's rounded side (`_over_rounded_side`). And 3000 posts
   on a plate and 3000 holes under it took 15 s to solve, past the 10 its
   test allows (`test_v2_spec_views.py`): what is lost in other material
   (the fiftieth part) asked each copy of every body about each; now only
   those whose boxes hold it (`_Boxes`, a grid of the boxes).
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_spec_walls.py` (a cone as wide as its pocket at its
   base and wider at its top, one wider than its pocket where its walls
   end, a cup flaring into the wall, a cone widening inside a hollow, a
   post and a boss leaning into the wall, a ball and a dome as wide as their
   round pocket, a rod touching a rectangular pocket's wall: said; a cone
   within its walls there and wider above, a cup flaring past the walls'
   top, a cone within a hollow, a post leaning short of the wall, a ball
   narrower than its pocket, a rod as wide as its round pocket: built and
   judged, the pocket's diameter held by face accounting; `Shape.swept`);
   `test_v2_spec_comingout.py` (a hole right through coming out near a
   dome's bevelled joint, a boss's rounded joint, a hole's rounded rim and a
   rounded vertical edge: said; further from each, and within a pocket's
   rounded rim clear of it, built); `test_v2_plan_rimrounds.py` (a block's
   bottom edges rounded, open at a side, with the shell drafted first too:
   said; its bottom and its vertical edges by two: UNABLE; every edge
   rounded open at a side, its vertical and top edges open at the top, its
   bottom edges bevelled open at a side: built); `test_v2_plan_ballbevel.py`
   (a dome's joint bevelled on a block's top, its bottom, its sides, a ball
   half sunk into its side, a dome's rim bevelled: made turned first,
   built and judged; not where anything is on the ball);
   `test_v2_spec_rim_roundings.py` (rods on a rod's end past its rounded
   rim, and a tube's top edges bevelled then its outer ones, said; a rod
   within the rim not).
   `.github/test_seconds.txt`: the new files estimated.

54. *A joint round a side near what is cut there; holes through a ball
   meeting at their mouths; a cut right through a dome or a rod coming out
   under what stands there; a hole's rim on a ball found at its mouth; a
   ball's bevel turned where what is on it keeps clear of its band; a
   cut's edges on a moved face; copies joined, their far faces' edges
   rounded; a body hollowed in a bore; a hollowed dome's rim rounded
   round its outside (designed and built 2 December 2026).* The broad fuzz
   again (seeds 1600 to 4199, built and graded: 2600 parts) found ten
   parts accepted and not built as the spec has them. A tube standing round
   a tube's side, its joint bevelled 1 mm, a pocket round the side running
   under its foot, wasn't built (OpenCascade's solid invalid): what is cut
   into a round side or stands on it, under the foot of what stands there
   or within a rounding of its joint, is asked about as on a flat face, the
   side unrolled flat (`_side_joint`, by `_unrolled` grown by the
   rounding's size). Five holes right through a ball near its top, their
   mouths overlapping, were refused (OpenCascade's subtract warned): holes
   on a ball's surface that reach its centre meet there (a cross-drilled
   ball), and their mouths were never asked about; they are now, as on a
   cone's side (`_check_ball_overlaps`, `_check_cone_overlaps`). And a
   dome's rim bevelled with a hole right through it from near its top
   failed: the bevel was made as OpenCascade's (the fifty-third part made
   it turned only where nothing is on the ball). It is made turned where
   what is on the ball keeps clear of the bevel's band round it, and, a
   rim, what is on its flat face clear of its band there
   (`_clear_of_band`); a joint's ring is the bevel's triangle alone, its
   side from the corner to the ball a chord within it. And a hole right
   through a dome from its flat face, a dome standing near its top over
   where it comes out, was built closed by it and failed: a cut right
   through a dome from its flat face comes out of its surface where its
   axis does, not under what stands there, or is asked about, as on any
   face across (`_check_ball_exit`), and so a cut right through a rod from
   its side, half a turn round and as far along it (`_check_side_exit`: a
   post across a rod over where a hole came out, built closing it). And a
   hole right through a ball, its rim bevelled, was built with the bevel
   round where it came out too: the rim round a side, on a ball or on a
   cone is found near the cut's point, within twice as far as its outline
   reaches (`forge_plan.edges._flat_at`), not through all the cut's box.
   And a pocket on the end of a boss standing round a rod's side at an
   angle that isn't a frame axis's (placed as at the axis below it, then
   turned with the side), its floor bevelled, was built, and the judge's
   oracle couldn't make it, finding its edges nowhere on the part: a cut's
   edges on a flat face of what is moved are found as it is cut upright,
   then moved with it, as on a ball's or a cone's surface
   (`flat_cut_chains`). And six blocks in a small circle, overlapping,
   their top edges rounded, weren't built: as high, their far faces are
   one, and each one's edges there run on into the other's where they
   join; Forge doesn't round such edges yet (UNABLE, `copies_joined`;
   V2-gaps.md, 5). And a rod standing in a tube's bore, hollowed, was
   built with its hollow in the tube's wall: a body hollowed round a side
   has its hollow's floor its wall above the plane touching what it stands
   on (the thirty-sixth part), which round a rod is under that plane all
   round, but a bore's wall rises from it, `R - sqrt(R^2 - x^2)` at `x`
   across; where that is past the floor under the hollow's edge, the
   hollow would run into the wall: asked about (`_hollow_into_bore`). And
   a dome hollowed open at its flat face, its rim rounded, failed: made
   after the hollow, the rim's inside edge was rounded and not its outside
   (the planner named the outside only before the hollow, where a rim
   bordering an open face never is); both are now, and bevelled, each
   turned (5.9: the inside one's ring carried into the hollow).
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_spec_ballcopies.py` (five holes right through a
   ball near its top, their mouths overlapping, said; three crossing at its
   centre, and three further down, built; a hole right through a dome, a
   dome on it over where it comes out, said, clear of it, built; a hole
   right through a rod from its side, a post across it over where it comes
   out, said, clear of it, built; a hole right through a ball, its rim
   bevelled, built); `test_v2_plan_movedcuts.py` (a pocket's floor bevelled
   on a boss at 30.6 degrees round a rod, three round it from 270.6 on a
   hollowed rod, its rim rounded, a slot's rim bevelled there: built and
   judged); `test_v2_plan_rimrounds.py` (blocks in a small circle, their
   top edges rounded: UNABLE); `test_v2_spec_walls.py` (a rod in a tube's
   bore, hollowed, its hollow running into the bore's wall, said; a
   narrower one built); `test_v2_plan_rimrounds.py` (a dome hollowed open
   at its flat face, its rim rounded, or bevelled: built and judged);
   `test_v2_plan_ballbevel.py` (that bevel made turned); `test_v2_spec_rim_roundings.py`
   (a pocket round a tube's side under the foot of a tube there, its joint
   bevelled, and near it, said; clear of it, built);
   `test_v2_plan_ballbevel.py` (a dome's rim bevelled, a hole right through
   it from near its top, made turned and built; a hole within the band of a
   dome's bevelled joint, not made turned).
   `.github/test_seconds.txt`: the new file estimated.
55. *A joint on a moved face found; a cut's mouth on a ball or a cone
   under what stands there, a hole right through a whole ball or a cone's
   side coming out under it, and a cut right across a side of what stands
   on a face, asked about; a boss on a cone, its round tools turned, and a
   turned post's edges planned; a sealed dome's rim bevelled turned
   (designed and built 2 December 2026).* The broad fuzz again (seeds 4200
   to 4799, built and graded: 600 parts) found four parts accepted and not
   built as the spec has them. A post on a pocket's floor on a ball's
   surface, its joint rounded, crashed the planner (the joint's way out no
   frame axis): a joint on a flat face of what is moved is found as it
   stands upright, then moved, as its own edges are
   (`forge_plan.edges._joint`, as the fifty-fourth part's
   `flat_cut_chains` finds a cut's).
   Five holes right through a ball, one of them under the edge of a boss
   standing on it, made before them, were refused (OpenCascade's subtract
   warned, every way): a cut on a ball's surface or a cone's side is cut
   from the plane touching it at its point, flush with it there only, so
   round its mouth, between that plane and the surface, it takes what
   stands there too, a sliver no thicker than the surface falls away under
   its mouth (some 0.03 mm here), which OpenCascade cuts or refuses as it
   happens; on a cone's side a hole up its slope under a boss's foot was
   built with faces the judge doesn't have. Its mouth under what stands on
   the surface, made before it (their caps on a ball, each within its
   reach of its axis, overlapping; on a cone, their points nearer than
   their reaches together), is asked about: the cut made first, what
   stands there standing over it as on a flat face, or the two apart
   (`_check_curved_mouths`). Round a rod's side the surface falls away
   across it only, and the sliver is built and judged. Looking round it, a
   hole beside a boss on a cone's side crashed the planner when the hole
   was refused and the boss's construction with its round tools turned
   (5.7, the fortieth part's) was tried: two steps called the same, the
   turn about its own axis and its eighth off the cone's seam; the eighth
   is its own step after the turn (`tools._eighth`). A hole right through
   a whole ball standing on nothing, a boss over where it comes out across
   it, was built ending in the boss: asked about, as on any face across
   (`_check_whole_ball_exit`), and so right through a cone's side, coming
   out of its far side under what stands there, whose depth the judge
   couldn't settle (`_cone_far_exit`: its axis out `2 rho q / (1 - k^2)`
   in, its mouth there drawn out to `r q^2 / (1 - k^2)`). A slot right
   across a post's side and through it was built in two solids: a cut
   right across a side of what stands on a face, square to the way it
   stands, and through it, leaves what is beyond it held by nothing, where
   nothing stands on it but on its far end: CAN'T, at its foot too; at its
   far end it takes that end away and is asked about, as at a body's end;
   up its height, a slit, each side still stands (`_severs_standing`). A
   sealed dome 19.57 across, 0.8 thick, its rim bevelled 0.9 mm, failed
   (as every such dome had): its rim, bevelled before the hollow, was made
   by OpenCascade's chamfer, its leg round the ball a chord; it is made
   turned now (5.9), as on a dome not hollowed, and its hollow keeps the
   wall's thickness inside the bevel, the dome convex: the inner ball above
   the floor less what is past the bevel's line moved in by the wall, a
   ring taken from it where the hollow's corner reaches past that
   (`sphere._offset_bevel`; OpenCascade's bevel of the hollow's corner, as
   at a right angle, lay off it). And every construction offered for every
   item, written where it applies, on the fuzz's parts (seeds 0 to 4999)
   and the generator's (0 to 1400), found one more: generated parts 312's
   and 993's posts, turned in their faces, their vertical edges rounded,
   were offered those rounded early (5.5), which a turned tool refuses to
   write, and the build loop would have stopped there had their rounding
   on the part been refused: not offered now.
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_spec_curvedmouths.py` (five holes right through a
   ball round it, one under a boss's edge, and one all under it, said; the
   hole made first, the boss over it, and clear of it, built; beside a boss
   on a cone's side and up its slope from it, said; clear of it, built;
   beside a boss round a rod's side, built; right through a ball, and
   through a cone's side, a boss over where it comes out, said; clear of
   it, built; a boss on a cone, its construction with its round tools
   turned, written); `test_v2_spec_standingsevers.py` (a slot right across
   a post's side and through it, halfway up, at its foot, across its other
   side, a boss on its far end, and across a block on a block, CAN'T; at
   its far end, asked; not through, not all across, and up its height,
   built); `test_v2_plan_movedcuts.py` (a post on a boss's end at 30.6
   degrees round a rod, and on a pocket's floor on a ball, its joint
   rounded: built and judged); `test_v2_plan_ballbevel.py` (a dome
   hollowed sealed, its rim bevelled before its hollow, made turned and
   built); `test_v2_plan_alternatives.py` (every construction of generated
   part 312's items written, its turned post's edges not offered rounded
   early).
   `.github/test_seconds.txt`: the new files estimated.
56. *A tube's joint judged round its foot; what stands by a foot, a
   foot's rim, a joint on a ball, a hole's rim on a ball, copies joined
   side by side, and a tube over nothing, asked about or said; a dome on a
   ball in a bore, a sealed hollow kept through a rounding, a ball's
   standing feature sunk (designed and built 3 December 2026).* The broad
   fuzz again (seeds 4800 to 5999, built and graded: 1200 parts) found
   twelve parts accepted and not built as the spec has them, one of them
   any tube on a face, its joint rounded. The judge's oracle rounded a
   tube's joint round the box round its foot, its kind giving none of its
   own: round its outside now, as a rod's
   (`forge_checks.items.oracle.tube`; a tube 10.62 across on a block's
   face, its joint rounded 0.4 mm, failed; on a block's top, the judge
   stopped). A hole right through
   a ball, a boss made after it beside its mouth, its rim bevelled last:
   OpenCascade's bevel made an invalid solid; what is on a ball's surface
   or a cone's side within a rounding (a bevel) of a cut's rim there is
   asked about as on a flat face, each held as the cap within its reach of
   its point (`_curved_rim`), and so within a rounding of a joint there,
   or under its foot (`_curved_joint`: a slot under a boss's foot on a
   ball, its joint rounded 0.4 mm, held 0.015 mm loosely). Two blocks 1.8
   mm apart on a block's side, their joint bevelled: their sides on one
   line ran on into each other as one edge; Forge doesn't round such a
   joint yet (UNABLE, `joints_joined`), nor, beside the fifty-fourth
   part's boxes, the far rims of rods overlapping so (four rods in a small
   circle on a dome's flat face, bevelled: `copies_joined`, any body
   now). A dome on a ball standing in a tube's bore made no solid with the
   part: the ball is made with its poles along its way out, and what
   stands on it is cut by its ball turned alike now (`chain.seams`, as its
   hollow's inner ball is); and a dome there whose foot (following the
   ball's curve back past its point) reached the bore's wall was refused
   by the judge's placement alone: the solver counts that foot now
   (`_foot_sag`). A hole in a tube's bore under a tab's foot, the bore's
   rims bevelled: OpenCascade's chamfer rebuilt the solid from the shell
   it rounded and left out the hollow the tab sealed; the hollows a
   rounding loses are put back as they were
   (`forge_occ.make._voids_kept`). A rod on a block's side as thick as the block is high,
   the block on a rod's end: its side lay along that end's face, a line
   on which the part meets itself: asked how far clear of it, as against
   a hollow's wall (`_against_its_foot`). A tube on a cone's top, its bore
   wider than the top, met it nowhere: asked, as a body that doesn't meet
   its face (`SolveKind.bore_reach`). A tube on a post's side by its foot,
   the post's joint bevelled: the bevel runs up the post's side into it:
   asked, as what is by a foot on the face it stands on (`_joint_sides`).
   A cone on a rib's end, overhanging it to one side, its rims rounded:
   the rim round its foot runs off the end partway, an edge ending at the
   end's edge; and past it all round, leaving its foot at a slant, the
   round runs in over the foot further than its size: Forge doesn't round
   either yet (UNABLE, `rim_runs_off`); a rod there, rising square, is
   rounded where the round keeps clear of the rib's end, and asked about
   where it doesn't. And a boss or a post on a whole ball nothing is cut
   into has a second construction: its prism carried to the ball's centre
   plane, joined without the ball's subtraction (5.3), the same solid.
   One part is left as OpenCascade refuses it (UNABLE when run: seed 5965,
   a post on a narrow cone's side 10 degrees off a frame axis, its union
   warned; a post at 30 degrees, or a cone half again as wide, is built).
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_spec_footedges.py` (a rod along the end a block
   stands on, said; a thinner one built; a tube over a cone's top, said; a
   tube by a post's foot, its joint bevelled, said; the post taller,
   built; a cone's foot's rim off a rib's end, partway and all round,
   UNABLE; its top rim, built; a rod's, built, and rounded more than keeps
   clear, said; a slot under a boss's foot on a ball, said; clear of it,
   built); `test_v2_plan_ballinbore.py` (a dome on a ball in a tube's
   bore, built and judged; its foot in the bore's wall, said by the solver
   and the judge alike); `test_v2_plan_sealedvoid.py` (a hole sealed under
   a tab in a tube's bore, the bore's rims bevelled: two shells, built and
   judged); `test_v2_spec_curvedmouths.py` (a hole's rim bevelled on a
   ball, a boss made after it within the bevel, said; clear of it, built);
   `test_v2_plan_rimrounds.py` (two blocks side by side, their joint
   bevelled, UNABLE; two rods so, rounded, built); `test_v2_plan_alternatives.py`
   (a boss and a post on a ball, sunk: the same solid).
   `.github/test_seconds.txt`: the new files estimated.
57. *Copies of a body just touching, what stands all within a body
   standing on the same face, a cut coming out by a rounded rim on a ball,
   asked about; a turned round-ended tab's joint, and a joint over a round
   face's edge, rounded; a rounding's closer retry bounded in time
   (designed and built 3 December 2026).* The broad fuzz again (seeds 6000
   to 9999, built and graded: 4000 parts) found six parts accepted and not
   built as the spec has them, one of them OpenCascade's own. Six domes in
   a circle on a rod's end, each just touching the next: copies of a body
   may overlap (they join), but round ones whose outlines are tangent meet
   along a line (round a dome's foot, at a point) where the part meets
   itself, and were built with the face's own between them: asked, apart
   or overlapping (`_check_touching_copies`). A post inside a block
   standing round it on the same face, its top edges rounded, OpenCascade
   found none: what stands on a face all within a body standing there too
   is lost in it, asked as on a face inside another body (`_check_buried`,
   which had left what stands on the same face to the lid's rule for cuts;
   its box's corners, the middles of its edges and faces and its middle
   each within the body, so that what stands in a tube's bore, wider than
   it, isn't; and a solid round body holds its axis now, which
   `_common.in_rod` had left out, a point on a rod's axis held outside it).
   A hole up through a dome from its flat face, coming out 0.14 mm from the
   rim of a hole on its surface, that rim rounded 0.4 mm: OpenCascade's
   round made an invalid solid; what comes out on a ball's surface or a
   cone's side (up through a dome from its flat face, right through a whole
   ball or a cone's side) is held, within a rounding of a cut's rim or of a
   joint there, as the circle its mouth comes out in, as a cut coming out
   on a flat face is (`placement.curved_exits`). A round-ended tab turned
   in a rod's end, its joint bevelled, crashed the planner: its faces were
   named nothing; they are named as an unturned tab's now, turned with it
   (a turn carries its faces' names), and its joint found as a turned box's
   is (`tab._turned_round_tab`). And a block on a rod's end hanging over its
   rim, its joint rounded 0.4 mm, was failed by the judge alone: the judge
   rounds the joint on under the overhang, round the rod's side, as under
   one over a plate's edge, which the planner took a plate's sides alone
   for. Taken now (`edges._joint`), OpenCascade makes no rounding of all
   the joint's edges at once there, and a second construction rounds it in
   two (V2-stage4.md 5.10: the foot first, then under the overhang); what
   is round (a rod, a cone, a tube) hanging over its face's edge OpenCascade
   rounds neither way, and over a cone's end's rim the side below slants,
   where the judge holds the corner square (a block there, rounded in two,
   failed): UNABLE by its spec (`joint_hangs_over`; V2-gaps.md).
   A rod's so, bevelled, never finished: OpenCascade's chamfer, made again
   with its surfaces approximated closer where the first holds the solid
   only loosely, ran on without end, and nothing could stop it. Such a
   retry is tried first in a worker process now, given 100 times the first
   rounding's time and a minute at least, and left out where it doesn't
   end, the build going on (`forge_occ.bounded`; none of the fuzz's first
   hundred parts here retried a rounding at all). One is OpenCascade's own,
   UNABLE when run: a dome's grid on a rod's end round a round-ended tab,
   held 0.01 mm loosely (seed 6859; the domes alone are built); so is the
   fifty-sixth part's post on a narrow cone. Every other check of the fuzz
   is as it was: its narrower fuzzes of turned, leaning and round-side
   items (fuzz 21 and 24) and of items in a bore (fuzz 20) say and build
   alike; of 1000 parts on balls and cones (fuzz 22), four more are asked
   about what stands all within a body standing on the same face (each is),
   and three the fifty-fifth part's question of a cut's mouth under what
   stands there.
   Of seeds 0 to 499, none is asked anything otherwise (the generator is as
   it was).
   Tests: `tests/test_v2_spec_footedges.py` (six domes just touching,
   said; overlapping, built; a post within a block round it, said; the
   block beside it, built; a post within a rod round it, said; in a tube's
   bore wider than the bore, built); `test_v2_spec_curvedmouths.py` (a hole
   up through a dome coming out by a hole's rim rounded, said; further from
   it, built; right through a ball, coming out by a rounded rim across it,
   said); `test_v2_plan_turn.py` (a turned round-ended tab's joint, rounded
   and bevelled); `test_v2_plan_jointintwo.py` (new: a block over a rod's
   end's rim, its joint rounded or bevelled, over it both sides, over a
   tube's bore, made in two; within the end, or over a plate's edge, as
   before; a rod or a cone over a rim, a plate's edge or a bore, and a
   block over a cone's rim, UNABLE);
   `test_v2_occ_bounded.py` (new: that bevel's closer retry cut off and
   refused, saying so; a fillet's made as before; edges not on the shape
   not tried).
   `.github/test_seconds.txt`: the new files estimated.

58. *Copies whose joints' roundings meet, and a copy lost among its
   others, asked about; a cut's mouth beside what stands on a cone held as
   each lies; what stands on a turned ball cut by it unturned where that is
   refused (designed and built 3 December 2026).* The exit pairs of the
   fifty-sixth part's commit failed four of their 10,000 generated parts
   (none of the fifty-fourth's): two asked the fifty-fifth part's question
   of a cut's mouth under what stands on a cone (a hole 1 mm below a post's
   foot, a slot beside a block), each held as the circle round its outline,
   the post's reaching out past its corners; each outline is held now as it
   lies, what stands there as it stands upright moved onto the surface, seen
   along the cut's axis (`placement._apart_there`), and they are apart. And
   two refused every way: rods on balls standing round a tube's side, and
   small balls on such balls, cut by the ball they stand on turned as it is
   made (the fifty-sixth part's seams), OpenCascade made two solids or
   warned of the union; a last construction cuts them by the ball made as
   before (V2-stage4.md 5.8, `unseamed`: the same ball), and both build and
   pass. The broad fuzz again (seeds 10000 to 10399, built and graded: 400
   parts) found two more. Four posts round a ball's pole, their corners
   0.34 mm apart, their joint bevelled 0.5 mm: OpenCascade made no bevel,
   nor at 0.15 mm, and made one at 0.1 mm; two posts on a plate side by
   side 0.45 mm apart, bevelled 0.5 mm, refused, and turned to point corner
   to corner 0.6 mm apart, bevelled 0.25 mm, built otherwise than the
   definitions say. Each copy's joint rounding runs out round its foot by
   its size, a bevel's mitred at a box's corners (its two faces meet out
   there, its size's diagonal away); where two copies' bands meet they run
   into each other, as a cut's copies' rims rounded within twice its size
   do: asked, further apart or smaller (`_copies_near`; on a ball's surface
   or a cone's side, each held as the cap round its foot). And a grid of
   nine cones on a block's side, 1.6 and 2 mm apart: the middle one lay all
   within the eight round it, none of which held it alone, its side nowhere
   on the part and its size unmeasurable: what stands on a face all within
   the others standing there is lost in them, asked (`_check_hidden`, held by
   points within it each within one of the others).
   And many copies: a plate with 400 posts, their joint rounded, took a
   minute and a half to check, the fifty-sixth part's joints joined asked
   of every pair of them; 1600 holes, their rims rounded, nearly a minute,
   what is on the face read again for each. Pairs whose boxes are apart are
   passed over, and what is on a face read once: 3000 posts, bosses or holes,
   their joints or rims rounded, check in seconds.
   Every other check of the fuzz is as it was: its narrower fuzzes say and
   build alike (of 1000 parts on balls and cones, one the fifty-fifth part
   asked about, a slot beside a block on a ball, is apart as it lies, and
   built), and of seeds 0 to 499 none is asked anything otherwise.
   Tests: `tests/test_v2_spec_copyjoints.py` (new: the posts round the
   pole, bevelled 0.5 and 0.15 mm, said; 0.1 mm, and further from the pole,
   built; two posts side by side 0.45 mm apart, said, 1.2 mm, built;
   corner to corner 0.6 mm apart, said, 0.8 mm, built; the nine cones,
   said; further apart, built; 1600 posts, their joint rounded, and 1600
   holes, their rims rounded, checked in seconds); `test_v2_plan_exitfinds.py` (new: the
   generated parts 4390 and 8495, not asked; 163 and 2266, built unseamed
   and judged).
   `.github/test_seconds.txt`: the new files estimated.

59. *A cut within another round a side asked about; a spec plane all but
   all within the judge's zones not measured (designed and built 3
   December 2026).* The broad fuzz again (seeds 10400 to 11599, built and
   graded: 1200 parts) found two parts accepted and not built as the spec
   has them. A round-ended slot round a rod's side within a square-ended
   one 4.5 degrees round from it, as wide and twice as deep: OpenCascade's
   cut removed nothing. On a flat face a cut wholly within another's mouth,
   no deeper, is asked about (the fifty-second part); round a side alike
   now, each cut as it is, square to the side at its point from the plane
   touching it there: the points of the one within the rod, every one
   within the other (`placement._check_side_within`; at each point of its
   outline, where its line into the side meets it and at its depth, each
   bound on the other being straight along that line). And a slot 1.13 wide
   on a pocket's floor, its rim bevelled 0.6 mm: its length and its place
   were failed, its end walls found nowhere. The judge bounds the part by a
   zone round each corner where the bevel's faces meet, saying nothing of
   it there, and those zones took all but a sliver of each end wall: a
   plane of the spec too little of which is on its surface (less than three
   half-millimetre squares), the rest within such zones, isn't measured
   (`forge_checks.compiler.CompileContext.seen`), as a cut's sides within its
   rim's rounding's zone round a side aren't (said, never failed; face
   accounting holds the walls).
   Every other check of the fuzz is as it was.
   Tests: `tests/test_v2_spec_copyjoints.py` (a slot round a rod's side
   within another, said; deeper, and beside it half within, built; the
   bevelled slot on a pocket's floor, built and judged).
60. *A copy on another, and what is all within one round body, asked
   about; what runs along a face's own axis on copies of a face facing
   different ways UNABLE (designed and built 3 December 2026).* The
   fifty-eighth part's question of what stands on a face all within the
   others standing there, among three or more, named them all: the random
   specs the judge's tests draw found six domes in an arc 90 degrees apart
   on a shelled block's inner face, the first on the fifth, asked about and
   named by a tab standing beside them too. Named now by what holds it (its
   other copies, or each other item one of its points is within); and two
   copies at the same place (an arc of two 360 degrees apart), and what
   stands all within one round body standing round it on the same face, its
   box's corners out of it (a dome 8 across in a rod 10 across:
   `_check_buried` holds those by its box's corners and middles), are asked
   about too, said as one within one. Held by the points within it on a
   grid across its box, and now by the points just within its surface
   along the grid's lines too (each found between a point within it and the
   next out of it, to a ten-thousandth of their distance): a dome 11 across
   on a rod 10 across standing round it, its foot out of the rod between the
   grid's points, was asked about, and isn't (`placement._surface_held`).
   The fifty-eighth part's test of a boss and a post on a ball listed their
   constructions without the last it added (`flush unseamed`): it lists it.
   The broad fuzz again (seeds 11600 to 13199, built and graded: 1600
   parts) crashed the solver once: a round-ended tab on the ends of five
   rods standing round a tube's bore, its thickness along the ends' own u.
   On one rod's end u is the part's y, on the next its x; everything after
   the solver reads an item as placed on its first copy (`as_placed`), and
   the tab on the second was made with its thickness along the end's own
   normal. A slot or a rib along u there crashed the planner, or was built
   across the rods past the first and failed. What runs along a face's own axis
   (a slot's or a rib's along, a tab's thickness along) on copies of a face
   facing different ways is UNABLE where that axis is a different axis of
   the part on each, for now (`placement._runs_alike`; V2-gaps.md, closed
   by 4b.4 with each copy as placed on its own face); along an axis they
   share (their v, the side's axis) it is built. Holes off the middle of
   such ends, along their u and v, are placed so, and the judge measured
   the copies past the first along the first's u: their place is held by
   where their faces are, as the oracle builds them, as a turned copy's is
   (`forge_checks.compiler.CompileContext._place`).
   Tests: `tests/test_v2_spec_lostcopies.py` (new);
   `test_v2_plan_alternatives.py` (the ball's constructions).
61. *A hollowed dome on a block's side judged; a ball made with its poles on
   the one round thing on it, and what stands in a bore cut by its side
   widened (designed and built 3 December 2026).* The
   broad fuzz of the solver and the judge, run on (seeds 1000 to 19999,
   placed by both), found a dome 6.53 across on a block's -x face, hollowed
   with 1.2 mm walls, its flat face closed: the solver placed it, the judge
   refused it, its walls leaving no hollow inside. The judge read the
   dome's radius off its box along x, which, standing out of -x, is its
   height, half as much: read across it now, square to its way up
   (`forge_checks.items.place.sphere.Sphere.hollow`); the hollow is the
   solver's, and it is built and graded. And the fuzz of balls, domes,
   cones and rods standing in a tube's bore (the forty-seventh part's), run
   on (seeds 300 to 1199), found a ball 3.7 across in the bore of a tube
   standing round a rod's side at 224.5 degrees, a hole 1.4 across right
   through it 22.5 degrees from its pole: a ball standing round a side is
   made with its poles along its way out, and the hole's side met it along
   a curve OpenCascade held 1.3e-4 mm loosely, every way the hole was made.
   A ball or a dome with one round thing alone on its surface (a hole, a
   boss, a round pocket: its axis through the centre), off its way out, has
   a construction before its poles out with its poles on that thing
   (V2-stage4.md 5.8, `poled`; `Sphere.poles_on`), the thing's side meeting
   it along one of its own circles: the search tries the ball so, and it
   builds and passes (a round pocket 14 degrees from such a ball's pole,
   held 4.7e-3 mm loosely, too). And a ball or a dome moved with what it
   stands on (a dome on the far face of a boss on a ball) is made upright,
   turned clear of what is on it about its centre so; what is on it was
   seen where it is on the part, tens of millimetres off, and the turn
   cleared nothing: seen upright too now (`forge_plan.seams.ball_motion`).
   That fuzz found a ball 1.6 across in such a bore too, whose union with
   the part warned every way: what stands in a bore is cut by the bore's
   side, its own side on the bore's, and OpenCascade failed to intersect
   the two. It has a construction cut by the side widened into the wall
   (V2-stage4.md 5.11, `widened`: half the wall, a tenth of a millimetre at
   most), the same part, and it builds and passes.
   The broad fuzz of built and graded parts again (seeds 13200 to 17999:
   4800 parts) found nothing more; nor did the narrower fuzzes run on (the
   forty-ninth part's round-ended tabs, seeds 200 to 399; the forty-eighth
   part's pockets round a side, 200 to 399; the forty-fourth part's things
   on a ball's or a dome's surface standing round a side, on a ball or a
   cone, 600 to 799). Over their first seeds, the narrower fuzzes of the
   forty-seventh to the forty-ninth parts build as before.
   `docs/definitions/place.md` and `frame.md` say the sixtieth part's.
   Tests: `tests/test_v2_checks_sidedomes.py`, `test_v2_plan_ballpoled.py`,
   `test_v2_plan_borewidened.py` (new).
62. *What runs along a face's own axis on copies of a face facing different
   ways built (designed and built 3 December 2026).* The sixtieth part made
   what runs along a face's own axis (a slot's or a rib's along, a tab's
   thickness along) UNABLE on copies of a face facing different ways where
   that axis is the part's y on one copy and its x on another (the ends of
   pegs round a rod's side, or in a tube's bore, along their u), every
   program after the solver reading an item as placed on its first copy.
   Kept as the face's own now where the copies name it otherwise
   (`placement._runs_kept`), it is read on each copy's face as that face's
   first or second axis: by the solver as it stands each copy and holds
   its outline (`runs_along`), the planner as it makes each copy's tool and
   finds its edges (`_runs`), the views, and the judge's measures of a
   slot (`CompileContext._choice_for`; its oracle read each copy's own
   already). Slots, round-ended and square-ended tabs and ribs along u on
   pegs round a rod and in a tube's bore, at frame angles and off them,
   their rims and edges rounded, are built and pass. The register's row is
   closed.
   Of seeds 0 to 499, none is asked anything otherwise, and the solver
   places them as before.
   Tests: `tests/test_v2_spec_lostcopies.py` (built and judged).
63. *A cut's rim on copies past a moved one found where each is; a rim's
   rounding leaving a sliver of its face, and copies side by side, their
   far edges rounded, said (designed and built 3 December 2026).* A fuzz of what is put on copies of a face
   facing different ways (pegs round a rod's side or in a tube's bore, on
   their ends a slot, a tab, a rib, a hole, a post or a pocket along their
   u or v, turned or in a row now and then, its edges rounded now and then)
   found six pegs round a rod from 0 degrees, a slot on each end, its rim
   rounded: the judge failed the part, the slot's rim on the peg at 180
   degrees left square. The pegs at 60, 120, 240 and 300 degrees are made
   upright, as at the frame axis below them, and moved; those at 0 and 180
   are not. The rim of a cut on a moved copy is found as it is cut upright,
   then moved, and the planner's finder kept that copy's motion for the
   copies after it: the rim at 180 degrees was looked for where the one at
   120 was moved to, 30 degrees round, and the rounding found nothing there
   (`forge_plan.edges._cut_rims`: each copy's own now). Holes, slots and
   pockets so, their rims rounded, are built and pass.
   The same fuzz found a rectangular pocket on each end, its corner 0.22
   mm from the end's rim, its own rim rounded 0.19 mm: OpenCascade made an
   invalid solid every way (0.15 mm built). A rounding of a cut's rim within
   its size of the face's edge runs off it (asked);
   within that and twice `SLIVER` more (0.1 mm) it leaves a sliver of the
   face between them, as a rounding as big as fits leaves one beside its
   edges: asked too (`rim_reached_into`). And two posts on each end in a row
   as far apart as they are wide, their top edges rounded: OpenCascade's
   edge ran on past one onto the other. Side by side, a side of each along
   the other's, their far faces are one, as copies that overlap have: UNABLE,
   as theirs is (`copies_joined`; V2-gaps.md, its row widened).
   The fuzz (seeds 0 to 499) builds and passes otherwise.
   Of seeds 0 to 499, none is asked anything otherwise.
   Tests: `tests/test_v2_spec_lostcopies.py` (six pegs, a slot on each end,
   its rim rounded); `test_v2_spec_rimsliver.py` (new).
64. *Copies of a cut, or of what stands, just touching asked about (designed
   and built 3 December 2026).* The sixty-third part's fuzz, run on (its
   seeds 600 to 1299, bevels too from 1100), found two holes 2.5 across in a
   row 2.5 apart on each end of five pegs in a tube's bore: just touching,
   the material between them is nothing along a line, and the part was
   built with a wall there where the spec has none (the judge failed it).
   Copies of a cut, or of what stands and may not overlap (a boss), just
   touching, their round outlines tangent, are asked about, as copies of a
   body just touching are (the fifty-seventh part): apart
   (`placement._check_touching_apart`; each disc held near the others by a
   grid as wide as two of the widest, so 1600 copies check at once).
   Of seeds 0 to 499, none is asked anything otherwise, and the solver
   places them as before; the broad fuzz of built and graded parts again
   (seeds 18400 to 25199: 6800 parts) found nothing more, nor did the
   forty-seventh part's fuzz (seeds 1200 to 1499) and the forty-fifth's (650
   to 849).
   Tests: `tests/test_v2_spec_touchingcuts.py` (new);
   `test_v2_spec_placement.py` (three holes 4 across in a row 4 apart, just
   touching, now asked about; 4.1 apart, asked nothing).
65. *A round item turned in its face bounded by the judge as the solver does
   (designed and built 3 December 2026).* The broad fuzz of the solver and
   the judge, run on (its seeds 20000 to 199999), found one difference: a
   cone 0.7 across at its foot and 2.78 at its far end on the far face of a
   post turned 22.9 degrees, bounded by the judge by a box as wide as its
   foot, by the solver by one as wide as its far end. What is turned in its
   face is bounded by its footprint turned; what is round is the same
   turned about its axis, and its box is the one it had, as wide as its
   widest (`forge_checks.place._turned_copy`). It is built and passes.
   The broad fuzz of built and graded parts again (seeds 25200 to 26799)
   found nothing more, nor did the sixty-third part's fuzz (seeds 1300 to
   1499, bevels too).
   Tests: `tests/test_v2_checks_turnedflare.py` (new).
66. *What is cut into a thread, what stands in its groove's way, a base open
   over a cut, a B-spline's box, a dome's pole on a hole's wall, a
   countersink from inside, and letters a cut goes out through (designed and
   built 3 December 2026).* A new fuzz of what the broad one leaves out
   (holes counterbored and countersunk, letters engraved and embossed,
   threads on rods and bosses of a metric size, starts off a face and second
   directions, among parts of every kind; its seeds 0 to 3199) found:
   - an M5 rod a hole 0.97 mm across runs through, threaded all along,
     failed by the judge: the hole's wall stood among the flanks, 0.47 mm
     off the thread's profile. What is cut into the threaded stretch (a hole
     across it, a pocket, a letter in its end) is cut into the thread too:
     the judge leaves out of the thread's points those on what other items
     make (`forge_checks.kinds.thread`, its helix naming the thread's and
     its rod's own), and takes no line's entering what another item cuts
     away for where the thread starts (an M8 rod threaded 8 mm of 20, a
     hole across it just short of that: the thread was found to start at
     the hole);
   - an M20 rod's end bevelled 0.32 mm, then threaded: the bevel lies all
     within the thread's zone, left only on its crests, and the judge
     looked for its cone and found none. A rounding round a rim none of
     whose section is on the part's surface where the oracle knows it, as
     a straight one's already was, is not measured; face accounting holds it
     (`forge_checks.compiler._rim_on`);
   - an M4 peg in a tube's bore, threaded all along: the bore's wall rises
     round its foot, and the groove would cut into it (OpenCascade refused:
     the thread took more than a whole rod's groove). What else is where a
     thread's groove is cut, in the middle of its depth and just outside
     the rod where the groove is carried past it (the wall a peg's foot is
     carried into, a boss round the side), is asked about: the thread
     stopping short of it, or the two apart (`items.checks.thread`);
   - an M4 boss round a rod's side, threaded all along: its groove's end lay
     on the plane touching the rod at the boss's point, along a line on it,
     and OpenCascade's cut left a shell open. Its run-out is the build's
     (thread.md): on a rod standing round a side, on a ball or on a cone, a
     hair (0.02 mm) short of its foot (`forge_plan.threads`);
   - a rod 12 mm across standing on a block's face, letters engraved under
     its foot, its ends bevelled (`both`): standing on the face its base has
     no outside edges, and `both` bevels the rest, but over the letters its
     base is open, with edges round it, which OpenCascade could bevel no
     more than over a pocket there, nor round (a pocket made after the rod
     is cut into the face under it alone: built, its bevel not as the spec
     has it). What is cut into the face under the foot of a body whose
     edge set holds its base's edges with others is asked about: apart, or
     the base left out (`_common.base_over_cut`);
   - a dome 9.83 mm across, its rim rounded 0.99 mm, failed by the judge:
     OpenCascade makes the rounding a B-spline, whose optimal box fell
     3.6e-3 mm short of it at its seam, and the points of the spec's
     surface there were taken for far from all the part. A face whose
     surface or an edge of it has no closed form has its poles' box added
     to its own (`forge_occ.view.BrepView._face_boxes`);
   - a hole 2.08 mm across up through a dome 15.87 mm across from its flat
     face, 1.04 mm off its middle, its wall through the dome's pole:
     OpenCascade's cut warned every way. A ball or a dome a pole of which
     lies on a round cut's wall is tried, where all else is refused, made
     with its poles where the cut's axis meets it (5.8;
     `Sphere._pole_on_a_wall`);
   - a hole countersunk from inside a tube's bore: its countersink's
     cylinder and cone meet in the plane touching the bore at its point,
     along a circle the bore touches at either end of the line along it
     there, and OpenCascade's cut warned or made an invalid solid at most
     angles round the bore. UNABLE for now (`placement._side_instances`;
     4b.2's hole wizard closes it): from outside, and counterbored from
     inside, it is built;
   - a hole out through everything in front of a face (its second
     direction), letters 1.32 mm high embossed round its mouth: through
     everything went 1 mm out, as past nothing, the letters having no box,
     and left their tops over it. Letters embossed on a flat face reach as
     high as they stand, in the solver's and the judge's alike
     (`placement._placed_corners`, `forge_checks.place._placed_corners`);
   - a rib round a tube's bore cut off by a hole through everything: a
     CAN'T, as the pipeline finds it (`forge_occ.apart`), the fuzz's own
     building aside.
   Each is built and passes, or is asked about or said. Of seeds 0 to 499,
   the generator's parts are asked nothing more, and the solver places them
   as before. Found, for the next part: a counterbored hole on a ball and
   another into its counterbore's edge, OpenCascade's cut leaving the ball's
   surface over part of the second's mouth (the judge failed it); a tab
   standing across a post's top edges, which a bevel of them runs into
   (OpenCascade refused it; on a flat face too); a hole's rim rounded round
   a rod's side, OpenCascade refusing it; a post on a ball with letters on
   one side and a boss on another, failed by the judge (the sixty-seventh
   part closes the tab's and the letters').
   Tests: `tests/test_v2_checks_threadcut.py`,
   `tests/test_v2_spec_baseovercut.py`, `tests/test_v2_occ_splinebox.py`,
   `tests/test_v2_plan_polecut.py`, `tests/test_v2_spec_insidesink.py`
   (new).

67. *Letters on a face of what is moved read up its own way, and what stands
   across edges a rounding rounds asked about (designed and built 3 December
   2026).* The sixty-sixth part's fuzz, run on (its seeds 3200 to 3599), and
   what it had found for this part:
   - the word "hi" engraved on the side of a post standing on a dome 51
     degrees from its top, failed by the judge: the planner read the
     letters' up as the face's second axis named as it stands upright, the
     part's z, not moved with the post. On a face of what is moved, its
     letters' up is moved with it, as the oracle makes them, upright then
     moved (`forge_plan.letters.letters_step`; text.md). Letters on a
     pocket's floor on a ball, a countersunk hole there too, built in two
     solids so, are built;
   - a round-ended tab on a ball beside a post, standing across one of its
     top edges, those bevelled 0.56 mm, and a round-ended tab across a
     post's top edge on a plate: OpenCascade refused the bevel every way.
     What stands across edges a rounding (a bevel) rounds, its material
     over them, the edge going on past it either side, is asked about
     (`_common.stood_across`; edges.md); an edge all within it, or running
     into it at an end, is built (a block beside a post over one of its top
     edges and the ends of two more; a rod on the ball over the ends of
     two). A round-ended tab holds its material up to its round end and
     within the half-circle there (`Tab.holds_point`).
   Of seeds 0 to 499, the generator's parts are asked nothing more, and the
   solver places them as before; the solver and the judge agree on seeds 0
   to 999 of the broad fuzz as before. Found, for the next part: a post
   round the side of a tube itself round a rod's side, its vertical edges
   rounded (OpenCascade's rounding invalid every way; round a tube alone, it
   builds); a counterbored hole on a ball and another into its
   counterbore's edge (the sixty-sixth part's); a hole's rim rounded round a
   rod's side, OpenCascade refusing it.
   Tests: `tests/test_v2_plan_movedletters.py`,
   `tests/test_v2_spec_stoodacross.py` (new).

68. *A counterbore or a countersink leaving a sliver of its hole asked about,
   a countersink's strip left by a bevel of its rim judged, and what is on a
   pocket's floor within a rounding of its rim asked about (designed and
   built 3 and 4 December 2026).* The sixty-sixth part's
   counterbored holes on a ball, one 0.04 mm deeper than its counterbore,
   another hole into the counterbore's edge: OpenCascade's cut left the
   ball's surface over part of the second's mouth, and the judge failed it
   (0.6 mm short of the hole's floor, it builds and passes). A counterbore
   or a countersink leaving less than 0.1 mm of a blind hole below it, a
   sliver of its wall, is asked about, as a rounding leaving a sliver of a
   face is (`Hole.check_shape`). The fuzz run on (its seeds 3600 to 4799)
   found a hole countersunk 4.15 mm across at 120 degrees, its rim bevelled
   0.86 mm of the countersink's 1.2 mm slant: the judge's points didn't fix
   the strip of cone left (inconclusive). The judge covers it as finely as
   that strip needs (`forge_checks.items.compile.hole`), and a hole's wall
   below its counterbore or countersink so too (a hole in a tube's side,
   0.21 mm of its wall below its counterbore, failed so). Run on to 5199,
   it found a round pocket 2.86 mm across in a rod's end, its floor's rim
   bevelled 0.61 mm, a hole 1.01 mm across on its floor 0.67 mm off its
   middle: the bevel fills the corner round the floor after the hole, and
   OpenCascade made none. What is on a pocket's floor within a rounding (a
   bevel) of its floor's rim is asked about, as round a body's edges
   (`_common.floor_reached_into`; edges.md). Of what it had found, two
   OpenCascade refuses every
   way Forge makes them, said so (a gap: `forge_occ/planned.py:run`,
   closed with Forge's own geometry, V2-stage4b.md 3.1): a post round the
   side of a tube itself round a rod's side, its vertical edges rounded, at
   one angle round the tube (at three others, and round a tube alone,
   built; not by the tube's seam); a hole's rim rounded 0.88 mm round a rod
   5 mm across (0.5 mm, built).
   Tests: `tests/test_v2_spec_floorrim.py` (new);
   `tests/test_v2_spec_insidesink.py` (its counterbores on a ball, the
   bevelled countersink, the counterbore in a tube's side).

69. *A joint rounded or bevelled twice said (designed and built 4 December
   2026).* The sixty-sixth part's fuzz, run on (its seeds 5200 to 5999),
   found a post's joint with the block it stands on bevelled 0.21 mm, then
   0.94 mm: the second found no edge, and the part was built with the first
   alone, which the judge failed. An edge is rounded or bevelled once
   (edges.md): a joint another rounding has already, named from either side,
   is the writer's to fix, as a body's own edges are
   (`_common.earlier_joint`).
   Tests: `tests/test_v2_spec_jointtwice.py` (new).

70. *A box's foot hanging off its face at a corner, rounded by the face's
   edge, asked about (designed and built 4 December 2026).* The fuzz run on
   (its seeds 6000 to 6399) found a block 9.89 by 8.47 mm on a dome's flat
   end 11.09 mm across, its corners just off it, its edges all rounded
   0.64 mm: OpenCascade made no fillet. Past the face a foot's rim is an
   edge, its rounding running in over the foot by its size; at a corner off
   the face the roundings of its two edges meet, and where the face's edge
   runs through that, OpenCascade makes none, every way: so a block on a
   rod's end, its corners just off it; one hanging 0.5 mm off a plate's
   edge, rounded 0.6 mm (0.7 mm off, built); and one whose corner lies just
   on a tube's bore's rim, its side over the bore. An edge running off the
   face partway, the face's edge crossing it away from its corners, at a
   slant or square, is rounded (built and judged, as is a rounding of
   0.2 mm at those corners). A corner of a box's foot off the face, or on
   its edge with an edge of the foot running off it there, the face's edge
   within the rounding's size of both its edges, is asked about: further
   onto the face or off it, or a smaller rounding (`_common.rim_runs_off`;
   edges.md).
   Tests: `tests/test_v2_spec_footcorner.py` (new).

71. *A cut's rim on a ball or a cone rounded or bevelled no more than its
   wall is high (designed and built 4 December 2026).* The fuzz run on (its seeds
   6400 to 7599) found a pocket 3.72 by 3.63 mm and 1.11 mm deep on a ball
   21.17 mm across, its rim bevelled 0.82 mm: OpenCascade made an invalid
   solid. A cut on a ball is cut from the plane touching it at its point
   (place.md), and the ball falls away under its outline: its walls are 0.79 mm
   high at its corners, and the bevel took them whole there. As round a
   rod's side (the fifty-first part), a bevel of a cut's rim on a ball is
   at most its depth less how far the ball falls away under its outline's
   farthest reach (`_common.cut_rounding_limit`). A rounding's own ball,
   touching the ball's surface as it falls away, touches the wall further
   down than its radius (a hole 8 mm across and 2 deep, its rim rounded
   0.8 mm, its walls 1.2 mm high: OpenCascade made no fillet): it is at
   most `(R² − w² − (R − d)²) / (2 (R + w))`, its own ball above the floor
   (`_common.curved_rim_rounding`; edges.md), which the thresholds OpenCascade
   builds to agree with (0.6 mm on a hole 4 mm across and 1 deep built,
   0.65 mm not; at most 0.642 mm). On a cone's side so too, round it alone
   (the side doesn't fall away along its slope), at its narrowest under the
   cut (`placement._curve_fall`, what `_foot_sag` reads too): a hole 6 mm
   across and 1 deep halfway along a cone 18 mm across there, its rim
   bevelled 0.6 mm, OpenCascade made none (0.5 mm built; at most 0.45 mm);
   a square pocket 5 mm across there, 0.5 mm, built (0.7 mm not; at most
   0.63 mm).
   Tests: `tests/test_v2_spec_ballrims.py` (new).

72. *A hollowed box on what is moved ordered as it stands upright, a
   parabolic edge held by its face's box, and a cut that keeps something
   outside the body refused (designed and built 4 December 2026).* The broad
   fuzz run on (its seeds 27350 to 29399) and the sixty-sixth part's (7600
   to 8799) found three more. A block hollowed on a ball near its pole, its
   vertical edges rounded: the judge, putting the roundings of a hollowed
   body's own edges before its hollow (`forge_checks.place._order`), named
   them by the way the block stands, on a ball not a frame axis, and
   stopped on an assertion; round a rod's side and on a cone's alike. A
   moved copy's edges are named as it stands upright and unturned, then
   moved, as the oracle names them (edges.md). A slot running round the
   underside of a cone of 45 degrees, 177.3 degrees round it: each wall,
   square to the cone's slope, meets the cone in a parabola, and
   OpenCascade's boxes of each wall fell 0.01 mm short of the parabola's
   vertex; the judge, measuring a spec point by the faces whose boxes hold
   it, took OpenCascade's own distance there (0.0034 mm, to the edge) and
   failed the part. A parabolic or hyperbolic edge's box is its B-spline's
   poles', which hold it surely (`forge_occ.boxes`, the judge's view's and
   the after-checks' boxes in one place). And a hole right through a dome
   0.23 degrees off its pole: OpenCascade's cut kept its tool's end as a
   skin 0.06 mm under the dome's flat face, the part valid and its volume
   all but unchanged, and only the judge found it. What a cut keeps, or an
   intersection, lies in what it was made from: a vertex of the result, or
   a point along an edge, past the box surely holding it refuses the
   construction (V2-stage3.md 8.2; `forge_occ.aftercheck.check_within`), and
   the next is made (built and judged). Two more, a hole cutting a piece of
   a tab or of letters off a dome, come apart as the spec says: a CAN'T
   when run (`forge_occ.apart`).
   Tests: `tests/test_v2_checks_movedhollow.py`,
   `tests/test_v2_occ_conicbox.py`, `tests/test_v2_occ_skinkept.py` (new).

73. *A counterbored or countersunk hole's rim rounded no more than its
   recess holds (designed and built 4 December 2026).* The sixty-sixth
   part's fuzz run on (its seeds 8800 to 10399) found a hole counterbored
   2.19 mm across and 0.67 mm deep in a rod's end, its rim rounded 0.73 mm:
   its rim's wall is the counterbore's, 0.67 mm high, and OpenCascade made
   no fillet (0.62 mm, built). A counterbored hole's rim is rounded or
   bevelled no more than its counterbore is deep (`Hole.rounding_limit`;
   round a side, less how far the side falls away under the counterbore).
   A countersunk one's rim is the edge round the countersink's cone: a
   bevel of 1.3 mm of a slant of 1.21 mm, OpenCascade made none (1.1 mm,
   built); a bevel is no wider than the slant, and a rounding's round set
   back no further along it, `r tan(b / 2)` for a cone `b` off the face
   (3 mm round a countersink at 120 degrees, built: `Hole.bevel_limit`, a
   kind's limit where a rounding's and a bevel's differ; hole.md). The
   broad fuzz run on (its seeds 29400 to 31199) and the targeted fuzzes of
   parts 47 to 49 and 60 to 62 run on found nothing more (a hole through
   all through a sealed hollow, cutting a piece of its wall off, comes
   apart: a CAN'T).
   Tests: `tests/test_v2_spec_recessrims.py` (new).

74. *A ball made unturned where its turn is how a later item was refused, a
   nearest point off its face not trusted, and a started body held as made
   (designed and built 4 December 2026).* The broad fuzz run on (its seeds
   31200 to 32399) and the sixty-sixth part's (10400 to 11199) found four
   more. Two slots and a boss on a ball 10.12 mm across, the slots' rims
   bevelled 0.9 mm: the ball, turned as clear of its seam and poles as what
   is on it lets it, had its seam through a bevel, and OpenCascade's bevel
   was invalid every way. What is on a ball or a cone reaches round it on
   by the largest rounding of its rim or joint (`forge_plan.seams._on`),
   and a ball its definition turns has a last construction unturned, which
   the search reaches back to (V2-stage4.md 5.8). An M10 rod, a tube on its
   other end, failed by the judge's check of which end the tube is on: a
   point 16.5 mm over the threaded end was read inside, by its nearest point
   of the part, which OpenCascade found on a thread flank's surface 0.35 mm
   past the flank's end, beyond the part, its normal pointing back down. A
   nearest point found inside a face counts only where the face's boundary
   holds it; otherwise the side is OpenCascade's classifier's, and the
   distance no less than a sound mesh's and its deviation
   (`forge_occ.view.BrepView._feet_on_faces`). A rod 15 mm across sunk
   2.33 mm into an M5 rod's threaded end: the groove there cut into it, and
   OpenCascade refused the thread; the solver read the sunk rod from its
   face (its sunk stretch missed, and as far past its far end). A body
   started off its face, or going on behind it, is read as made, its base
   so far behind the face (`placement._inside_body`, `_behind`), and the
   thread in its way is asked about. One OpenCascade refuses every way: a
   rod 1.79 mm across on the side of a cone 3 mm across there, its joint
   rounded 0.89 mm (0.4 mm, built): UNABLE when run (a gap:
   `forge_occ/planned.py:run`, closed with Forge's own geometry,
   V2-stage4b.md 3.1). Run on (to 11999 and 32999), they found two more,
   scheduled (V2-gaps.md, 10): a hole through everything, its wall just
   touching the underside of a post it goes through; a hole on a pocket's
   floor where a hole through everything has taken the floor away.
   Tests: `tests/test_v2_plan_ballunturned.py`,
   `tests/test_v2_occ_threadfeet.py` (new).

75. *A round cut all within another's, and one whose wall just touches a
   box's side, asked about (designed and built 4 December 2026).* The two
   the seventy-fourth part's fuzz runs found, closed. A hole 1.04 mm across
   on a round pocket's floor in a rod's side, where a hole 4.16 mm across
   through everything comes out of the rod across the pocket: it lies all
   within the other, removes nothing, and OpenCascade's cut was refused. A
   round cut whose whole tool lies within another round cut's, wherever
   each is (each along its axis as deep as it goes; the outer one's
   counterbore or countersink left out, an inner one with one not asked
   about), is nowhere on the part, as one within another's mouth on the
   same face is (`placement._check_swallowed`; frame.md). A hole 2.2 mm
   across through everything, its wall just touching the underside of a
   post 1.48 mm thick it goes through: the part meets itself along a line
   there, and the judge couldn't hold its end. A round cut along a frame
   axis whose wall just touches a side of a box it goes into or through
   (a block's, a post's, a rib's, a square-ended tab's, upright and
   unturned) is asked about, as copies just touching are
   (`_check_wall_touching`); 0.2 mm on, cutting into it, built and judged.
   Of seeds 0 to 499, the generator's parts are asked nothing more, and the
   solver places them as before.
   Tests: `tests/test_v2_spec_swallowedcuts.py` (new).

76. *What stands near a thread's groove looked for as finely as it needs
   (designed and built 4 December 2026).* The sixty-sixth part's fuzz run
   on (its seeds 12000 to 12799; the broad one 33000 to 34199) found a rib
   0.43 mm thick on an M16 rod's side, threaded all along: the thread's
   groove would cut into it (OpenCascade refused the thread), but the rib
   stood between the points the spec checks tried, ten degrees apart round
   the rod, and nothing was asked. What stands near the groove is tried
   too at points round the rod and along it within the box round each copy
   of it, 24 steps each way (`checks.thread._near_it`), and asked about as
   before (the thread stopping short of it, or the two apart).
   Tests: `tests/test_v2_checks_threadcut.py` (its rib).

77. *The broad fuzz kept in the repo, and run on GitHub's runners
   (designed and built 27 December 2026).* The parts above were found by
   scripts kept beside the work, not in it: lost with the machine they
   were on, and run two seeds at a time. `tests/v2_fuzz.py` is the fuzz as
   part of the project: a draft of any items on any faces of any others
   (every kind but a region; leaning, turned, sunk, going on behind,
   patterned, rounded, hollowed, threaded, lettered, at their own places,
   the whole part turned), its sizes to two places or, now and then, the
   round fractions people write (flush, tangent, as wide as what it is
   on). An item the spec checks have something to say of is mostly drawn
   again, so nine drafts in ten go on to be built, of five items on
   average and up to nine, where the scripts' one in five did. Each must
   be said (or come apart) or pass its spec's whole judge
   (`forge_checks.judge.Judge`: every check, face accounting, topology,
   volume, fresh probes), and every sixth its files and its second kernel
   too; anything else is a fault, kept with its draft. `--shrink` takes
   away what a fault doesn't need. The workflow's mode `fuzz` splits a
   range of seeds over up to 20 runners, four at a time on each.
   Tests: `tests/test_v2_fuzz.py` (new).

78. *What the broad fuzz found, closed kind by kind (designed and built 27
   and 28 December 2026).* Its first 1,600 drafts of the new, wilder kind
   ended in 268 faults: held, refused or an error where the draft should
   have been said or built (one in six). Each was gone through to its cause,
   never patched for its own numbers, and its draft kept in
   `tests/v2_fuzz_kept.jsonl`, which the workflow's mode `kept` runs whole.
   Of the next 2,400 (seeds 3200 to 5599), 44 did (2.2%). What was wrong,
   and what is now so:

   - *The spec's checks didn't know of it, and nothing was asked.* An
     extrusion's and a revolution's edges, now known (what is on their ends
     near a rounding, what is left of the face beside it:
     `forge_spec.outline.inset`, `rounded`, `turned_rim_setbacks`). A cone's
     rims, a dome's, a tube's, a bore's. Two roundings meeting on the face
     between them. What comes out of a cut right through by a rounding, the
     cut turned too (its corners as they are turned). Letters over a mouth
     or past a face's edge in their print itself, not their box. A body all
     within others. A joint's rounding with no room between its foot and
     the rounding of a face's edge that isn't a rectangle's, or whose foot
     touches one. A cut's rim on a rod's or a cone's side
     (`_common.curved_rim_rounding`, for a ball's before). A thread's
     groove through the wall of a bore beside it, or down into a rounded
     joint (thread.md). The far face of a boss, a post or a block round a
     side over a bore there: the cut through it goes to the bore, not past
     it (frame.md, "Material round a side"; a hole through a boss on a pipe
     left a skin 0.2 mm thick, and the judge held it: the most ordinary
     part here).
   - *Only the kernel's exact part can tell, and the ending is the
     draft's.* A rounding with no room on what is there by then
     (`forge_occ.room`), a cut that others have left nothing to take
     (`spent`), a body that meets nothing it is joined to (`apart`), a part
     that meets itself with no thickness (`pinched`): each a CAN'T that
     says what, where, and what would do, each only where the judge's
     oracle has the same of the spec, never on OpenCascade's word alone.
   - *OpenCascade refused, or misread, one way to make it.* A rim rounded
     by a ring turned round its hole's axis, a sharp-cornered mouth's by two
     flares (V2-stage4.md 5.14); an item's edges rounded early on its own
     tool wherever nothing else meets them; its vertical edges, then its
     ends, in the order that gives the definition's; what buries a
     rounding made after it (5.13). A way whose proof fails is tried last
     of all, the judge alone to pass it. A part built and then held is
     built again, one item at a time another way (8). A boolean that warned
     is made again of its solids remade, or trimmed to where the two meet.
     A rounding is tried in a worker process first: one that never ends, or
     ends the process, is a way refused.
   - *The judge was wrong.* What a check measures from the + edge of a face
     to an arc's centre; a rod whose other end is threaded; a face another
     body lies tangent to; a cut open through a later body's bore; an
     outline's axes named the other way round on a floor round a side; a
     spec's own later items taken for a skin; a counterbore's width on a
     ball; a rounding's zones at a sharp corner. The surface turned from an
     arc whose centre is past its axis: its nearest points and its box, in
     closed form (V2-stage4.md 13.2).
   - *Forge drew it wrong.* A cut or an outline on a floor round a side
     along x, its two coordinates swapped; an extrusion's start and its
     second direction, which didn't move its own far end.
   - *Only slow.* A plain hollow box, every edge rounded, took the judge
     eleven minutes, and then failed: 336 surfaces, most of each buried in
     others, all split to the finest; a voids' count no grid could settle.
     A hole's rim rounded in a ball, four minutes: one of OpenCascade's own
     distances for each of 47,000 points. Two minutes, and eight seconds
     (V2-stage4.md 13.2, 13.12).

   Tests: `tests/test_v2_found.py`, `test_v2_occ_meets.py`,
   `test_v2_occ_pinched.py`, `test_v2_occ_walk.py`,
   `test_v2_plan_floornames.py`, `test_v2_plan_rims.py`,
   `test_v2_spec_extrusionstart.py`, `test_v2_spec_jointband.py`,
   `test_v2_spec_sidefar.py`, `test_v2_spec_siderims.py`,
   `test_v2_spec_threadwall.py` (new, with `tests/v2_short.py`, which
   writes a draft in a line or two), and those of the commits before.

79. *The next 2,400 drafts' faults, and the judge's core compiled
   (designed and built 28 December 2026).* Of seeds 5600 to 7999, 32 ended
   held, refused or in an error (1.3%, after 2.2%). By cause:

   - *OpenCascade refused, or misread, every way offered.* A ball and a dome
     made with their poles somewhere else altogether, last of all
     (V2-stage4.md 5.8); a sharp-cornered mouth's rim at any slant, and on a
     ball or a rod, rounded in one by flares (5.14); a moved ball's joint
     bevelled by its ring (5.9); a block's edges as their regions, as a last
     way (5.13); a boolean made again where faces crowd round an edge, and
     of copies OpenCascade may change (8).
   - *Forge's own numbers misled it.* The plan wrote each coordinate to 1e-9
     mm, so a tool moved round a ball had its axis 1e-8 mm off the ball's
     centre, and OpenCascade missed what touches there, or took an hour over
     it. To 1e-12 now (V2-stage4.md 4.1).
   - *The plan was wrong, and the judge said so.* A leaning hole's end past
     the far face, in what else is there (5.7); a dome's rim's ring, cutting
     the side of a boss leaning out over it (5.9); a rounding made sooner,
     with another of what wasn't made yet before it, which crashed.
   - *The judge was wrong.* What a rib, a tab or a slot runs along on a ball
     or a cone whose pole isn't z, its length and its thickness swapped in
     the checks; a cone all inside a tube's wall, looked for; a countersink a
     rounding leaves 0.2 mm of, measured from points at one height; letters
     taken for convex (13.13).
   - *The preview was wrong.* A slot through the next face on a dome, long
     round it, found as deep as one down it.
   - *It passed, and shouldn't have.* A ball only touching a plate at a point,
     made one solid with it by OpenCascade through a ring of edges 3e-5 mm
     long (a new way to make the ball found it; refused now: V2-stage4.md 8).
   - *Not asked about.* A peg 0.02 mm over a thread's end, which the thread
     cuts into.
   - *Too large, or too slow.* A hollow's cells in blocks (13.12); and the
     judge's own work compiled, nine to ten times as fast, the same numbers
     (4b.0d1's first step, begun here because the fuzz waits on nothing
     else: [V2-stage4b-0d1.md](V2-stage4b-0d1.md)).

   What still ends UNABLE: a fillet round a dome's rim through what stands
   by it, a bevel of a countersunk hole's rim on a rod's side, all of a
   block's edges bevelled 5 mm with a corner inside a cylinder: OpenCascade
   makes none of them, and Forge says so. 4b.3 makes its own rounds.

   Tests: `tests/test_v2_found_again.py`, `test_v2_checks_compiled.py`,
   `test_v2_checks_letterscells.py`, `test_v2_checks_turnednext.py`, and
   more in `test_v2_plan_rims.py` and `test_v2_found.py`.

80. *The next 2,000 drafts' faults (designed and built 28 December 2026).*
   Of seeds 8000 to 9999, 26 ended held, refused or in an error (1.3%).
   By cause:

   - *Forge's own numbers misled it, again.* At twelve decimal places a
     turned axis written from two places could be 1e-12 off itself, just
     what OpenCascade takes for two cylinders that cross and can't say
     where: three unions of a turned tube and what is on its side refused.
     To fifteen now, as closely as a number is held (V2-stage4.md 4.1).
   - *A way was there, and not tried.* A dome's rim's ring that would run
     into a block beside it, a last way since the part before, hid the one
     made on the dome's own tool before the block is joined: eight minutes
     to nothing, where that one takes ten seconds (V2-stage4.md 5.13).
   - *OpenCascade refused every way offered.* A joint that another body
     covers some of, rounded on nothing but what it is of; a box's upright
     edges rounded before its ends'; a region's margin left out where a body
     comes out of the face; a round floor rounded, or bevelled to a point, by
     what it leaves in the corner (5.6, 5.13, 5.14); a solid a hair looser
     than it says once turned (8).
   - *The judge was wrong.* The material under a boss on a rib on a tube, not
     the same under all of it; a cut's wall flush with what goes on, taken
     for its way still blocked; a hollow's walls in a body turned at its own
     place, measured where it stands upright; a cone's end the hollow of
     another takes, looked for; a hole out through everything from a turned
     body's face, going out as far as from its face upright; a hole's rounded
     rims on a thread, taken for the thread (a plain part, held whichever
     way it was made).
   - *Not said, or not the same each time.* Two holes crossing that touch at
     one point (`pinched`); a cone and a hollow that part it, where a check
     of what the hollow took said no first; why a rounding has no room, told
     by one of a merged face's items or the other as Python's hashes fell;
     a rim rounded after its thread, which the spec is sent back to put
     before it (thread.md).
   - *Too slow.* A part built a thousandth of a millimetre off, each of a
     hundred thousand points measured to it, each time it was judged.

   And of the drafts kept from every fuzz so far, run again with their files
   (every kept draft's are; one new one's in ten): a round-ended tab's joint
   rounded in a bore, and a pocket's rim through a hollow rod's side, had no
   STL, OpenCascade's mesh of a fillet's corner crossing itself: meshed
   another way now (V2-stage4.md 9.4). Holes all but taken by the cuts beside
   them weren't counted on a mesh; a pocket's angle in a small rod was told
   too coarsely on one, which asks a finer mesh there now; a block's bevels,
   most of them inside a ball, were held against the second kernel, which
   leaves bevels out (V2-stage3.md 13.3). A joint's bevel running into the
   bevel of the face's rim, and a countersink 0.005 mm wider than its hole,
   are asked about.

   What still ends UNABLE (2 of 2,000): a post's upright edges rounded over
   its bevelled joint with a ball; a tube's rims rounded where a rod's end
   crosses the bore's at 29 degrees.

   Tests: `tests/test_v2_found_later.py`, `tests/test_v2_found_files.py`.

81. *The next 5,000 drafts' faults (designed and built 28 December 2026).*
   Of seeds 10000 to 11999, 18 ended held, refused or in an error (0.9%); of
   12000 to 14999, 15 (0.5%). By cause:

   - *Edges OpenCascade makes no fillet of.* Forge makes them itself now, by
     their section taken along each (V2-stage4.md 5.17), wherever the
     section is one: between flat faces, and round circles between faces
     turned about them. And a sharp-cornered foot's bevelled joint on a ball
     or a rod, by its walls' sections (5.16); a rounding made early at one
     end alone, or what it takes less what stands beside it (5.13, 5.15).
   - *Edges it makes wrong without a word.* Where its patches at a corner of a
     curved face run through each other, the rounding is refused, and made
     another way (5.18): a kept draft's slot's rim on a dome had passed so,
     and had no STL.
   - *The judge was wrong.* The ball in a corner of three flat faces whose
     edges are all rounded is a surface the definitions give, taken for a
     zone: a hollow box with its upright edges rounded and then its bottom
     had no wall there, or one void too many. A block bevelled round its top,
     then its upright edges, then its bottom, was held: which corner of an
     edge an earlier rounding left was told by the pair of faces, not by the
     end. A thread's length was measured from a hole's rounded rim. The
     tips two holes leave between them where they all but touch (V2-stage4.md
     13.4).
   - *A step OpenCascade made was refused.* A hole a billionth of its part's
     volume, taken for a cut that took nothing; a rod in a block exactly as
     wide as it, a face left inside the solid; a slot right across a part,
     which a boss after it joins again (8).
   - *Not said, or said wrongly.* Letters turned on their face, and whatever
     is on a face turned in its plane, or comes out on one, within a
     rounding's reach of its edge; a bevel so long that its foot's never meet
     (5.16); a boss's second direction where a thread is cut; a joint's
     rounding that runs past a dome's rim, or into the joint of another; an
     earlier item that meets nothing, told as the later one it was refused
     at. And "no room" said where there was: a ball's own seam, or a hole
     behind the edge, taken for the face's end.
   - *Only in their files.* The kept drafts, each run with its files again: a
     ball in a block exactly as wide left a speck of itself on the block's
     side (8); letters over the mouth of a slanted hole were held by the
     second kernel, which leaves letters out as far as their own faces reach,
     and they had no floor there; three ribs in a circle 0.75 mm across had
     their angles told too coarsely by a mesh; a ball five cuts cross read
     back from STEP another part, but for where its seam lies (8). A hole
     whose wall just touches a hollow's is asked about: its rim narrows to
     nothing there.
   - *Too slow.* A sealed box rounded all over took four minutes to judge,
     25 seconds now: the compiled core reads each solid only where its box
     is met, and shares what it works out between its threads. A
     countersink's own tolerance meshed a dome's round all over (13.10). A
     threaded rod with a cross hole took 32 s to build, and takes 11: what its
     thread takes is measured from the cut's own intersections, not worked out
     again, and the points it is checked at are told by the part's view, not
     by OpenCascade's classifier. How near two faces come, asked of every
     pair whose boxes meet, took OpenCascade two seconds for a groove and a
     plane 17 mm from it; most are shown apart by halving them now
     (`view._Halves`).

   What still ends UNABLE: a bevel of a countersunk hole's rim on a rod's
   side where a slot crosses it, and a cone's joint on a sliver a bore leaves
   (V2-gaps.md, 4b.3).

   Tests: `tests/test_v2_found_rounded.py`, `tests/test_v2_occ_sections.py`.

82. *Seeds 20000 on, and a fuzz with mixes of its own (designed and built 28
   December 2026).* Of seeds 20000 to 20599, five ended held or refused
   (0.8%). The fuzz draws other mixes from seed 100,000 on (`v2_fuzz.MIXES`):
   roundings upon roundings of one item, drafts of ten to fifteen items, cuts
   across cuts. Of the first 1300 of those that round, thirteen did (1%); of
   450 whose cuts cross, none; of the first 210 long ones, one; of seeds
   20600 to 20899, two. By cause:

   - *A block rounded to half its width.* Its upright edges so (a common
     part: a link, a lug), a side of it is gone; its ends' edges, rounded or
     bevelled after them, were still asked for along that side, and the two
     arcs beside it as two edges where OpenCascade has one: refused, or
     "no room" said. Made now (V2-stage4.md 4.7), a hollow's rim and a post's
     joint too. What stands on, or is cut into, the side that is gone is asked
     about, as it was where the rounding takes in a part of the side. Another
     reading of the draft (its edges, another set) stopped the judge: the
     hollow's reach from an edge whose corners' balls rest at one place.
   - *The judge knew less than it might.* An upright edge below its top's
     rounding: how its own runs was unsure at the top, and as far from there as
     it runs surely, down to its foot. And where an upright edge's bevel,
     twice as wide as its joint's round, stops at that round: which of the
     two runs round the other there isn't told, and what the joint filled
     there is as unsure as the body's own corner.
   - *Not said.* Two slots a wall's width apart, one short, with round ends:
     past the wall they share, the round leaves it at no angle. On one face,
     or one from each side. And a rounding with no room where its edges run on
     into another's, the other refused last.
   - *A construction only for sharp corners.* The bevelled joint of a post on
     a ball, its upright edges bevelled too, 3 mm or wider (V2-stage4.md 5.16).
     And Forge's own rounds, stopped at a rod an edge runs in under, gave up
     where they had stopped at the edge's end (5.17).
     A cone's narrower end bevelled whole, down to a point. And a standing
     outline's far rim, its side an arc, where a cone beside it reaches over
     the bevel: the ring is taken from the outline's own tool before anything
     is joined to it, as a body's own is (5.12).
   - *Held loosely.* A bevel OpenCascade makes by its own settings is held at
     just the 1e-4 mm the after-check takes, and a joint's round past a
     post's corners on a ball at 1e-3: made again approximated to 1e-10 mm,
     neither is held more loosely than what it was made on (V2-stage3.md, 8.1).
   - *Ways not tried.* A post on a ball, its joint rounded 5.6 mm, its top
     bevelled 10 mm and then its upright edges: these before the joint's round
     and after the top's (5.13). An item planned after the refused one made
     some way before it, never gone back to; and a way chosen for an item
     between, whose proof no longer held once an earlier one was made
     otherwise, ended the build with an error (V2-stage4.md, 8).
   - *A reason that was none.* "No room" said of a post's top, its upright
     edges bevelled early, where in the draft's own order it has room
     (`forge_occ.room`: as its definitions' order has it, nothing planned
     after it made before it).
   - *Refused, and not said.* A part one way of making left in pieces, its
     pieces the spec's own, where OpenCascade had warned of another way. And
     two edges of one open side of a hollowed block by two roundings, the first
     a fillet: it takes the rim's inside corner too, and the second's inside
     edge would run on round it (`_rim_runs_on`; UNABLE, V2-gaps.md, 4b.3).
   - *An error.* A merge of faces that lie on one surface that OpenCascade
     gave up on ended the build: the part is kept as it was, unmerged
     (`forge_occ.make.unify`). A cut whose point lies on the line of an edge
     of what its face's item stands on, taken for a disc of no size; and what
     is under a cut's point, asked so, was its face's item's own material
     alone. And a slot through the next face, coming out by the corner two
     7 mm bevels leave open: the preview's depth, which was right, is held to
     the depths the judge can't rule out now (`place._comes_out`).
   - *Not asked.* A thread down to its rod's foot on a round hollow's side: the
     wall rises either side of it, as a bore's does, and the groove is cut
     into it (`placement._round_the_hollow`).
   - *Too slow.* Five cuts through a ball, the last cutting a block off it: 64
     builds before the part was said to come apart (V2-stage4.md, 8). A
     part's surface covered once for each thing standing on a ball (13.12). The B-rep judge evaluated B-spline surfaces a point at a
     time (V2-stage4.md 13.2); the exit's generator and grade held every point
     to every solid's box (V2-stage4b-0d1.md 4).

   What still ends UNABLE: the floor's edges of a pocket rounded, where
   another cut from the side leaves bits of them a tenth of a millimetre long;
   a joint with a ball or a cone bevelled 3 mm or wider round a foot whose
   upright edges are rounded (V2-gaps.md, 4b.3).

   Tests: `tests/test_v2_found_touching.py`.

83. *The next 6,000 drafts of every mix (designed and built 29 December
   2026).* Of seeds 21200 to 25499, one in 250 ended held, refused or in an
   error; of those that round upon rounds and cut across cuts, one in 170; of
   the long ones, one in 55. By cause:

   - *An ordinary part refused.* A box, its bottom's edges rounded, then its
     upright ones, then hollowed: the hollow's own were rounded in that order
     too, its upright ones after the fillet they run on into, which no kernel
     makes. The hollow's upright edges go first now, as the body's do (5.5).
     The fuzz draws an order at random and seldom this one; it showed when a
     test was cut down.
   - *Not said.* A rounding with no room (`forge_occ.room`): where the rounds
     either side of an edge leave nothing of it as far in as its own would end;
     round a corner rounded less than the bevel; where the two rounds of a
     foot's corner meet past the face's end; where the face itself narrows to
     nothing at the edge (a countersink its hole's wall goes out past); and of
     one made only a last way and held. A joint hanging over the edge of a
     turned body's face, as of one that isn't turned. What comes apart, where
     something only rounded or threaded after it was refused, or bounded what
     is known of the piece. An outline standing on a threaded rod's side, asked
     of as it stands upright.
   - *Made wrong, or one way too few.* Right through a dome from a turned
     post's end, a pocket turned on it: how deep, worked out under its outline
     turned twice, 0.09 mm short. The stretch of an arc of an outline turned in
     its face, boxed by two corners of its box. A rounding of a cut in a
     hollow's wall "first of all" (5.13): the hollow with what it is cut into.
     A rim beside a side that bulges, up to what covers it (V2-stage4.md 5.17);
     a joint's fill where the foot goes on over a bore. A way that can't be
     written once another is chosen is passed over; it ended the build with an
     error.
   - *Judged wrong.* A rod's end's round almost as wide as the rod, the rod
     leaning: OpenCascade's box of a ring whose tube is wider than the ring
     itself falls short of it, one in some hundreds, and a third of the round
     was held to be nowhere on the part (`boxes._add_rings_extremes`). A place
     measured from an edge bevelled wider than the wall is looked at beside it
     (`compiler.wall_at`). A rod's end's bevel with a hole's mouth within its
     foot for part of the way round: nothing of the whole rod was known
     (`rounds._between`). The second kernel's edge left sharp, farther from a
     fillet of a corner of 28 degrees than twice its radius
     (`agreement._as_sharp`).
   - *How deep to the next face.* A mouth all within reach of a hollow's
     rounded corners; a ridge between two of five slots, left last in its
     middle; and material in front of a curved face, taken for the cut's own.
   - *Files.* A size too coarse to tell in a file is told by the exact part
     where the file is as near it there; a cone's angle asks no more; a mesh
     sound in doubles and not once written (V2-stage4.md 9.4).
   - *Too slow, or too much.* Points near the surface asked of every face's
     walk one at a time (`forge_occ.walk`, `view.near`: 32 s of a part, 8 now).
     A hole 0.056 mm across and 30 mm long through a leaning boss covered half
     the ball it is on finely: 15 million points, 228 s and no memory left; half
     a million and 9 s now (V2-stage4.md 13.10). OpenCascade reading memory that
     isn't its own in a boolean made again: tried in the worker first.
   - *The reference's own mesh.* A corner of a box all of whose edges are
     rounded was made with a point behind each face, its hull running on
     tangent to the ball 0.007 mm off it: held, rightly (`tests/v2_truth.py`).

   What still ends UNABLE besides: a joint's bevel between two rods, where a
   hollow block stands across it.

   Tests: `tests/test_v2_found_wide.py`; the drafts, with the fuzz's kept.

84. *Ordinary parts (designed and built 29 December 2026).* The fuzz draws
   every size and place evenly over a range, so a boss as wide as its block, a
   wall flush with an edge, a pocket's top level with another's never came up,
   and an ordinary box refused was found by accident (83). From seed 400,000
   on it draws numbers as people write them, the few round ones in each range
   (`v2_fuzz._Plain`), and roundings, hollows and cuts in every order. Of the
   first 1,000, seven ended held or refused; what they and the last of the
   wild ones showed, by cause:

   - *An ordinary part held.* A box on a plate, every edge rounded, then
     hollowed (or a rod, both its rims): the planner rounded the hollow's foot
     as well, where the body is joined to the plate and has no edge. What is
     hollowed follows only the edges that are there (`edges._off_its_face`).
   - *Refused.* A box's joint and all its edges rounded, on a rod, a cone or a
     ball, in one order or the other: each of the 48 is made now (V2-stage4.md
     5.13, 5.15). A slot's or a pocket's rim on a ball, OpenCascade's patches
     running through each other at its square corners: by Forge's own sections,
     in seconds where it took minutes (5.17). A leaning rod on a moved tube,
     hollowed, in the frame it stands upright in.
   - *Not said.* A pocket all within another's hole, its wall just reaching that
     one's top from within: OpenCascade leaves the line they touch along on the
     hole's face, an edge of nothing (`make._touched_from_the_air`), and it is
     then told that it cuts nothing. A piece standing on the very edge of the
     rest; one a thread's groove cuts off, of which the spec says nothing but by
     the thread; and one the first build was refused for and a later one hid
     (`forge_occ.apart`).
   - *Made wrong.* A tube standing over a plate's side, their bottoms flush, its
     rims rounded: OpenCascade left the outer one as it was and said nothing.
     An edge asked for is looked at once made. A post's upright edge ending in
     the air over a slot, its round reaching over the slot's side: Forge's own
     section ran on 0.4 mm down into that (`sections._something_past`).
   - *Judged wrong.* A rounding through a cut that shaves the edge off
     lengthwise went on past where the cut leaves nothing of it, under a dome
     (`rounds._spent`). The line two walls touch along, where it comes out of a
     face (`oracle._cusp_ends`). A rounded edge and its hollow's rounded corner
     about one line: OpenCascade measures nothing between them. A joint's round
     leaving a corner tangent to the edge beside it. A rim's zone on a ball that
     falls away steeply. A thread all within what is told only in bounds of
     another's rounding.
   - *Too slow, or too much.* Whether a mesh crosses itself anywhere asked by
     counting every crossing (100 s of 170,000 triangles, 0.6 now), and the
     pairs of boxes still to open kept all at once (43 million: no memory left).

   Three that ended UNABLE since the first wild ones are made: roundings on a
   ball a hollow or a slot's rim crosses.

   Tests: `tests/test_v2_found_ordinary.py`; the drafts, with the fuzz's kept.

85. *A thousand more, and every plain combination (designed and built 29
   December 2026).* From seed 500,000 on the fuzz draws nothing: it is a table
   (`tests/v2_grid.py`), each of 16 bodies with each of 12 things standing on
   it or 10 cuts in it, each rounded, bevelled or hollowed in each way that
   makes sense and in each order, in two sizes: 9,232 drafts. Seeds 401000 to
   401999, ordinary as 84's, ended nine held, refused or in an error, and the
   drafts kept from before five. By cause:

   - *Only touching, and not said.* Four holes through a ball, each round's
     edge touching the next's at one point of the ball: the ball's face comes to
     that corner from both sides, and a corner's faces were counted as one fan
     wherever each is joined to another by an edge. The ends of the edges are
     followed now, through each sector of a face (`forge_occ.fans`); and the
     spec's surface is found at the end of a wedge that thins to nothing
     between three faces (`oracle._spikes`). A cone whose base only touches a
     turned part's side: a union that is no valid solid asks it too.
   - *In pieces, and asked last.* A ball a pocket cuts right through, held
     loosely by the holes cut after it: 64 builds and seven minutes, each
     refused at the holes. Each step is asked whether it leaves the part whole
     as it is made (`planned._asked`), and nothing is made after one that
     doesn't: 20 s.
   - *Made, but by a way not come to.* A rib's upright edges, rounded after its
     joint with a ball: held by the first way that made them, and the eight
     builds other ways were spent on ways to make the rib that these edges
     refused again. An item no way whose proof holds makes is made by its other
     last ways first; what comes after an item made another way, by its own first
     way and then as it was; and no build is made twice (8).
   - *Refused for a warning.* A hole's end, a cone's side and an end across it
     all but meeting at one point, 0.00001 mm apart: OpenCascade warned of every
     way, and what it made was right. Where every way is warned of so, its first
     is taken all the same and the judge asked (`make.FORGIVEN`); two corners the
     mesher makes one on a face are one on all of them (`export._triangulate`).
   - *A patch folded on itself.* A slot's rim round a rod, rounded: a straight
     edge of it runs along the rod's side, and Forge's own sections took only
     flat faces there. They take a rod's or a hole's side too (V2-stage4.md
     5.17), and no patch is made.
   - *An error.* An outline's side both its corners' rounds take all of, its
     ends' edges rounded and bevelled.
   - *Files.* The angle of what stands round a side 0.06 mm out asks a mesh as
     fine as that needs (9.4). What stands in a through hole's mouth with less
     air before it than the file strays is found (`depth._the_specs`). A grid
     of holes 0.13 mm across, the first fitted only on a finer probe: the probe
     was of where that one is alone, and the second said not to be built. It is
     of wherever the measurement looks (`checks.Check._finer`).
   - *Too much.* A file's 192,000 triangles under 131 finer boxes: 16 million
     points made, 3.6 million kept, and no memory left; each small triangle, or
     needle, is covered once, 0.8 million points, in 3 s for 17 (13.10). The
     second kernel's mesh made again finer though its cells would still step
     over the part's thinnest wall, and it wouldn't count: 5.8 GB for nothing.
   - *Too slow.* Whether a file's mesh crosses itself was asked five to seven
     times over: as it is made, as it is read back, as it is judged, and all of
     it again for the 3MF. What is read back point for point as it was made is
     not asked again, nor a second file the same as the first judged again
     (`export._the_same`, `meshes.Meshes`).

   Tests: `tests/test_v2_found_pinched.py`, `tests/test_v2_found_files.py`,
   `tests/test_v2_occ_sections.py`; the drafts, with the fuzz's kept.

86. *The table of plain combinations (designed and built 29 December 2026).*
   Of its first 170, spread over all of it, five ended in an error, each on a
   part a person asks for, and none a random draft had shown:

   - *No mesh file.* A box or a tab standing on something, its upright edges
     rounded and its top bevelled by as much: the round's corner comes to a
     point, a cone's tip, where OpenCascade's mesher takes two points down one
     line and the tip for a triangle, flat, and folds its neighbours over it.
     Such a triangle and the one across its longest side are made two others
     (`export._flat_ones_flipped`): one in fourteen of the table's.
   - *An error.* What stands on a pocket's floor, its joint rounded and then its
     other edges: the plan asked for the pocket's own material, which it has
     none of, on the way to a way it wouldn't take.

   And of the drafts kept from before: a ray OpenCascade can't cast (one of a
   thousand from a dome's bevelled rim) ended the second kernel's comparison;
   it meets nothing now. Whether a rounding's patches run through each other
   was asked on a mesh of 607,670 triangles, 50 s and 3.8 GB, finer than any
   file's; not past 300,000 (`crossing._MOST`).

   *Measured once.* A part is measured by its build, its view, its judge and
   each check of each file, and OpenCascade takes up to half a second each time
   over a fitted face's box, area or volume; what it found is remembered by the
   shape (`occt.Remembered`), as its volume was. So is the STEP file that shows
   whether STEP holds a part: it is the one written. A post's joint with a rod,
   rounded: 57 s, 31 now.

   Tests: `tests/test_v2_found_plain.py`; the drafts, with the fuzz's kept.

87. *The whole table (designed and built 29 December 2026).* All 9,232 of the
   table of plain combinations, each judged, built, exported and read again:
   9,213 passed or were said to need something else, 19 didn't.

   - *Eight in error.* A rib or a tab, its upright edges bevelled and then its
     top rounded, on a pocket's floor or a leaning boss: OpenCascade makes
     neither with the other. The last way tried makes the second on the item's
     own tool, which the first was never made on, and named the first's faces
     among those its edges end at; it names only what that tool is made of
     (`edges.rounded_early`). Two more had such a last way made after one that
     goes before its place, and were asked whether it holds on the part as it
     was without that one; what a build was made by is noted as it is written
     (`write.Chain.unproven`), and a way before which another fails is asked
     with that one made by its first that holds (`planned._ways`).
   - *Eight refused.* A hexagonal pocket's mouth in a rod's or a tube's side,
     rounded: at each corner OpenCascade puts a patch between the two rounds,
     and it runs through them. Alone, each edge's round is sound, and runs on
     past its end through what is there: where nothing else makes the edges of
     a rounding, no more than two of them meeting at a corner, each is made
     alone and what they take (or fill) is taken together
     (`make._each_alone`), which is what the definitions say of two that meet.
     The judge alone passes it, as any last way.
   - *Three whose skin no mesher could take.* A post on a ball, its corners cut
     off, its joint bevelled: Forge's own sections ended each side's fill at the
     next side's plane, aslant, and then filled what both fill past the corner,
     with a wedge of air between, twice a corner. Each goes to its own end, and
     past it as far as the next side's plane where that is further (a box's in a
     bore); a foot's volume is worked out by hand
     (`tests/test_v2_occ_sections.py`).

   Tests: `tests/test_v2_found_plain.py`; the drafts, with the fuzz's kept.

88. *Four thousand ordinary parts more (designed and built 30 December 2026).*
    Seeds 402000 to 406000: 21 faults, and 8 of the 580 drafts kept from
    before, once Forge's own reader read their STEP files. All but two are
    fixed (a rim round a side whose rounds OpenCascade runs through each other
    at a corner; a boss 1.2 mm across in a bore it holds 0.00013 mm loosely:
    [V2-gaps.md](V2-gaps.md)).

    *Level with one another.* What a person lines up, and a random draft seldom
    does:

    - A drain hole through a cup's side, its lowest line the cup's floor's. The
      two edges touch at a point, and OpenCascade's mesher leaves the cup's wall
      without a triangle: no mesh file. Forge cuts such a face itself, from its
      edges' own nodes (`forge_occ.ears`): joined into triangles from one side
      to the other, their sides turned to Delaunay's, the edges' own brought in,
      and nodes put where the surface bends away. On every face of the zoo's
      parts, and of a hundred fuzzed ones, it makes a sound mesh within the
      tolerance, of fewer triangles than OpenCascade's.
    - Two edges of one face 0.00002 mm apart that share no corner (a half ball
      1 mm from a cone's edge, which a rounding then took just that much of):
      each followed by chords, they cross there however short those are. Where
      no mesh is sound, the edges that touch are given a corner there first
      (`export._cornered`).
    - A post on a rod's side level with the rod's end; a round-ended tab level
      with its block's side: the side has no joint there, and the edge the part
      has on past it was taken for one that ran on (`edges._flush_sides`,
      `refs._clear_of`).
    - A hexagonal pocket whose flat lies in the block's own side: the judge took
      the way across it from that side's face, which looks the other way.
    - Slots side by side, each as wide as they are apart, and a rounded block on
      a cone's base: what is left between them, material or air, starts from
      nothing, and the judge looked for it a rounding past where it should, or
      not at all where another wall runs across (`oracle._cusps`). 980 points
      looked for so took an hour: once enough are missed for sure, the rest
      aren't asked (`oracle._witness`).

    *What was in the way.* A hole's depth is measured from the face round its
    mouth, now past what bevels or widens it there. How far a thread runs isn't
    measured where holes and their rounded rims take all of where it starts
    (`thread.starts_bare`). A pocket 4.667 mm across, its corners rounded
    2.333 mm, has walls 0.001 mm wide, and the rounding of its floor along them
    was covered every 0.0005 mm, 64 million points: a stretch shorter than
    0.02 mm is none to measure. A hollowed block's upright edges can be rounded
    before its ends', round its open faces too. A mesh may be asked to 0.00001 mm
    round a cone alone.

    *Said, not refused.* A ball that only touches a shaft, a rod that only
    touches a block's side: each doesn't meet what it is joined to, one way it
    was made having left the part in two, whatever the others came to. What a
    slot leaves between holes side by side comes apart, though the holes touch
    each other, too. And a joint's round with no room on a rod's end is said so
    though the thread, cut after, takes that end.

    *Forge's own reader* ([V2-stage4b-0d1.md](V2-stage4b-0d1.md), 10): a tube
    wider than the ring it goes round has two skins, and a place a foot on each;
    a point between an edge and its chords isn't the face's; a ball's chart says
    how far its loops stray on it by how near they come to its pole; and a
    B-spline's foot is looked for where the face goes, and never farther off
    than where it was looked for from.

    From here on every other draft of the fuzz, not every sixth, has its files
    judged. Tests: `tests/test_v2_found_level.py`, `tests/test_v2_checks_step.py`,
    `tests/test_v2_occ_export.py`; the drafts, with the fuzz's kept.

89. *What the kept drafts' STEP files still showed (30 December 2026).* Seven
    of the 593, each fixed:

    - Whole rings wrongly looped. OpenCascade's writer gives a whole ring that
      looks the other way (a rounded inner or lower rim) a loop with an edge
      twice, not once each way: Forge writes such a face in two, where the part
      so split is the part. It wasn't so split where a bevel had been moved with
      the part (its edges' curves were asked for where its faces had been, 18 mm
      off), nor where the two sizes, each summed up over a rounding along a
      curve, differed in the ninth figure (held to 0.000001 of it now).
    - What stands farther behind a ring than its middle was said to be inside
      it, by Forge's own reader alone; the comparison with OpenCascade's sides,
      at points up to 40 mm off, holds that now.
    - A face on a closed B-spline has its seam's edge on both ends of it, and
      a loop that is one corner (a cone's tip, a ball's pole) is read as one.
    - A rounding along a curve is fitted, and its corner on a cone dipped
      0.000024 mm into it: the file, which doesn't say how near it is, is held
      to 0.00005 mm there.
    - A rod joined after the block beside it was hollowed fills what it takes of
      the hollow; its joint's bevel made "first of all" (5.13), the hollow then
      cut the rod away. A cut made out of its turn takes nothing of a body
      joined after it.

    Tests: `tests/test_v2_found_later.py`, `tests/test_v2_found_files.py`,
    `tests/test_v2_checks_step.py`.

**What a fuzz of 3b's newest parts found (30 November 2026).** 537 random
parts on balls, domes and cones (of 720 seeds; the rest didn't fit),
hollowed or not (pockets and holes blind or right through, things on
pockets' floors and on bosses' far faces), each solved where drawn,
judged, built and graded as the exit harness does it: one failed. Its part 136, a hole 1.6 across right through the far face of
a boss on a hollowed cone's side, cut to just where it is in the hollow all
across (its end touching the hollow at its rim), was built with nothing
removed: OpenCascade's cut left the part as it was, and only the judge
said so. Now:

- A planned item's cut of the part that removes nothing of it is refused,
  as one that leaves it more than one solid is (`forge_occ.planned`,
  `_cut_removed`): the solver places every cut into material, so
  OpenCascade has misread it, and the item's next construction is tried.
  (A tool that misses the body stays a step's note, not a kernel fault,
  V2-stage3.md, 4; of a planned cut, it is a refusal.)
- A cut right through the far face of what stands on a hollowed ball or
  cone, into its hollow, is carried past its end there (5.2): where the
  stretch `CARRY` (0.05 mm) past is in the hollow (`in_hollow_past`: the hollow
  is convex, and the cut's lines are in it from its depth on, so all of
  that stretch is in it where the polygon round its end that far on is,
  each corner in it), and its box meets no other tool added but the ball's
  or the cone's (`forge_plan.tools._into_hollow_past`). A cut right through
  a hollowed ball's surface or cone's side is carried past its end so only
  where that holds too (before, always: near a closed end's wall it could
  have reached it), and a pocket there is carried as a hole as wide as its
  reach is, where it wasn't carried at all.

Tests: `tests/test_v2_plan_hollowcone.py` (that part, placed: its stretch
past in the hollow, short of it in the wall and far past it out; built and
judged, its hole removing what it cuts; a cut that removes nothing
refused).

**What bc5e066's exit pairs found.** Besides 2624 and 4338 (above), seven
parts had a body at its own place that the solver asked about, filling a
cut made before it, where the generator had kept it a millimetre clear:
the solver took the mouth of a cut of a shape of its own (a hexagonal
pocket, 4263; a pocket of an outline, 2464, 5912, 5933, 7443, 8301;
letters turned in their face, 8372) as the disc round its box's corner. It takes
the box round that shape there now (`placement._across`), as the generator
does.

**What e8e2b8b's exit pairs found.** Two of 10,000 generated parts, each
turned whole (schema 1.12), failed:

- 7080: the second kernel put one point of 66,392 on the other side, by a
  pocket's edge turned 68.5 degrees, where the implicit kernel's grid runs
  along the part's axes. A rigid turn changes neither kernel's part: `forge
  build` and the exit harness hold the two together on the part as drafted
  (`Plan.upright`), as the judge asks each view moved back.
- 8881: which mutant a seed draws moved with the turns' leaves; the one now
  drawn, a cone 0.9 mm wider at its top, wasn't built: two holes through
  everything from opposite sides of its side crossed at 15 degrees at its
  axis, their walls meeting along long thin curves OpenCascade held only
  loosely. The generator keeps a hole's own copies through everything from
  crossing at less than 20 degrees (`_ALL_SLANT`), as it keeps rods of one
  size from crossing.

Then three minors, as revision 17 decided: none changes what a draft
means, each is an ability. The corpus asks for none of them yet (every
one of its parts builds without), so each comes as the plan orders it,
the bodies' first, as the corpus's pins and rods through a plate are
drafted today as bodies at their own place:

1. **A body's second direction and mid-plane (schema 1.14).** A body
   standing on a flat face (a block, a post, a boss, a cylinder, a tube, a
   cone, an extrusion) may take `second`, a size: how far it goes on
   behind its foot, into the face and through what is under it (a pin
   through a plate, sticking out below it); or `symmetric` (true): its
   length (a block's or a post's height) half each way from the face. A
   body at its own place may take `symmetric` too: its length half each
   way from its point (three rods crossing at their centres, each at the
   centre). The solver reckons its box both ways and asks where what
   comes out of the far face is made where a cut made before it is (as
   at its own place); the judge's oracle builds it so, its far end held
   where it is out of the part, by face accounting where it is buried; the
   planner builds it from behind its foot; the generator draws pins
   through a plate now and then.
2. **A cut's second direction and mid-plane (schema 1.15).** A cut square
   to a flat face may take `second`, its own end out of the face (blind,
   or through everything): through what stands over its mouth (a hole
   through a plate and the boss on it, from the plate's face); or
   `symmetric`. What it cuts out of the face is what stands over its
   mouth, made before it; what is made after it there is asked about.
3. **Where an item starts (schema 1.16).** `start: {"offset": size}`,
   signed along the face's outward normal: a cut's mouth or a body's foot
   that far out of the face or into it. A body whose foot is off the face
   must reach it by its second direction, or it meets nothing (CAN'T); a
   cut that starts inside the material is asked about (it would be closed
   at its mouth). Starting from a vertex, or up to one, waits for datums
   (4b.0 item 8): the writer says so in `unable`.

Each is built in every program and proven as the steps before it were
(each program's layout, the oracle, the planner, the generator's draws,
the second kernel, the exit harness old against new) before the next
starts.

### 3.6 The proof, and what each step costs

| Step | Proof | Runner time |
|---|---|---|
| 14 | migrations of every held draft oracle-equal; the suite | under an hour |
| 1a (per program), 3a, 2a | 3a and 2a: fingerprints byte-identical (sample, two hash seeds); 1a: every value within a few ulps (`v2_values.py`); regressions, suite | about an hour each |
| 1b, 3b, 2b | exit pair on 10,000 seeds (same endings, classes, every change listed), corpus migrated oracle-equal, new tests with mutants and near-misses, generator draws | about 6 hours each |

Each step is committed to a branch, proven there, and merged to `main`
(and the laptop) only when its proof passes.
