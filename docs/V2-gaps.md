# Forge V2: the open gaps, and where each is closed

Forge never builds what it can't make or check: where a brief asks for
something it can't do yet, it says so (an **UNABLE**, a part **VERIFIED
EXCEPT** a named field, a count **not counted**). Each such place is an
open gap. This page lists every one, and the stage of the plan that closes
it, so that none is forgotten. **Forge V2 is released (stage 9) with no
open gap here**: each closed by its stage, or, where a limit is a design
bound rather than a gap (section 9), stated, its reason given, and
confirmed by the owner.

**How it is kept true.** `tests/test_v2_gaps.py` reads V2's code (the
packages `forge_spec`, `forge_checks`, `forge_plan`, `forge_occ` and
`forge_cli`) and finds every place that says Forge can't do something yet:

- an issue, a problem or a closed face of kind `"unable"`;
- a plan's gap (`Gap`, `GapError`, `HollowGapError`);
- a cut the preview can't find how deep goes (`_UnresolvedError`), or an
  edge a rule comes to that it, or the judge, doesn't round
  (`CannotNameError`, `OtherEdgeError`);
- a field the check compiler gives no check of its own and nothing else
  holds (`skip` with no `held_by`, and not `Buried`: the part is then
  VERIFIED EXCEPT that field);
- a count the oracle doesn't make ("not counted yet").

Each is listed below by its module and function, with how many such places
the function holds. A function not listed, a count that differs, a listed
function with none left, or a row naming no stage of the plan, fails the
test: a new gap can't be written without being scheduled, and a closed one
can't stay listed. Gaps found by the live runs that no code says (section
10) are listed too.

Stages are as the plan names them: 4b.0c's and 4b.0d's items and 4b.1 to
4b.18 ([V2-stage4b.md](V2-stage4b.md)), stages 5 to 9
([V2-plan.md](V2-plan.md), 8).

## 1. Shapes no kind makes yet

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/checks.py:check_draft` (1) | A shape the brief asks for that no kind makes, listed by the writer in `unable` (blind set 1's spur gear, the corpus's X02: involute teeth; a spring's coils, the corpus's X05; knurling; the corpus's calf shells: a loft through five sections) | 4b.1 (gears, splines, sprockets, coils and springs, knurling, lofts, wrap and emboss); 4b.2 to 4b.9 for every other family; what stays outside V2 is V2-stage4b.md, 4, by decision |
| `forge_plan/planner.py:_constructions` (1) | A kind the compiler writes no construction for yet ("a ... isn't compiled yet") | the kind's own sub-stage, 4b.1 to 4b.18 (each kind lands with its compiler module: V2-stage4b.md, 3) |
| `forge_plan/planner.py:plan` (1) | A region: designed later, by the construction agent | stage 5 |

## 2. Placing on faces

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/items/solve/_common.py:profiled` (1) | Placing on an extrusion's or a revolution's side (its outline swept): only its flat ends take items (the corpus's curved and arched plates, drawn as outlines swept across their width) | 4b.0d3 (item 3: swept and freeform hosts) |
| `forge_spec/items/solve/pocket.py:floor` (1) | Placing on the floor of a pocket cut round a hole deeper than what has the hole is known to run: a tube standing on a plate, cut down past the plate's top; a hollow cone's end, past its hollow's floor (the floor there is what is under the tube's, or whole: V2-stage4b-0d2.md, 10) | 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_ball_instances` (3) | On a ball's surface: kinds other than round holes, pockets, slots, bosses, posts, ribs, tabs, blocks, cylinders, tubes, cones, balls, extrusions and revolutions; placing by anything but latitude and angle; on a hollowed one, where some of it would meet the hollow's floor, or the wall over it near a dome's rim, before the hollow (all of it over the hollow, cut into its wall blind or right through into it, or standing on it: revision 28, step 4) | 4b.0c item 3b (its later step); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_through_standing_dome` (2) | Right through a dome or a ball standing on a face that isn't flat, or moved with what it stands on; or where the material under all it crosses isn't the same (it would come out on more than one face, or into a hollow and on) | 4b.0d1 (a leaning item's joint, on any face); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_cone_instances` (6) | On a cone's side: kinds other than round holes, pockets, slots, bosses, posts, ribs, tabs, blocks, cylinders, tubes, cones, balls, extrusions and revolutions; a cone there whose foot, following its taper (revision 28, step 4's thirty-seventh part), or a revolution's, following its side (its thirty-ninth part), would outgrow the side where it is narrowest before meeting it all round, or all but run along it; a revolution's bore following its slope down into its foot that would so outgrow it, or close, or run out through the foot's wall (`_BORE_PAST`: its fortieth part); a revolution whose side leaves its -end's rim along it there (a lip curling out), its rim on the plane touching the side at its point, which would touch it along its slope where its foot has no height, a touch OpenCascade doesn't join (`_RIM_ON_STRAIGHT`: its foot can't follow it down); placing by anything but position and angle; on a hollowed one, a cut that would meet an end's wall before the hollow (all of it over the hollow, into its wall or right through into it: revision 28, step 4) | 4b.0c item 3b (its later step); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_through_standing_cone` (3) | Right through a cone's side where some of it would come out of its far side and some go on through the end it stands on; on through that end into a face that isn't flat, or one moved with what it stands on; or where the material under all it crosses isn't the same (all out of its far side or a free end, or all on through that end and a flat face: revision 28, step 4) | 4b.0d1 (a leaning item's joint, on any face); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_side_instances` (7) | On a round side: kinds other than round holes, keyways, pockets, bosses, posts, tabs, ribs, blocks, cylinders, tubes, cones, balls, extrusions and revolutions; a hole countersunk from inside a bore or a hollow, its countersink meeting the side at a point either side in the plane touching it (revision 28, step 4's sixty-sixth part); a cone there whose foot, following its taper (revision 28, step 4's thirty-seventh part), or a revolution's, following its side (its thirty-ninth part), would outgrow the side before meeting it all round, or all but run along it (a steep one on a thin rod); a revolution's bore following its slope that would so, or close, or run out through the foot's wall (`_BORE_PAST`); a revolution whose side leaves its -end's rim along it there (a lip curling out), its rim touching the side along its axis where its foot has no height, a touch OpenCascade doesn't join (`_RIM_ON_STRAIGHT`, as on a cone's side); placing by anything but position and angle and their patterns (one through the next face, through everything or up to a face, a rectangular, round, hexagonal or outlined pocket, one out of a bore or into a tab's round end, right through it out of its side or down the tab, and a slot running round the side: revision 28, step 4); an item standing at an angle there (a guard: one is placed as at its frame axis, then turned) | 4b.0c item 3b (its later step); 4b.1; 4b.2 (the hole wizard: a countersink from inside) |
| `forge_spec/placement.py:_through_tab_foot` (3) | Right through a round-ended tab's end where some of it would come out of the tab's side and some go on down it through its foot; on down it into a face that isn't flat, or one moved with what it stands on; or where the material under all it crosses isn't the same (all out of its side, or all on down the tab and through a flat face: revision 28, step 4) | 4b.0d1 (a leaning item's joint, on any face); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_through_curved_far` (4) | Right through the far face of what stands on a ball's surface or a cone's side off its axis, or through another face of it; or through a face of what stands on that, or on a moved one; or on a hollowed ball or cone, where it would meet the hollow's floor or an end's wall, or the wall over it, before the hollow (the material under its far face held as the least over all of it, on a cone its own height alone) | 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_side_numbered` (1) | A pocket's floor round a hollowed body's side whose hollow isn't round (a guard: a hollowed cylinder's is) (one on a rod's side, a tube's over its bore and past it, a hollowed cylinder's over its hollow, out of a bore, up to a face round the side of what stands on a turned or leaning item's face, in a round-ended tab's end: revision 28, step 4, its forty-eighth and forty-ninth parts) | 4b.0c item 3b (its later step); 4b.1 |
| `forge_spec/placement.py:_curved_footed` (1) | The faces of what stands on a ball's surface or a cone's side but its far face and its sides: it has no other (a guard) (a ball's or a dome's surface, a cone's side and a tube's bore take things: its forty-fourth and forty-fifth parts; a cone's far end wider than its base, or a revolution's than its -end, takes things: its forty-first part) | 4b.0c item 3b (revision 28, steps 2 and 3) |
| `forge_spec/placement.py:_round_footed` (1) | The faces of what stands round a side but its far face and its sides, flat or a boss's round one: it has no other (a guard) (a ball's or a dome's surface and a cone's side take things, in a tube's bore too, and a tube's bore: its forty-fourth, forty-fifth and forty-seventh parts; a cone's far end wider than its base, or a revolution's than its -end, takes things: its forty-first part) | 4b.0c item 3b (revision 28, step 3) |
| `forge_spec/placement.py:_standing` (2) | The faces of a round item turned with its face but its far face, its side (a rod's, a tube's bore, a cone's, a ball's surface) and its joined end: it has no other (a guard); hollowing a ball or a dome standing round a side, on a ball or on a cone (its hollow would reach below the plane touching what it stands on: revision 28, step 4's thirty-sixth part, which hollows a block, a cylinder or a cone there; its inside and an open end's rim take things: its forty-sixth part) | 4b.0c item 1b step 5 (revision 27, item 10); 4b.3 (shell: any body) |
| `forge_spec/placement.py:_standing_turned` (2) | A turned or leaning item's faces but its far face, its sides, its inside faces and its joined face, and hollowing a leaning item but a block or a cylinder: it has no other face, and only those are hollowed leaning (guards) | 4b.0c item 1b step 5 (revision 27, item 10) |
| `forge_spec/placement.py:_turned_floor` (1) | A turned cut's faces but its floor: a cut has no other (a pocket's floor, a hole's, a slot's and letters' none: a guard) | 4b.0c item 1b step 5 (revision 27, item 10) |
| `forge_spec/placement.py:_flat_instances` (1) | An item on a face that is turned with its host, of a kind Forge doesn't turn yet: a region (its shape designed by the construction agent) | stage 5 |
| `forge_spec/placement.py:_host_faces` (1) | On a rounding's or a bevel's own face (a hole drilled through a rounded rim at 45 degrees): said as a fault, "no item to stand on", until 31 December 2026 | 4b.1 (depth by geometry for every cut and every host), on 4b.0d2's edge names (item 12): ADR-0038, proposed |
| `forge_spec/placement.py:_far_material` (1) | The far face of a turned item standing round a side, on a ball or on a cone (nothing is turned there: a fault says so first; kept as a guard) | 4b.0c item 3b (what stands round a side at any angle) |
| `forge_spec/placement.py:_place_on_hosts` (7) | An item standing at an angle; a leaning cut right through what comes down to a leaning item's far face (a leaning cut there whose material is the leaning item's own); a leaning cut right through the far face of what stands on a ball's surface or a cone's side (one square to it on its axis: revision 28, step 4); right through a pocket's floor round a tube's side where some of it is over the bore and some past it (all over it, or all past it: revision 28, step 4); right through the floor of a body hollowed round a side, on a ball or on a cone, over its solid foot, where it would end (into it to a depth, through the next face or through everything: revision 28, step 4's forty-sixth part); right through a pocket's floor in a round-ended tab's end where some of it would go on down the tab through its foot (all out of the tab's sides: revision 28, step 4's forty-ninth part); more copies on every copy of a host than a bound (section 9) | 4b.0c item 3b; 4b.0d1 (a leaning item's joint, and leaning on it); 4b.1 (depth by geometry for every cut and every host); the bound: section 9 |
| `forge_spec/placement.py:_through_leaning_far` (3) | A cut right through a leaning item's far face (or what stands on it or is cut into it) where the item leans on a turned or leaning item's face, or at a slant to its axis, or where the material under all it crosses there isn't the same (it would come out on more than one far face, or into a hollow and on) | 4b.0d1 (a leaning item's joint, on any face); 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_leaning_faults` (2) | Leaning past the most degrees Forge leans an item; a countersunk hole leaning | 4b.0c item 1b step 5; 4b.2 (a leaning countersink) |
| `forge_spec/placement.py:_leaning_over` (1) | A leaning cut right through where the material under all it crosses isn't the same (it would come out on more than one far face, or into a hollow and on) | 4b.1 (depth by geometry for every cut and every host) |
| `forge_spec/placement.py:_check_turned_edges` (2) | Rounding or chamfering all of a leaning item's edges at once (its far end's, those along its lean, and its joint, each made on its own); rounding, chamfering or threading a body or a cut with a second direction or a start off its face (schemas 1.14 to 1.16) | 4b.3 (rounding and chamfer on any selection: item 12); 4b.1 (item 2's two directions, with 4b.3's rounding on any edge) |
| `forge_spec/placement.py:_second_of` (1) | A second direction (schema 1.14), or a start off its face (schema 1.16), of a body leaning, turned in its face or hollowed | 4b.1 (every depth mode of item 2, as V2-stage4b.md 2.2 defines them) |
| `forge_spec/placement.py:_out_of_face` (1) | A cut's second direction (schema 1.15) leaning, with a counterbore or a countersink, or through the next face | 4b.1 (every depth mode of item 2); 4b.2 (the hole wizard's elements) |
| `forge_spec/placement.py:_cut_starts` (1) | A cut's start off its face (schema 1.16) leaning, with a counterbore or a countersink, or through the next face | 4b.1 (every depth mode of item 2); 4b.2 (the hole wizard's elements) |
| `forge_spec/placement.py:_behind_closed` (1) | Placing on the sides of a body with a second direction, or on its far end behind the face it stands on (only its far face takes anything) | 4b.1 (item 2's two directions), with 4b.0d1 (where its faces are out of the part, from the oracle's own shape) |

## 3. How deep a cut goes

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/placement.py:_end_depth` (1) | A leaning item cut through everything, through the next face or up to a face | 4b.1 (every depth mode of item 2, as V2-stage4b.md 2.2 defines them) |
| `forge_spec/placement.py:_up_to_from` (3) | Up to a face of an item with several copies, of a face that isn't flat, or, from a flat face, of a face not parallel to the one it is cut into | 4b.1 (every depth mode of item 2, as V2-stage4b.md 2.2 defines them) |
| `forge_occ/resolve.py:_comes_out` (3) | The preview finding how deep a cut goes when it isn't square to its face; how deep a cut other than a hole goes round a side, on a ball or a cone; a boolean of its mouth OpenCascade refuses | 4b.1 (depth by geometry for every cut and every host); the refused boolean: V2-stage4b.md 3.1 (Forge's own geometry where OpenCascade is weak) |
| `forge_occ/resolve.py:_first_out` (1) | Through the next face where less air is past where it comes out than its tool is carried into (where no material is under its mouth, or it never comes out, is the draft's, asked or CAN'T since 2b's fourth step) | 4b.1 (up to next, exactly as the definitions say) |
| `forge_occ/resolve.py:_built_before` (3) | Finding how deep, or which edges a rule comes to, where nothing is made before the cut, or what is made before it doesn't place or build: an UNABLE only where nothing else is said (what doesn't place says its own problem, which is said first; what doesn't build, named) | 4b.1 (each cut's depth found on the part as the build makes it) |
| `forge_occ/resolve.py:_mouth` (1) | The preview for a cut that isn't a hole, a pocket or a slot | 4b.1 (each cut kind's depth modes) |
| `forge_occ/resolve.py:reaches` (1) | Copies of one cut through the next face coming out at different depths | 4b.4 (each copy evaluated where it lands, its own depth) |
| `forge_cli/spec.py:with_unresolved` (1) | A cut through the next face the preview couldn't find how deep goes (any of the above, at `forge spec`); a rounding by a rule it couldn't find the edges of (section 4's rows of `ruled.py`) | as each cause above is closed |

## 4. Hollows

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/items/solve/_common.py:uneven_roundings` (1) | Rounding or bevelling an edge of a hollowed body where walls of different thickness meet (blind set 1's B1-24: a soap dish, its 3 mm floor and 2.5 mm walls, every edge rounded 5 mm) | 4b.3 (shell: several thicknesses, by Forge's own offset of the spec's faces, exact by construction: item 5) |
| `forge_plan/items/plan/_shells.py:_check_walls` (1) | The same, at the planner: no construction for it | 4b.3, with the row above |
| `forge_spec/items/solve/_common.py:_rim_runs_on` (2) | Rounding or bevelling, after a hollow, a rim's edges that run on smoothly into each other round the end of an edge rounded before it, by two roundings (a block's bottom edges rounded by one and its vertical edges by another, hollowed open at a side), or meet at a corner of the open side, the first made a fillet: the first made would round both (by one, made so: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-third part) | 4b.3 (rounding along tangent chains, item 12) |
| `forge_spec/placement.py:_hollow` (1) | Hollowing a kind other than blocks, cylinders, cones and balls | 4b.3 (shell: any body) |
| `forge_spec/items/solve/cone.py:hollow` (1) | Rounding a hollow cone's edges (its side takes things to the hollow: revision 28, step 4) | 4b.3 (shell: any body, reflex edges rounded by its thickness) |

## 5. Roundings, chamfers, holes, threads and letters

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/items/checks/_leaning.py:check_leaning` (3) | Bevelling a leaning round item's joint or a leaning hole's rim: an ellipse, its bevel's slope changing all round it; rounding a leaning item's joint beside a rounding of the edges running down into it (a leaning box's vertical ones); rounding the joint of leaning copies whose feet overlap (rounding each alone is made: V2-stage4b-0d1.md, 6) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_spec/items/checks/pocket.py:edges_missing` (1) | Rounding or bevelling the edges of a pocket of its own outline | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_spec/items/checks/_common.py:check_rounding` (3) | A rounding or a bevel as big as fits on its edges, taking all of a face beside them (a rib's top rounded right over, a hole's rim bevelled its whole depth, a tube's end rounded half its wall), but where the shape it leaves is a whole one (a box's vertical edges rounded, a rod's or a cone's end rounded or bevelled whole, a bowl); at a joint, round a boss, a cylinder or a tube, or bevelled round a rib or a tab; a cone's joint with a ball rounded past its foot's side, carried down to the ball, over the crease onto its own side (`foot_band`: a rounding from one face to a third across an edge between) | 4b.3 (rounding and chamfer on any selection: item 12; the rolling ball from the spec's faces, V2-stage4b.md 3.1) |
| `forge_occ/ruled.py:_written` (2) | Rounding or bevelling by a rule an edge that is neither straight nor round a circle (where a hole crosses a rod's side, a mitre two rounds meet in, a leaning hole's rim); one beside a face no step is known to have made (nothing drawn does this) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_occ/ruled.py:_way_out` (1) | A rule's edge beside a face with no one way out half way along it (a cone's point on it): nothing drawn does this | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_checks/ruled.py:_across` (1), `forge_checks/ruled.py:_about` (3), `forge_checks/ruled.py:_round_it` (1) | The same edges as the judge has them: a straight one along a slanting side (a cone cut through its axis), one round no circle, one whose faces aren't both turned about one line | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_occ/ruled.py:_meets` (1), `forge_checks/ruled.py:_face_loops` (1) | A rule of a round face's `outer` or `inner` edges: said as a fault at the draft where the face takes things; reached only of one that takes none (a round-ended tab's end on a ball) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_plan/edges.py:ruled_groups` (1) | Rounding by a rule an edge between two faces neither of which has a name in the part (two roundings each made another way than by one step) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_cli/spec.py:ruled_alike` (1) | Which edges a rule comes to on the spec's own shape where that isn't told: two of its surfaces touching along a line, an edge all where earlier rounds of a corner meet, known only within limits; which edges are a face's outer ones where a thread's groove, or letters, run across them | 4b.3 (rounding and chamfer on any selection: item 12), with 4b.0d2 (item 7: ADR-0035) |
| `forge_spec/items/checks/_common.py:listed_missing` (1) | Rounding or bevelling the rim of one broad face of a round-ended tab alone (its sides' edges and its half-circle, one line; both faces' are made, by either of its sets' names) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_spec/items/checks/_common.py:copies_joined` (1) | Rounding or bevelling the edges round the far face of copies of a body (a box, a rod) that overlap on one face, or stand side by side there, a side of each along the other's: standing as high, their far faces are one, each one's edges there running on into the other's where they join (a fuzz's six blocks in a small circle, their top edges rounded: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fourth part; four rods in a small circle, their rims bevelled: its fifty-sixth part; two posts in a row as far apart as they are wide: its sixty-third part) | 4b.3 (rounding and chamfer on any selection: item 12), with 4b.4 (patterns as items) |
| `forge_spec/items/checks/_common.py:joints_joined` (1) | Rounding or bevelling the joint of copies of a box that overlap side by side on one face, a side of each on one line with the other's and running on into it as one edge (a fuzz's two blocks 1.8 mm apart on a block's side, their joint bevelled: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-fifth part) | 4b.3 (rounding and chamfer on any selection: item 12), with 4b.4 (patterns as items) |
| `forge_spec/items/checks/_common.py:joint_hangs_over` (1) | Rounding or bevelling the joint of something round (a rod, a cone, a tube) standing on a flat face where it hangs over the face's edge, its joint running on under the overhang round the face's side: OpenCascade rounds it neither at once nor in two, and its bevel at once never finished (a rod over a rod's end's rim: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-seventh part; a box over it is rounded in two, V2-stage4.md 5.10); and of anything over a cone's end's rim, the side below slanting, where the judge holds the corner under the overhang square | 4b.3 (rounding and chamfer on any selection: item 12), with 4b.0d1 (the oracle's corners under an overhang at any angle) |
| `forge_spec/items/checks/_common.py:rim_runs_off` (2) | Rounding or bevelling the rim round the foot of something round standing on a face where the rim runs off the face partway (past it an edge ending at the face's edge), or reaches past it all round with its side leaving its foot at a slant (a cone's: how far the rounding runs in over its foot) (a fuzz's cone on a rib's end, its rims rounded: V2-stage4b-0c.md 3.5, revision 28, step 4's fifty-sixth part) | 4b.3 (rounding and chamfer on any selection: item 12) |
| `forge_spec/items/solve/hole.py:check_shape` (1) | A hole with both a counterbore and a countersink | 4b.2 (the hole wizard) |
| `forge_spec/items/checks/thread.py:physical` (2) | A thread that isn't metric (UN, BSP, trapezoidal, ACME); a metric size whose coarse pitch Forge doesn't know, unless its pitch is named | 4b.2 (threads and their tables) |
| `forge_spec/placement.py:_leaning_thread` (1) | A thread on a leaning item running into its foot | 4b.2 (threads with run-out), with 4b.0d1's joint |
| `forge_spec/items/checks/text.py:physical` (1) | A letter Forge's font has no glyph for | 4b.1 (wrap, emboss, deboss), with item 8's text in profile v2 |

## 6. Patterns

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_spec/placement.py:_pattern_offsets` (2) | More than one copy at each position of a pattern; more copies of one item than a bound (section 9) | 4b.4 (patterns as items); the bound: section 9 |

## 7. Building

| Where | What Forge can't do yet | Closed in |
|---|---|---|
| `forge_occ/planned.py:gap_of` (1) | A part where OpenCascade refuses every construction of an item (one that comes apart is a CAN'T, `forge_occ.apart`). Known of roundings, which Forge makes by their own sections where the edge is straight or a circle (V2-stage4.md 5.17): a rim that is neither (a countersunk hole's on a rod's side, a slot across it); a round going on round a sharp foot's corner (a block's joint with a ball, filleted, near a dome's rim); a joint with a ball or a cone bevelled 3 mm or wider round a foot whose upright edges are rounded; a pocket's floor's edges where a cut from the side leaves bits of them a tenth of a millimetre long; a cone's joint on a sliver a bore leaves; a rod's joint with a rod, bevelled, where a hollow block stands across it | V2-stage4b.md 3.1 (Forge's own geometry where OpenCascade is weak: 4b.3), each case kept as a regression as found |
| `forge_occ/planned.py:unproven` (1) | A part OpenCascade makes only by a construction whose proof doesn't hold there, and its judge holds (UNABLE, not HELD: no kernel misread it) | V2-stage4b.md 3.1, as the row above |
| `forge_occ/planned.py:run` (1) | A part OpenCascade warned of every way to make an item of, made all the same (`make.FORGIVEN`), and its judge holds (UNABLE, as the row above) | V2-stage4b.md 3.1, as the rows above |
| `forge_occ/planned.py:each_alone` (1) | A rounding whose edges OpenCascade makes only each alone (`make._each_alone`), and its judge holds what they make together (UNABLE, as the row above) | V2-stage4b.md 3.1, as the rows above |
| `forge_occ/planned.py:out_of_builds` (1) | A part not built within the builds a plan is given | the bound: section 9 |
| `forge_occ/planned.py:build_plan` (1) | A spec that makes nothing (every item a region) | stage 5 (regions made by the construction agent) |
| `forge_plan/planner.py:_plan` (1) | An item the planner meets a gap in (any of sections 1 to 6) | as each cause is closed |
| `forge_plan/planner.py:preview_plan` (1) | The same, in the preview's plan | as each cause is closed |

## 8. What the judge leaves unchecked or uncounted

A part whose field no check holds is VERIFIED EXCEPT that field, named in
its verdict; never VERIFIED.

| Where | What Forge can't check yet | Closed in |
|---|---|---|
| `forge_checks/compiler.py:_by_its_shape` (1) | A number no surface of the part measures, whose change changes only what the oracle bounds by a zone rather than makes (a pocket's depth, its floor all rounded away between its corners; a rounding along a curved edge with no place its ball rests on both faces); two items concentric whose centres can't both be fitted, a fit's size by its table: no number of their own to vary. Every other is told from the part with a little more and a little less of it (V2-stage4b-0d1.md, 7) | 4b.3 (roundings on curved faces made exactly; rounding's checks on any edge) |
| `forge_checks/compiler.py:_not_placed` (1) | An item's fields where the judge's placement couldn't place it | 4b.0d1 (placement and the oracle on the compiled core) |
| `forge_checks/oracle.py:_euler` (1) | The through-holes of a part whose own surfaces touch at a point or along a line without crossing (a rod lying on a face), or that has others than its shape has without what is only bounded (a rounding's corners, a thread's groove: one fuzzed part in 250): listed as not cross-checked, no ending changes. Every other part's are counted from its own shape, certified (V2-stage4b-0d1.md, 15) | 4b.0d2 (item 7: such a count UNKNOWN and held, false holds budgeted; ADR-0035) |

## 9. Design bounds

Not gaps: limits Forge keeps on purpose, each with its reason. At release
the owner confirms each, or it is raised.

- **Copies of one item** (`placement.MAX_COPIES`, in `_pattern_offsets` and
  `_place_on_hosts`): a pattern of more copies than this is refused, so
  that every program can place, build and judge each copy within its time
  budget. Raised with 4b.4's patterns and the compiled core (4b.0d1) as
  their measured speed allows; confirmed at stage 9.
- **Builds a plan is given** (`planned.MOST`, `out_of_builds`): the build
  loop's search for constructions OpenCascade accepts is bounded so a run
  ends. Confirmed at stage 9, with each refusal behind it a kept
  regression.

## 10. Gaps the live runs found that no code site says

| Gap | Found by | Closed in |
|---|---|---|
| A load, a stress or a safety factor ("a load of 150 N ... a safety factor of at least 2"), or strength said in words ("strong enough to hang a coat on"): asked about, as Forge can't check strength | the corpus's R10; X11, asked since its second run | the schema: V2-stage4b.md 2.2 item 25 (loads, supports and requirements); 4b.14 (engineering calculation); 4b.15 (analysis); stage 6 (strength, by 4b.15's core) |
| Mass properties beyond a limit (centre of mass, inertia), and a material per body | the corpus's R01, R11 and R13 (their mass limits, checked since schema 1.11) | 4b.10 (a material per body, mass, centre of mass and inertia from the B-rep) |
| A rounding along an edge on a curved face where the item's own outline turns a corner (one rounded less than a third as far as the rounding reaches is one): measured along the rest of the edge, only bounded there. OpenCascade's own was 0.8 mm off a rolling ball's at the corners of a pocket in a ball, its rim rounded 6 mm (V2-stage4b-0d1.md, 8) | the broad fuzz (draft 400039), once such roundings were measured | 4b.3 (roundings on curved faces made exactly) |
| A pocket's rim round a side rounded nearly as far as its walls are long (a hexagonal pocket 10 mm across in a tube 60 mm across, its rim rounded 4 mm): at each corner OpenCascade's rounds run through each other, alone too, and the rounding is UNABLE (V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-eighth part) | the broad fuzz (draft 405591) | 4b.3 (roundings on curved faces made exactly) |
| A cut that meets a rounding on a boss a millimetre across in a bore: OpenCascade holds the corner where they meet 0.00013 mm loosely, more than the 0.0001 mm taken, whichever way it is made, and the cut is UNABLE (the same part) | the broad fuzz (draft 405612) | 4b.0d1 (certified intersections: V2-stage4b-0d1.md, step 4) |
| A hole whose wall passes within 0.01 mm of a pointed cone's tip (an 11 mm hole square to a cone's base, its axis 5.501 mm from the cone's): about half such holes are made, their edge followed by Forge (V2-stage4b-0d1.md, 11); of the rest OpenCascade's boolean warns, finds nothing to cut, or makes a part the judge holds, and the hole is UNABLE | the broad fuzz (draft 25665), and 60 drawn so | 4b.0d1 (certified intersections: V2-stage4b-0d1.md, step 4) |
| A part to fit within a box in any orientation, or a limit on a size not along the part's own axes | the corpus's R13 (its height limit, checked along z since schema 1.11) | 4b.10 (requirements), with item 15's views of them |
| Copies of a body at its own place (a row or a ring of balls, rods round a hub): bodies that cross are each at their own place since schema 1.13 (V2-stage4b-0c.md, 3.3, revision 18), one item per body | the corpus's A03 (three balls, drafted one by one) | 4b.4 (patterns of bodies) |
| Positions measured from a point of the part, not from a face's edge or centre ("from the pivot point") | the corpus's exoskeleton upper and forearm rails, their positions assumed, or measured from the outline's point (0, 0) where a place on its end is from its box's middle (asked, the question saying where that middle is: V2-stage4.md, 14.11) | 4b.0 item 8 (datums: points as items others refer to) |
| One body's shape intersected with another's, or one subtracted from another (a cube and a sphere keeping what they share; a cube less a sphere) | the corpus's A01 and A02 | 4b.3 (combine, subtract, intersect) |
| Two parts in one brief ("two separate PLA cubes ... not touching") | the corpus's X12 | stage 8 (assemblies) |
| A strip, plate or bar bent ("bent 90 degrees in the middle", "bent legs 40 mm long with 15 mm bends", "curved at about 10 degrees"): drawn as blocks meeting at a sharp corner, its bend asked about, or UNABLE | the corpus's bent strip and L-bracket (zoo2_bent_strip, zoo_l_bracket_bent), handle (zoo2_handle) and curved plate (plate_curved_sized_twice) | 4b.1 (bent plate) and 4b.6 (sheet metal: bends, their radii and allowances) |
| What a body's own roundings and bevels take from it, where the solver asks whether a point lies in it: what is on a face that lies where a block's rounded corner was is asked about as inside it (V2-stage4b-0d1.md, 12) | the solver's own shapes held to the judge's | 4b.3 (rounding and chamfer on any selection: item 12) |
| A STEP file's corner where two loops of one face touch (a boss whose rim touches the edge of the face it stands on): OpenCascade's writer gives each loop a corner of its own there, and leaves a loop of a face beside it going from the one to the other, which the standard doesn't allow; every program tried joins them, for they are at the very same place (V2-stage4b-0d1.md, 10) | Forge's own STEP reader (generated part 1011) | 4b.8 (STEP files as other programs write and read them): the two loops written as one, or the face cut in two there |
