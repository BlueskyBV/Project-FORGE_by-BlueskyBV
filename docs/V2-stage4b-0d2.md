# Forge V2, stage 4b.0d2: which edges and faces, in what order, how many bodies

Status (31 December 2026): **designed; steps 1 to 4 built** (3 to 6, 8 to 11). Companion to
[V2-stage4b.md](V2-stage4b.md), 2.2 items 7 (several bodies), 11 (the order as
a graph) and 12 (topology contracts and selection), and to
[V2-stage4b-0d1.md](V2-stage4b-0d1.md), whose sections 15 and 16 built what the
judge needs here: the through-holes, and the edges, of the spec's own shape.

---

## 1. What is missing today

A rounding names a whole edge set of one item: a block's four `vertical` edges, a
post's `top`. So Forge can't say

- one edge ("round the front top edge 5 mm", "round the two corners at the left
  end"), the commonest rounding of all after "all of them";
- edges by a rule ("break every sharp edge 0.5 mm", "round all the inside corners",
  "bevel the edges round the top face");
- that something is made after a rounding ("round the block, then drill through the
  rounded edge": a hole is made before every rounding);
- a part of more than one body (a lid beside its box, a clip and its pin).

And two faces it makes can't be stood on: the rim of an open hollow, but a round one's
or a whole frame's, and the ring a bore leaves of a pocket's floor (V2-gaps.md).

## 2. The steps

Each is a schema minor, read, placed, judged, built and drawn by every program on its
own, with old against new after it (the same endings on what is already drawn).

1. **Edges by their two faces** (schema 1.17; 3): one edge or some of a box's, an
   outline's corners by their points.
2. **Edges by a rule** (schema 1.18; 4), resolved before confirmation, shown, and judged
   by the rule on the oracle's shape.
3. **A rim, and a floor with a hole in it, as faces** (5), which take what a flat face
   takes, by what is left of them.
4. **The order as a graph** (schema 1.19; 6): `after`, and `as_of`.
5. **Several bodies** (schema 1.20; 7).

Then d3 (sketches, pinned algorithms, freeform hosts).

## 3. Edges by their two faces (step 1)

**In the draft.** `which` is an edge set's name, as before, or a list of edges, each the
two faces of the item it lies between, written together: `"which": ["+x+z"]`, the edge
between a block's +x and +z faces; `["-x+y", "-x-y"]`, the two upright corners at its -x
end. The faces are the item's own, as `on` names them. A block, a post, a rib and a
square-ended tab have them. An extrusion's corners, whose sides have no names of their
own, are named by where they are on its outline: `"which": [[0, 10], [40, 10]]`, the edges
along its axis at those corners of its profile, inside and outside ones alike.

**What they are.** The edge between two faces is the whole line they meet in, every
piece of it a cut leaves, on every copy, as an edge of a set is. Two faces opposite one
another share none: a fault. What the item's own page leaves out of its sets is left out
here: a post's foot on its face is its joint's.

**Smoothly on.** A ball rolled along an edge rolls on where the edge runs on smoothly
into another. So a rounding of an edge that ends at a corner an earlier fillet rounded
runs on round the corner and along the edge beyond it. A rounding is of all of such a
chain or none: naming part of one, the person is asked for the rest (as for a hollow's
rim that runs on, edges.md). A corner an earlier bevel cut is a corner still: the
rounding stops at the bevel, and runs along the bevel's own edge there only when the
edges either side of it are both named.

**As big as fits.** Each of an edge's two faces is as wide as it is across from the edge;
a rounding takes at most that, or half where the edge across is rounded with it. It is
what every named set's limit has been all along (a box's `vertical` half its narrower
side, its `top` half that and its height), worked out from the edges themselves.

**Each program its own way.** The solver's checks (`edges_named`) and the judge's
(`place.body_edges`) read the names each for itself; the oracle makes a chain of edges of
those named, as it does already of the ones a shell leaves inside; the planner names each
by its two faces and the line it lies on, as it does every edge; the generator draws them
from the faces of its own model.

## 4. Edges by a rule (step 2)

**A rule.** `{"every": "outside" | "inside" | "any", ...}` and what narrows it: `of` (items
that made a face beside the edge), `between` (two items, a face of each), `round` (a face,
whose own edges they are, with `loop`: its `outer` one, or the `inner` ones of what is cut
into it), `along` (an axis: the straight edges that run along it), and `but_not` (items
whose edges are left). It is asked of the shape as it stands when the rounding is made,
and the rounding stays one item, made once, last with the others in the spec's order.

**Resolved before confirmation**, as a cut through the next face is
(`forge_occ.resolve`, `forge_occ.ruled`): the preview builds what is made before the
rounding, takes the edges that meet the rule, by which way they turn and by the faces they
lie between (each built face known by the item and the face that made it), and writes them
into the draft beside the rule, as `found`: each edge by its two faces, which way it
turns, and the line or the circle it runs along, from where to where. The person confirms
those. An edge that is neither straight nor round a circle (two holes crossing) is said,
UNABLE until 4b.3 rounds any edge.

**Judged by the rule itself.** The judge asks the rule of the edges the oracle finds on
the spec's own shape, nothing built (`forge_checks.edges`, `forge_checks.ruled`), rounds
what it comes to there, and holds what was confirmed to it both ways: every edge that
meets the rule is in it, and every edge in it meets the rule. `edges.py` is compiled for
it, as the count was. The generator drafts a rounding by a rule where its own model knows
the set the rule comes to.

**Several sets of one size** ("round the plate's upright corners and the boss's top 2 mm")
stay several roundings, each citing the same words: one item for them is item 20's
(composites), where every kind's are.

## 5. A rim, and a floor with a hole, as faces (step 3)

A face's outline becomes loops: one outer, and what is cut out of it. A flat face
already says what it holds (`holds`) by its outline, and what is cut into it is asked
about by what the material under it is. The rim an open hollow leaves is the face less
the hollow's mouth, and takes what lies wholly on it, or stands across it into the
hollow's mouth, as the material under a face says; a pocket's floor a bore runs through,
the floor less the bore's mouth. Both are found already for the confirmation view
(`SOLVE.rim`, `PLACE.rim`); this step lets them be stood on and cut into.

## 6. The order as a graph (step 4)

**Today** (frame.md): each time the earliest item in the spec whose dependencies are
made; roundings, bevels and threads last, in the spec's order. That stays the default,
said at confirmation.

**`after`**: an item may name items it is made after, a rounding among them. Then

1. what isn't after a rounding is made first, as today;
2. when all that is left to make waits on a rounding, the roundings are made in the
   spec's order, up to the one waited on;
3. and so on until everything is made.

So a hole drilled `after` a rounding cuts the round as it stands; a post stood `after` a
rounding stands on what the rounding left of the face; a second rounding of an edge the
hole made comes after the hole. A loop is a fault.

**`as_of`**: a cut's end and a rule are asked of the shape as it stood after a named item
rather than of all made so far ("through the next face, as the block stood before its
ribs"). The oracle keeps its shape at every step already.

Every program works out the order from the graph its own way, as it does the default one;
the compared layouts hold them to each other. The generator draws orders at random.

## 7. Several bodies (step 5)

**In the draft**, a body that stands apart says `"body": "new"`; what stands on it, is
cut into it or rounds it belongs to its body. A cut goes through its own body only, unless
its `scope` names others or `all`. Bodies may touch, on a face; they may not cross (a
question: fused, or apart?).

**In the parts.** The oracle's shape is one per body, and the judge holds the built solids
to them, matched by where they are: as many as the spec has, each whole, each body's
through-holes and sealed hollows counted (d1's section 15), a count that can't be settled
UNKNOWN and held (ADR-0035). ForgeIR's rule of one terminal solid is relaxed by an added
kind of document, the old ones unchanged. STEP holds a solid for each, 3MF an object, the
views each in its own colour, and clearances between bodies are measured.

## 8. Step 1, as built (31 December 2026)

- **One word.** Read, a list of edges is one text (`forge_spec.edge_names`), each edge
  spelled one way and all in one order, so a set stays one word wherever it is kept or
  compared: `+x-y,+x+z`; `(0.0,10.0),(40.0,10.0)`. The draft and the lock hold the list.
- **The checks** (`items.checks._common`) work out a box's limits from its edges'
  own two faces (`listed_limit`); ask about an edge that runs on smoothly round an earlier
  fillet's corner into one not named (`_runs_on_round`); hold two roundings of one box to
  each other across every face they share. An outline's corners each have their own size
  and way (`outline.rounded_at`).
- **The oracle** follows a box's edges that run on into each other round corners as one
  chain, on the hollow's side of an open rim too (`items.oracle._shapes._run_together`);
  a shell that leaves some of a rounded box's edges to be rounded inside is told more
  exactly for it than before.
- **The planner** makes a list that is a whole set as that set, and asks of any list where
  its edges are (along it, round its far end, round its foot) what it asked of the names.
- **The generator** rounds one to three of a box's edges one by one now and then, then
  edges that run round those corners; its truth is its own. An outline's corners the fuzz
  draws (its mix from 700,000 on), with the boxes'.
- **Found by it:** an extrusion turned in its face by an angle, its corners rounded and then
  an end's edges, wasn't built: the planner looked for the corners' arcs where they would
  be unturned.

Tests: `tests/test_v2_plan_listed.py`.

## 9. Step 2, as built (31 December 2026)

- **In the spec**: `draft.EdgeRule`, `FoundEdge`; `items.checks._common.check_rule`; the
  lock refuses a rule nothing was found for yet; how it is said counts what it comes to
  ("every outside edge of p's +z face (4 of them)"), and a brief's own count is held to it.
- **What a rule leaves out**: letters' and threads' own edges (`KindSpec.ruled_edges`).
- **Smoothly on.** What a rule comes to is closed under running on smoothly, as step 1's
  lists have to be: a fillet's corner between two edges of it is its too, though the rule
  alone would not have taken it.
- **Which item made a face** is asked of the steps: in the judge, whose solid has its own
  surface there; in the preview, whose step made it, by the names each step gave. A
  hollow's faces are its body's too.
- **The judge's edges compiled** (`native/forge_numeric_native/src/edges.rs`): from 0.2 to
  20 seconds a part to 3 to 100 thousandths, held to the NumPy ones on every plain shape,
  letters and generated parts. The judge asks for them once for the part and once for
  every other choice it tells the part from (a rule's edges are another part's there).
  Two surfaces that touch along a line are said to at once, not after a million cells;
  where a ring's tube runs on from a corner beside a rod's side, each curve keeps to its
  own surfaces.
- **Faces whole.** Where one item's face lies flush with another's and runs on into it,
  the built part has one face there, both items'; so the judge joins them: by the edges
  round each, and across it from one ring of edges to another.
- **Where rounds of others meet** (the corner of a box whose top is rounded, its upright
  edges sharp) the judge knows the part only within limits: it asks the rule as if they
  met in a mitre, and says so where an edge that is all in there matters.
- **Outside and inside at once.** One rounding may take away and fill (`any`): where the
  two come to one corner, how they blend is a zone's, as wide as each may show the other.
  The planner makes them at once, or one sort before the other, or each group of edges
  that meets no other by itself.
- **Found by it:** a bevel on a round face was OpenCascade's, its size measured straight
  from the edge, where the definitions measure it along the face (2 micrometres' worth on
  a 1 mm bevel of a 9 mm rod's side): made by Forge's own sections now; two rounded edges
  that bend towards each other part farther from their corner than their ways there say,
  and the zone reaches that far; a box's edges rounded with its bevelled top's, four of
  them meeting at a corner, OpenCascade held only loosely, and Forge's sections cut a
  mitre's end short: Forge makes the ball that rests against all four faces, and of a
  corner with another edge left sharp what each of the others takes; a cut before the
  rounding with nothing left to take was said as the preview's failing, not the cut's own.

- **Shown.** The confirmation views mark each edge a rule comes to, in front or behind, and
  the fixed wording says how many are of whose faces ("16 of them: 12 of p, 1 between p and
  b, ...; 1 inside").
- **Every rule asked of both** (`tests/v2_rules.py`). Of any part, every item, face, loop of
  a face, pair of items and axis is a rule; each is asked of the built part's own edges and
  of the judge's shape, and the two must come to the same. The fuzz asks them of every part
  it passes, some 50 to 100 rules a part. The first 200 parts found what drafting rules by
  the hundred had not: a face nothing can be placed on (an outline's side, an open end's
  rim, a foot) wasn't known to the judge, nor a cone's foot carried down as its side; a
  revolution's end counted as its side too, and a round-ended tab's end as its narrow
  sides; one copy's wall was taken for the next one's floor, facing the same way; a rod's
  foot in the plane of a floor beside it, facing the other way, was taken for the floor's;
  a hollow's faces without a name weren't its body's; and a pocket through the next face,
  as deep as the draft says to a millionth of a millimetre, left the judge a sliver of its
  floor, so such a cut is made a hundredth past there.

Tests: `tests/test_v2_plan_ruled.py`, `tests/test_v2_checks_ruled.py`,
`tests/test_v2_rules.py`; the fuzz's mix from 800,000 on.

## 10. Step 3, as built (31 December 2026)

**Rims.** The solver and the judge each make the rim of a face a shell leaves open once
the hollow is known (`SOLVE.rim`, `PLACE.rim`), from the hollow as it is, not from the
walls' thickness again: a box's with any walls beside it open too (a U, an L, two strips;
a lone wall's end a rectangle of its own), a side's of a leaning box clear of its foot, a
hollow cone's end and an open dome's, their wall sloping or curving under them (read off
its own half section, as under a revolution's end). A mouth's corners are the hollow's:
until now they were taken as sharp, so that a hole into the wall behind a round corner was
said to cut nothing. A turned, leaning or standing body's rim takes things as it stands
upright, a leaning one's walls read back along its axis. What a rounding of the rim leaves
of it, and what one of an upright edge does, is asked about as on any other face.

**A floor with a hole.** A face says whether it has one hole in its middle and what it is
without it (`Shape.opened`, `FlatFace.opening`; `Outline.opened`). A cut may cover all of it: a
pocket's floor there is the pocket's outline less the hole, a face like any other, however
deep a stack of them; how far down the hole runs, and whether a wall shuts it there, goes
with the face (`open_under`; `still_open`), so a rebate deeper than its hollow has a whole
floor. A revolution's end is held to what is under its ring, not under its bore.

**Found by drawing them.** The broad fuzz draws rims, cuts round mouths and what goes on
their floors from seed 900,000 on. It found, beside the round corners above:

- a hole down through the rim of a hollow cone wider there, out of its slope, refused by
  OpenCascade most ways round it (its tool's end on the slope at a point): its tool is
  carried past, where the body's own half section shows air there (`forge_plan.tools._out_of_its_slope`);
- a leaning body hollowed open at its foot stopped short of the face it leans on on one side
  (it was held, not passed): its hollow is made from behind that face and kept to it;
- the judge's edges: one of two edges a hair apart followed to the other's end
  (`forge_checks.edges`, and its Rust); by a rule, two faces a thin wall apart taken for one,
  a ring's far side seen past it from one place alone, and a plate's top taken for a cup's
  that stands on it upside down, open at a side too (`forge_checks.ruled`).

**Said, not built:** nothing goes on the floor of a pocket that is deeper than what has the
hole is known to run (a tube standing on a plate, cut down past the plate's top: V2-gaps.md);
a pocket round the narrow end of a hollow cone, whose hollow widens under it, is asked about.

## 11. Step 4, as built (31 December 2026)

**`after`** (`Item.after`; frame.md, "The order the part is made in"). Three programs work
the order out, each its own way: the solver (`placement._order`: what is ready first, a
rounding only when nothing else is), the judge (`place._sequence`), the generator of test
parts; the planner makes what is made in the order the layout says. What waits on a rounding is checked against the part as the rounding left it (`made_since`,
`as_it_stands`): a cut runs over a round; what stands, stands on what is left. A part whose
items aren't made in the order of its lines says the order it is made in when it is
confirmed. Two drafts that make unlike things after a rounding are asked about (`compare`).

**`as_of`** (`Through.as_of`, `EdgeRule.as_of`; sizes.md, "As of an item"). A cut as of an
item is one through the next face (`ends.ThroughNext`, its `last` where it goes through
everything) whose depth the preview and the judge each find on the part as it stood: the one
building it up to that item, the other from its own steps up to it. It is cut that deep, its
tool carried on past its end only where nothing made since may be there, by the boxes, in
the planner and in the judge alike. A rule is asked of the part as it stood, by each on its
own, and comes to those edges of the part now that run along one of those.

**The preview finds one after another**, cuts' depths and rules' edges in one pass, as the
part is made: a cut made after a rounding by a rule goes through what that left, and a rule's
edges are those of the cuts before it, each found by then.

**Found by drawing them.** The fuzz draws `after` from seed 1,000,000 on, `as_of` from
1,100,000 on. It found: two faces folded flat against each other (what stands on the line a
round starts from) asked a rule of as if they met; a round that ends half way across a face,
its face taken for that one's, which it touches there (`ruled._spots`); an edge under letters
something stands over, made by a cut through both, not among a rule's (`ruled.Shape.covered`);
a point level with where an arc of an outline meets a line taken for inside it, by a rounding
(`outline.Shape.inside`, and the generator's own); a rounding by a rule with no room, refused
and not said, where it was first made in parts (`forge_occ.room`);
and, in the compiled judge, two surfaces nearly along each other at a corner, come to by
neither within its own bound, which stopped the whole program: a call that stops on such a
fault now stops alone, and says so (`guarded`, src/lib.rs; the library's interface 10).

**The generator** draws the order (`_listed_out_of_order`): a part's items listed at random,
each that would be made too early by the order's rule, worked out there a third time, said to
be made after the one it should follow; a hole or a pocket across a rounded edge, made after
it (`_across_a_round_now_and_then`); and a hole through the first body as of an item, a boss
standing over its end (`_as_it_stood_now_and_then`). Its parts' truths are its own.

**What the preview builds to find one thing** is kept for the next (`resolve._Finding`): a
draft with four of them is found in half the time.

**On the way**, not of this step: a part with something 0.005 mm narrow in it asked for fifty
million places all over it, and gigabytes, to be shown to have no sealed hollow
(`oracle._few_seeds`). Such a thing asks for them round itself alone now, and past four
million the count is given up, and said.

Tests: `tests/test_v2_after.py`, `tests/test_v2_eval_order.py`; the fuzz's mixes.

## 12. The exit

Every ability of 1 drawn by the generator with its mutants and near-misses, two sources
agreeing on every counted seed; the drafts already drawn ending as they did; and the
V2-gaps.md rows that name 4b.0d2 closed.
