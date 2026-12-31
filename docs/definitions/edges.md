# Edges, and rounding or chamfering them

Status: **draft, for your approval.**

An **edge** is a line where two faces of the part meet at an angle. A
**fillet** rounds edges ([fillet.md](fillet.md)); a **chamfer** bevels them
([chamfer.md](chamfer.md)).

## Outside and inside edges

- An **outside** edge has the material on the narrow side of the angle: the
  edges of a block. Rounding or chamfering it takes material away.
- An **inside** edge, or inside corner, has the material on the wide side:
  where a post meets the plate it stands on, or round a pocket's floor.
  Rounding or chamfering it adds material into the corner.

## Edge sets

A fillet or chamfer names its edges by meaning: an item (`of`) and one of
that item's **edge sets** (`which`), as its kind's page lists them, such as
a block's `vertical` edges or a boss's `joint`. Edges are never picked by
position or by number.

- An edge set names edges of the item as its own fields make it: a post's
  `top` edges are the edges round its top face, not the rim of a hole cut
  into that face (which is the hole's own `top` edge set).
- An edge that another item cuts across is still one edge: every piece of
  it left is rounded.
- Some of a box's edges, and not a whole set of them, are named one by one
  (schema 1.17; "Edges named one by one", below).
- Roundings and chamfers are made one after another, in the order the
  part is made in ([frame.md](frame.md)). An edge set that
  runs round a face whose corners an earlier rounding has rounded (a
  block's `top` edges, after its `vertical` edges) follows the face's edge
  as that rounding left it: round each rounded corner too, so the two
  roundings meet smoothly. Where an earlier rounding has taken an edge's
  corner away and the edge runs on smoothly into that rounding's own edge,
  there is no corner left to round there. Round a corner it follows, a
  rounding is no bigger than the corner's (it would reach past its own
  middle). Round corners an earlier bevel has cut (`s` each way), it runs
  along each corner's bevel, cut back at each end where it meets the edges
  beside it: it is less than `s (1 + 1/√2)`, about 1.7 times the bevel, so
  that some of the corner's bevel is left to run along. An edge already
  rounded or bevelled isn't rounded again, whatever set names it (a
  tube's `top` and its `outer` both hold its far end's rim round its side;
  a joint named from either side of it).
- On a body a shell opens, an edge that borders an open face is the rim's:
  rounding it rounds the outside edge and the inside edge of the walls' ends
  alike, so each rounding is at most half the wall's thickness. At exactly
  half, the two meet in the middle, rounding the rim right over (or
  bevelling it to a ridge): Forge doesn't make that yet, and asks.
- A rounding (a bevel) as big as fits on its edges takes all of a face
  beside them: a rib's top rounded half its thickness rounds it right over,
  a hole's rim bevelled its whole depth takes its wall. Forge makes that
  only where the shape it leaves is a whole one: a box's (a post's, a
  rib's, a tab's) vertical edges rounded half its width or thickness (its
  ends round), a cylinder's, a boss's or a cone's end rounded or bevelled
  its whole radius (a dome, a point) where its length leaves some of its
  side, a round pocket's floor rounded its whole radius where it is deeper
  (a bowl), and a rounded corner's floor rounded by the corner's radius;
  at a joint, all of what stands' side or of the face beyond it, but
  round a boss, a cylinder or a tube (its straight round side), or
  bevelled round a rib or a tab. Elsewhere it is UNABLE for now. Within 0.05 mm of as big
  as fits, it leaves a sliver of a face less than 0.1 mm across, too narrow
  to measure a size by: you are asked for less, or, where Forge makes it,
  as big as fits.
- A round-ended tab's `vertical` edges run on smoothly into the half-circles
  round its `top`: a ball rolled along the one runs on along the other. So
  either name rounds (bevels) all of its rim, round each broad face, up one
  side from its foot, round its end and down the other; named by both, they
  are rounded once, and the second is a fault, as any edge named twice.
- A rounding (a bevel) is made after what is on the faces either side of
  its edges: a hole's mouth, or what stands there, within its size of an
  edge it rounds would be run into, and the round wouldn't be one (on a
  face square to a rounded edge, within the corner it rounds); so would
  what stands there wider than the face, over the edge (over a round end's
  rim, rounded all round it), and what is cut
  into another face and comes out on this one there (a hole right through).
  You are asked: further from the edge, or a smaller rounding. An item moved with
  what it stands on (on a ball, a cone or a side, or on a turned or leaning
  item's face) is asked about so as it stands upright. (A block's faces; a
  cylinder's and a cone's ends and sides; a boss's end and side, a post's,
  a rib's and a tab's faces, a tube's ends, their rims round its side and
  its bore: V2-stage4b-0c.md 3.5, revision 28, step 4's fiftieth part.)
- A cut's rim (its `top` edge) is rounded (bevelled) after what is cut into
  the face round it or stands there, its round running out over the face
  by its size all round the mouth. Another copy's mouth within twice its
  size (each rounded), another cut's mouth or what stands there within it
  (and further, by as much as a rounding of that one's rim or of its joint
  runs out), a mouth of a cut coming out there from another face, the
  face's edge within it, or where a rounding of the face's edges starts on
  it: the round would run into it, or off the face. You are
  asked: further apart, or a smaller rounding. Round a side, so on the side
  unrolled flat (which keeps how far apart things on it are), its ends'
  edges too, and a round-ended tab's end's where its half meets the tab's
  flat sides. On a ball's surface or a cone's side, each held as the
  circle within its reach of its point: on a ball, the arc between the two;
  on a cone, the chord between their points less their reaches (V2-stage4b-0c.md
  3.5, revision 28, step 4's fifty-sixth part); a cut coming out there (up
  through a dome from its flat face, right through a whole ball or a cone's
  side) held as the circle its mouth comes out in, round where its axis
  does (the fifty-seventh part). The face's edge a mouth lies
  along (a pocket flush with it: a step) is no rim's: the round stops there.
- A hollowed body's edges bordering a face its shell leaves open are
  rounded after the hollow, round the rim (frame.md, "The order"). Where
  one meets there an edge not bordering it, rounded before the hollow (a
  block's bottom edges rounded, hollowed open at a side), the rim runs on
  smoothly round that one's end and up the rim's edge beyond it, and the
  round with it: you are asked to round that edge too, or leave one of
  them; where another rounding rounds it, the first made would round both
  (UNABLE for now). A bevel made before ends in a corner the round stops
  at.
- A joint lying wholly inside another body (a post's foot on a boss's end,
  both under a dome) has no edge there to round: you are asked to stand
  the body clear of it, or leave the joint. One only some of which lies
  inside it is rounded where it is.
- An edge set that names no edges at all is never skipped: a whole ball has
  no rim to round (the writer is asked again); a body standing wholly on a
  face has no outside edges round its base, only its `joint` (you are
  asked; an extrusion or a revolution, which has no `joint` to round yet,
  is told so: V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fifth
  part); where a cut has taken an edge away, that is found when the part's
  shape is worked out from the spec, before anything is built, and you are
  asked.
- What stands across an edge a rounding or a bevel rounds (beside the
  body, its material over it, the edge going on past it either side: a tab
  across a post's top edge), the rounding would run into and on again: you
  are asked to stand them apart, or leave the rounding off them
  (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-seventh part). An edge
  all within what stands there, or running into it at an end, is rounded
  where it is.
- What is on a pocket's floor within a rounding or a bevel of the floor's
  rim (its `bottom` edges), which fills the corner round the floor after
  it: you are asked to put it further in, or make the rounding smaller
  (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-eighth part).
- A box (a block, a post) hanging off the face it stands on has its foot's
  rim as an edge there, a rounding of it (its `bottom` edges, or an edge
  set that holds them) running in over the foot by its size. At a corner
  of its foot off the face, the roundings of its two edges meet: where the
  face's edge runs within the rounding's size of both of them there, you
  are asked to stand it further onto the face or off it, or make the
  rounding smaller (V2-stage4b-0c.md 3.5, revision 28, step 4's seventieth
  part). An edge of the foot running off the face partway, the face's edge
  crossing it away from its corners, is rounded where it is.
- Over what is cut into the face under its foot (a pocket, a hole, letters),
  a body's base is open, with edges round it: an edge set holding its
  base's edges with others (a cylinder's `both`, a block's `all`) would
  round them too, which isn't made: you are asked to stand them apart, or
  leave the base out (V2-stage4b-0c.md 3.5, revision 28, step 4's
  sixty-sixth part).

### A turned item's edges

A turned item's edge sets (place.md, "Turned in the face"), and those of
what is on a turned item's faces ("A turned item's faces"), are the edges
they are with it upright and unturned, turned with it: a turned post's
`vertical` edges are its four upright edges, each turned about the line
through its point; a hole's `top` edge on a turned post's side is its rim
there; a turned round-ended tab's `joint` is round its foot turned (its
fifty-seventh part). Each is rounded or chamfered as it would be upright,
every rule above holding as it does there.

### A leaning item's edges

A leaning item's (place.md, "Leaning on the face") far end's edges (a
post's or a block's `top` edges, a boss's or a cylinder's `top` rim) and a
leaning box's `vertical` edges, those along its lean, are the edges they
are with it upright, leaned with it: each long edge runs from where it
meets the face's plane, which differs from one to the next. Each is
rounded or chamfered as it would be upright, the round running on down to
the face's plane and stopping there; a far end that dips into the face
has its edge where it is out of the face, its round stopping at the
face's plane alike.

Its `joint`, where it meets its face, is round its foot: a leaning box's
four sides meet the face at angles of their own, each edge straight; a
leaning boss's or cylinder's one round side meets it in an ellipse, the
angle between them changing all round it. A leaning hole's rim (its `top`
edge, or its counterbore's) is that ellipse in the face it is cut into.
Rounded, each is what a ball rolled along it leaves, touching both faces
all the way: on the side it leans towards, where the corner is narrower
than a right angle, the round reaches further out over the face and
further up the side than its radius (`r tan(45° + tilt/2)` in the plane it
leans in), and less far on the other. All that must be there: the face
beyond the foot, the side up from it, and, round a hole's rim, its wall's
depth; and the ball must be small enough to roll round the ellipse where
it bends most, or you are told the most that fits. A chamfer of a leaning
box's joint is `size` along each face; one of an ellipse, whose bevel would
change its slope all round, Forge doesn't make yet (UNABLE), nor a joint's
rounding beside a rounding of the edges running down into it (a leaning
box's `vertical` ones). Asked about, as for one standing square: what is on
the face, or on its own sides, within the rounding.

### Round a side, and on a ball's surface or a cone's side

An item round a side (place.md, "Round a side"; a round-ended tab's end is
one over its half), on a ball's or a dome's
surface ("On a ball's surface") or on a cone's side ("On a cone's side")
has the edge sets it has upright, at the angle or the latitude it is
placed at: a boss's `top` rim, a post's `vertical` and `top` edges, each
rounded or chamfered as at the quarter turn below its angle, or at the
ball's pole, then moved with it. Its `joint`, where it meets the side, the
ball or the cone, and a hole's `top` edge there, its mouth, are curves on
the round surface, not in one plane: each is rounded or chamfered all
along it. The judge holds such a rounding to
the band round the curve, within four times its size of the surface, and
measures its size at places all along the curve: rounded, a ball touching
both faces there leaves its surface so far from the edge; bevelled, its
flat is so far, between the places its size along each face (a chord of a
curved one). A cut's sizes and where it is are
measured on its sides past that band (a keyway's, a pocket's or a hole's
side at most `u` across its axis is past it `R − √((R − 4s)² − u²)` in
from its mouth round a rod's side or on a ball, `4s` out of a bore); where
less than half a millimetre of them lies past it, they are told from the
part with them a little more or less. A pocket's
`bottom` edge round a side is round its flat floor, as on a face. A cut's
rim round a rod's side from outside is rounded no more than its wall is
high where it is lowest, where it faces round the rod: its depth less how
far the side falls away under its mouth's edges (V2-stage4b-0c.md 3.5,
revision 28, step 4's fifty-first part). On a ball's surface so too, every
way round: bevelled no more than its depth less how far the ball falls
away under its outline's farthest reach `w` from its point. A rounding
there touches the wall further down than its radius `r`, its own ball
touching the ball's surface as it falls away: it is at most
`(R² − w² − (R − d)²) / (2 (R + w))`, its own ball above the floor `d`
deep (its seventy-first part). On a cone's side, bevelled or rounded no
more than its depth less how far the side falls away round it, under its
reach round it, where the cone is narrowest under it.

What stands there has its foot carried into what it stands on, following
its curve: it has no base, nor edges round one (V2-stage4b-0c.md 3.5,
revision 28, step 4's thirty-third part). Its `bottom` edges are asked
about, as a body's standing wholly on a face are (its joint is meant; an
extrusion's or a revolution's are said: it has no joint to round yet); an
edge set that holds them too (a cylinder's or a cone's `both`, a block's
`all`, a tube's `outer` or `bore`) rounds the rest, as on a face. Where
its foot's side meets its own at a crease (a cone's base, its side
tapering on from there), a rounding of its joint runs up the foot's side
no further than it is high at the least, less 0.05 mm (cone.md); bigger,
it would run over the crease onto its own side, and waits, for now.

### `joint`

The inside corner where the item meets the item named in `where_meets`. One
of the two must stand on the other. The joint runs all round the line where
the standing item's sides meet the face it stands on. Where the standing
item hangs over the face's edge, the corner is under the overhang, between
the overhang's underside and the host's side: a plate's, or round a round
face's edge (a rod's end's rim, a tube's bore) the rod's side or the bore
(a box hanging over a rod's end's rim: V2-stage4b-0c.md 3.5, revision 28,
step 4's fifty-seventh part). What is round (a rod, a cone, a tube) hanging
over its face's edge, or anything over a cone's end's rim (the side below
slanting), has a joint Forge doesn't round yet (UNABLE). Where a side of the standing
item is flush with an edge of the face, there is no corner along that side;
flush on every side, there is no joint to round, and the rounding can't be
made (a CAN'T). On a face that is no rectangle (a rod's end, a tube's, an
extrusion's), the rounding runs out over it by its size all round the foot,
a bevel's square at a box's corners, and may be no bigger than keeps on it
(a CAN'T; its seventy-eighth part: a tab on a rod's end, its corners nearer
the rim than its sides). A round foot that touches the face's edge at a
point has no face past it there: none is made (a CAN'T). Where something cut into the face, or standing on it,
runs under the standing item's foot, the joint isn't whole there to
round: you are asked to stand them apart or leave the joint (V2-stage4b-0c.md
3.5, revision 28, step 4's forty-ninth part); within the rounding's size
of the foot, it would be run into: you are asked, further apart or a
smaller rounding. So too a cut made into another face coming out on this
one there (a hole right through: its fifty-third part), and round a side,
the side unrolled flat, as a cut's rim round it is (its fifty-fourth
part). Copies of a box (a block's, a post's) overlapping side by side on
one face, a side of each on one line with the other's and running on into
it out from under any other copy, have one edge there, past the stretch
each copy's joint means: Forge doesn't round such a joint yet (UNABLE; its
fifty-sixth part); copies whose sides only cross, or round feet, keep
their own. Copies apart whose joint's roundings meet between them, each
running out round its foot by its size (a bevel's mitred at a box's
corners, out its size's diagonal there), run into each other, as a cut's
copies' rims rounded within twice its size do: you are asked, further
apart or a smaller rounding (its fifty-eighth part: four posts round a
ball's pole, their corners 0.34 mm apart, bevelled 0.5 mm).

## Edges by a rule

Schema 1.18. A rounding or a chamfer may name its edges by a rule instead of
an item's edge set: every edge of the part that turns one way, narrowed by
what is said of it. It is asked of the part **as it is when the rounding is
made**: after everything but the roundings, chamfers and threads listed after
it, and what is said to be made after any of these (frame.md, "The order").

- `every`: `outside` (every outside edge: "sharp edges", "corners"),
  `inside`, or `any`. Where the part's surface runs on smoothly there is no
  edge; nor where two faces fold flat against each other (under what stands
  on the line a round starts from).
- `of`: an item, or several: a face either side of the edge is one of
  theirs. A face is the item's that **made** it: a hole's wall the hole's,
  the face it is cut into its body's, a round the rounding's. A hollow's
  faces are the shell's and its body's both; and where one item's face lies
  flush with another's and runs on into it, the two are one face, made by both
  (a tab's top level with its plate's). It is as the part is made that counts:
  a cut's floor that comes out just at the foot of what stands beyond is the
  cut's alone, and what stands over a hole's mouth keeps its own foot there.
  Where a rounding ends flush with a face, that face goes on: a rounding's own
  is its round, or its bevel.
- `between`: two items, one face made by each ("the edge between the boss and
  the plate"); the same item twice, both faces its own.
- `round`: a face, by its item and its name: it is an edge of that face, on
  every copy of the item. Any face the item's page names, whether or not
  anything can be placed on it: the side of an extrusion or a revolution (all
  of it but its flat ends), the rim an open end leaves, a foot where it hangs
  over what it stands on. A foot carried down into a round side or a ball is
  its side's (a dome's, its surface's), but for the end inside. With `loop`,
  `outer`: the edges round the outside of a flat face; `inner`: those round
  what is cut into it, or stands on it. Each loop of edges goes round one
  piece of what isn't the face: a boss that touches the face's edge at a point
  still stands on it, and its foot is `inner`.
- `along`: `x`, `y` or `z`, the part's as drafted: a straight edge that runs
  so.
- `but_not`: an item, or several: no face beside the edge is one of theirs.
- `as_of`: an item (schema 1.19): the rest is asked of the part as it stood
  once that item was made, what was made since left out (sizes.md, "As of an
  item"); every item the rule names was made by then. What it comes to is
  every edge of the part **as it is now** that runs, all its length, along
  one the rest came to then, turning the same way: "every outside edge of the
  plate as it stood before its holes" is none of the holes' rims, and what is
  left of an edge a slot has since cut through is each piece of it. An edge
  that has gone since, or turns in now where something stands along it, isn't
  one.

An edge meets the rule where all of these hold. Letters' own edges, and a
thread's, never do; and an edge a thread's groove runs out over is known only
within limits, so a rounding by a rule that takes it is listed before the
thread (else UNABLE).

- **Smoothly on.** A ball rolled along an edge rolls on where the edge runs
  on smoothly into another. So an edge that runs on smoothly from one the rule
  comes to is the rounding's too: round a corner an earlier fillet rounded,
  into the edge beyond.
- **What it comes to is shown.** Forge finds the edges on the part it builds
  before the rounding, and writes them beside the rule (`found`), each by its
  two faces and where it runs. You confirm those. The judge asks the rule
  again, of the spec's own shape, and holds what you confirmed to it: none
  missing, none more. A rule that comes to no edge, you are asked about.
- **Each edge as one named.** Outside edges lose what the round or the bevel
  takes, inside ones are filled, as anywhere on this page; where one rounding
  does both, how the two blend at a corner is known only within limits, as
  where any roundings meet.
- Straight edges, and edges round a circle whose two faces are both turned
  about its axis. Any other (where a hole crosses a rod's side, a mitre two
  rounds meet in) Forge doesn't round by a rule yet (UNABLE), and the
  rounding with it: leave its items out with `but_not`.

## Edges named one by one

Schema 1.17. `which` may be a list of an item's edges instead of an edge
set's name.

### By two faces

For a box-like item (a block, a post, a rib, a square-ended tab), each is
the two faces of the item it lies between, written together: `["+x+z"]`, the
edge between its +x and +z faces; `["-x+y", "-x-y"]`, the two upright
corners at its -x end. The faces are the item's own, as `on` names them (a
turned or leaning item's as it stands upright and unturned). A round-ended
tab's sides run on smoothly round its end, all of them one rim, which its
sets name; that of one broad face alone Forge doesn't round yet (UNABLE).

- Such an edge is one of a set's: the whole line its two faces meet in, every
  piece of it a cut leaves, on every copy of the item. Two faces opposite one
  another have none between them; what stands on a face has none at its foot
  but its `joint`.
- **Smoothly on.** A ball rolled along an edge rolls on where the edge runs on
  smoothly into another. So at an edge's end, where an earlier fillet has
  rounded one of the two other edges of the corner there, the edge runs on
  round that corner into the third, and a rounding of the one is a rounding of
  both, each corner's quarter circle between them with it. Naming one of them
  alone, you are asked: the other too, or neither. A corner an earlier bevel
  cut is a corner still: an edge ends at the bevel, and the bevel's own edge
  there is rounded only where the edges either side of it both are. Where two
  of a corner's edges are rounded already, the third ends at them.
- **How big.** Along each of its two faces a rounding takes as much as its
  size, so it is no bigger than the face is wide across from the edge, or
  than half of that where the edge across is rounded with it, or than what
  another rounding of that edge leaves; and no bigger than a round corner it
  runs round. (It is what each set's own limit is: a block's `vertical` edges,
  half its narrower side.) As big as fits, two edges either side of a face
  that goes make its end round, and are made; else you are asked for less.

### By a corner of an outline

An extrusion's edges along its axis are each the line from a corner of its
outline, and are named by it, the point as the profile gives it: `[[5, 5]]`,
the inside corner of an L 5 mm thick; `[[0, 0], [40, 0]]`, two of its outside
ones. A corner is a point where two segments meet at an angle: where one runs
on smoothly into the next there is no edge, nor anywhere between (you are told
where the outline's corners are). One that turns outward is an outside edge
and one that turns inward an inside one, rounded in one list as in the
extrusion's `vertical` edges. A rounding of an end's edges made after it runs
round each corner as it was left, rounded, bevelled or sharp. It is as big as
leaves some of each side beside it, with what other roundings take of them.
