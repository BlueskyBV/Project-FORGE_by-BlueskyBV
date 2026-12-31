# pocket

Status: **draft, for your approval.**

A recess: a rectangular, round or hexagonal cut, or one of any outline, with
a flat floor.

## The shape

Its outline on the face is centred where `place` puts it:

- a rectangle, `length` along the face's first axis and `width` along its
  second, its four corners rounded to `corner_radius` (seen from above the
  face) when it has one;
- or a circle of `diameter`;
- or (schema 1.9) a regular hexagon `across_flats` between each two
  opposite sides (a nut trap: the nut's spanner size), two of its corners on
  the face's first axis, `across_flats / √3` from its centre, its other
  four at 60° steps round it (two of its sides run along the face's first
  axis, `across_flats / 2` from its centre either way along its second);
- or (schema 1.9) its own `profile`: a closed outline of lines and arcs, as
  an extrusion's is ([extrusion.md](extrusion.md)), its two coordinates
  along the face's axes from the point `place` puts it at (its point
  `(0, 0)`), which may lie off it (a D-shaped hole for a shaft's flat, a
  window of any outline).

The outline goes in from the face, at right angles to it, to its depth, and
takes away every point of the part inside it. A blind pocket's floor is flat
and parallel to the face.

## Over a hole

A pocket's outline lies on its face. In the end of a tube, on the rim round
a hollow's mouth ([shell.md](shell.md), "The rim"), or on another pocket's
floor round a hole, it may instead cover all of the hole in the middle (a
counterbore, a rebate a lid sits in): then the hole runs on down through
the pocket's floor, which is a ring or a frame round it, and takes what a
face takes, as a rim does. The hole there is the one in the face the pocket
is cut into, straight down (where a hollow narrows under its mouth, the
lip that leaves inside that takes nothing). Deeper than the hollow, the
floor is whole. Where the hole widens under its mouth (the narrow end of a
hollow cone), the material under the pocket's edge gives out at once: it is
asked about, as one that goes through is. One that covers only part of the
hole, or lies in it, is asked about.

## Round a side

A rectangular or round pocket is also cut into a rod's, a boss's or a
tube's round side from outside (V2-stage4b-0c.md 3.5, revision 28, step 4),
as a keyway is ([slot.md](slot.md), "Round a side"): `place` puts its point
by its position along the side's axis and its `angle` round it, and its
outline lies in the plane that touches the side along the line through that
point, centred there: `length` round the side and `width` along its axis,
its corners rounded to `corner_radius`; or a circle of `diameter`. It goes
in square to that plane, towards the axis, to its `depth` from that plane,
with a flat floor, and takes away every point of the part inside it: its
walls run down from where they leave the side to its floor. Its depth must
fit in the material under it, the least under its outline (into a solid
rod, the far side comes first at its edges farthest round it,
`R + √(R² − (length/2)²)` in; into a tube's wall, the bore at its middle);
`through` it goes on until it is out of the part all across its outline (a
window in a tube's wall; through a solid rod, out of its far side), and
`through_next`, `through_all` and `up_to` a flat face square to it are as a
keyway's. Copies go round the side in a circle, or along it in a row, as
holes do. Round the side of what stands on a turned or leaning item's
face, it is cut as on that item upright, then moved with it.

It is also cut out of a tube's bore, or a hollowed cylinder's hollow, from
inside, as a keyway is (slot.md, "Round a side"). From outside, one no
deeper than the side falls away under its edges round it is asked about,
as a keyway is: its walls facing round the side would be in the air.

It is cut into a round-ended tab's end so too, as a keyway is there
(slot.md, "Round a side").

A hexagonal pocket, or one of its own outline, goes round a side so too
(revision 28, step 4): its outline on that plane, its first axis round the
side the way the side's frame goes round at its point (the side's axis
across its way out: place.md, "On a round side"), its second along the
side's axis; a hexagon's two corners round the side. Its depth's least
under it is at its outline's farthest reach round the side.

Its floor round a side is a face of its own, `bottom` (revision 28, step 4):
flat, its `depth` in from that plane, named as with its point at the side's
frame's first axis's angle (out of a bore, half a turn round), where its
first axis round the side is a frame axis's way, then turned with the side
about its axis to its own angle, as a turned item's faces are (place.md, "A
turned item's faces": what goes on it is placed along its own `u`, round
the side, and `v`, along its axis). The material under a point of it is
read along the line through it square to it, through the side's section:
from a solid rod's floor `d` deep, `s` round the side from its point,
`R − d + √(R² − s²)`; over a tube's bore, or a hollowed cylinder's
hollow, `R − d − √(r² − s²)`, to the bore; out of a bore, `√(R² − s²) −
(r + d)`, to the outside. A hollowed cylinder is bored only along its
hollow; past it, its side is solid. Over a tube's bore and past it
round the side (wider round it than the bore), or over a hollowed
cylinder's hollow and past its end, each line under it is read as it is,
to the bore or across (revision 28, step 4's twenty-eighth part). A cut
into it fits in the least of that under its outline, and right through
goes as far as the most, where all of it is over the bore or all past
it; some of each, it would come out into the bore and go on through the
wall at once, and right through waits (give it a depth, or go through
the next face or through everything). Up to a face round the side of
what stands on a turned or leaning item's face, its floor takes things
too, as deep as from where it is moved to (revision 28, step 4's
forty-eighth part). What stands on it shares its names, as what stands
on any face does: a body round, a cylinder, a boss or a cone, standing on
the floor of one round a side along x (named round it first, where faces
facing its way are named along x first) has its far face named as that
floor is. Into a round-ended tab's end its floor takes things too
(revision 28, step 4's forty-ninth part): the material under a point of
it is read along the line through it square to it, across the tab's
section (the half-disc of its end and the strip as wide behind it, down
to its foot) to where the line leaves it, by the tab's flat sides or its
foot (what the tab stands on, past that, isn't counted: the least),
falling away round it; right through it goes as far as the most, where
every line of it comes out of the tab's sides, and where some would go
on down the tab through its foot it waits (give it a depth, or go
through the next face or through everything).

## On a ball's surface

A pocket is also cut into a ball's or a dome's surface (V2-stage4b-0c.md
3.5, revision 28, step 4's twenty-third part), placed as a hole there is
([place.md](place.md), "On a ball's surface"): by a `latitude` and an
`angle` round the ball's pole, or a circle of them round it. Its outline
lies on the plane that touches the ball at its point, centred there:
`length` round the pole (east at its point) and `width` along its
meridian, as a post's, its corners rounded to `corner_radius`; or a circle
of `diameter`; a hexagon's two corners, or its own outline's first axis,
round the pole. It is placed as at the ball's pole, then turned about the
ball's centre down to its latitude and round to its angle, as what is on a
turned item's face is moved. It goes in square to that plane, along the
ball's radius, to its `depth` from its point, with a flat floor, its walls
running down from where they leave the ball. Its depth must fit in the
material under it, the least under its outline (`ρ` the farthest it reaches
from its point): through a free ball, `R + √(R² − ρ²)`; through a dome, or
a ball seated in what it stands on, `R − ρ cot(latitude)` where that is
less; into a hollowed one, its wall, `t`. It must be deeper than the ball
falls away under its farthest reach, `R − √(R² − ρ²)`, or its floor would
come out of the ball there, which is asked about. `through` it goes as a
hole there of radius `ρ` does: across a free ball; out of a dome's flat
face, `R + ρ cot(latitude)`; on through what a dome or a ball stands on;
into a hollowed one's hollow, `R − √((R − t)² − ρ²)`.

Its floor there is a face of its own, `bottom`: flat, its `depth` in from
that plane, named as at the ball's pole, along the part's axes for its way
there as every face facing that way is (its length round the pole along the
second of them where they run so), and moved with it (what goes on it is
placed along its own `u` and `v`). The material under it is held as the
least under the plane along its axis over all its outline (as under the far
face of a boss standing there: place.md), less its depth; right through it
on its axis, a hole goes on through the ball as one from that plane does.

## On a cone's side

A pocket is also cut into a cone's side (V2-stage4b-0c.md 3.5, revision 28,
step 4's twenty-fourth part), placed as a boss or a post there is
([place.md](place.md), "On a cone's side"): by a position along the cone's
axis and an `angle` round it, or a circle of them round it; as at the frame
axis at or below its angle, on the plane square to the radius there, then
leaned with the side's slope and turned round the axis with it. Its outline
lies on the plane touching the side along its slope through its point:
`length` round the cone and `width` up its slope, its corners rounded to
`corner_radius`; or a circle of `diameter`; a hexagon's two corners, or its
own outline's first axis, round the cone. It goes in square to that plane,
along the side's normal, to its `depth` from its point, with a flat floor.
Its depth must fit in the least material under it (a cut as wide as its
outline reaches from its point, `ρ`: the cone is convex, so that is at its
rim); it must be deeper than the side falls away under its edges round it
(where the cone is narrowest under it, the side's curve round it, square to
its slope, `r / cos` of the half angle; up its slope the side is straight),
or its floor would come out of the cone there, which is asked about.
`through` it goes as a hole `ρ` round does: out of the cone's far side or a
free end, or on through the end it stands on and what that stands on.

Its floor there is a face of its own, `bottom`: flat, its `depth` in from
that plane, named as at the frame axis and moved with it. The material
under it is held as the least under that plane over all its outline, less
its depth; right through it on its axis, a hole goes on through the cone as
one from that plane does.

## Fields

### `on`

The face it is cut into ([frame.md](frame.md)).

### `place`

Where on the face ([place.md](place.md)).

### `shape`

- `rectangle`: a rectangle, `length` by `width`.
- `circle`: a circle of `diameter`.
- `hexagon`: a regular hexagon, `across_flats` (schema 1.9).
- `profile`: its own outline, `profile` (schema 1.9).

### `length`

A rectangular pocket's size along the face's first axis.

### `width`

A rectangular pocket's size along the face's second axis.

### `diameter`

A round pocket's diameter.

### `across_flats`

A hexagonal pocket's size between two opposite sides (its flats), the same
across each pair. Placed as any outline is ([place.md](place.md)): by its
centre, or by its edge, its farthest point along that axis (along the
face's first axis, a corner; along its second, a flat); turned in the face
by `place.turn` about its centre, as a rectangle is. A ring of them, a row
or a grid, as of any pocket.

### `profile`

A pocket's own outline (schema 1.9), written as an extrusion's is. Placed
as an extrusion standing on a face is ([place.md](place.md)): its point
`(0, 0)` where `place` puts it, centred by that point, measured to its edge
by the box round its outline; turned in the face by `place.turn` about that
point. Its edges are not rounded or bevelled yet.

### `corner_radius`

A rectangular pocket's corners, rounded to this radius seen from above the
face: its four sides that run into the face meet in quarter-circles. At most
half its length and half its width. None: square corners.

### `depth`

How deep it goes, from the face: a size, or `through` ([sizes.md](sizes.md)).
Schema 1.7: also `through_all` or `up_to` a face, with an offset
([sizes.md](sizes.md)): a pocket up to a face has its floor in that face's
plane, less the offset; schema 1.8, `through_next`.

### `count`

How many pockets there are in the whole part ([place.md](place.md)).

### `second`

How far it goes on out of its face (schema 1.15; frame.md, "Out of its
face"), cut square to a flat face: a size, from its mouth back along its
way in, through what stands over its mouth, made before it (a hole through
a plate and the boss standing on it, cut from the plate's face);
`{"through_all": true, "from": ...}`, out through everything in front of
its face; or `{"symmetric": true, "from": ...}`, its depth half each way
from the face (a blind pocket's only). It must come out of what stands over
its mouth all across it, or it is asked about; with nothing over its mouth
it changes nothing, and is asked about too. Not yet: leaning, or
through the next face; and its rim isn't rounded or chamfered.

### `start`

Where its mouth is, off the flat face it is cut square to (schema 1.16;
frame.md, "Where it starts"): `{"offset": size}`, signed, along the face's
outward normal (+ out of the face, - into it). Its depth is measured from
there: so much less of it goes into the face, and the stretch out of the
face is cut as a `second` is, through what stands over its mouth, made
before it (ending within one, it is closed there, and Forge asks). Through,
through everything or up to a face, it goes as far into the face as it
would from the face. Its mouth inside the material closes it, and a depth
no more than its offset doesn't reach the face: each is asked. Not yet:
leaning, with a counterbore or a countersink, or through the next face;
and its rim isn't rounded or chamfered.

## Faces

- `bottom`: its flat floor, facing out of the pocket the way the face it is
  cut into faces. A pocket that goes through, or as deep as the material, has
  none; nor, for now, does one that covers a ring's central opening, whose
  floor has the bore through it. Round a side, on a ball's surface and on
  a cone's side, it has one as those sections say.

## Edges

- `top`: the rim of its mouth, where it meets the face.
- `bottom`: the edge round its floor, an inside edge.

## Checked as

Exact. A hexagon's size across its flats is measured between each pair of
opposite sides, its place along the face's second axis from the middle of
its two sides there, and along its first from the middle of its two corners
there, each where its two sides meet. A pocket of its own outline: its
depth from the face round its mouth to its floor, or right through, open
round a point well within it; its outline, and where it is, held by face
accounting, as an extrusion's outline is. Round a side: its length
between its two walls facing round the side (or from one rounded end's
fitted axis to the other's), its width so along the side's axis, each
corner's radius, its depth from the side's fitted axis to its floor, and
its angle round the side from the middle of its walls, as a keyway's.
