# slot

Status: **draft, for your approval.**

An elongated cut, with round or square ends.

## The shape

Its outline on the face is centred where `place` puts it: `length` long
along `along`, `width` wide across it.

- With round ends: a stadium, two half-circles of diameter `width` joined by
  straight sides; the ends' outermost points are `length` apart. A slot as
  long as it is wide is a circle.
- With square ends: a rectangle `length` by `width`.

The outline goes in from the face, at right angles to it, to its depth, with
a flat bottom, and takes away every point of the part inside it.

## Round a side

A slot is also cut into a rod's, a boss's or a tube's round side from
outside, as a keyway: it runs `along` the side's axis, and its outline lies
in the plane that touches the side along the line through its point (`place`
puts that point, by its position along the axis and its `angle` round it, as
it does a hole's: [place.md](place.md), "Round a side"): `width` round the
side, `length` along it. It goes in square to that plane, towards the axis,
to its `depth` from that plane, with a flat bottom, and takes away every
point of the part inside it: its walls run down from where they leave the
side to its floor. A keyway is so deep that the material under it is the
least under its outline: into a solid rod, the far side comes first along
its long edges, `R + √(R² − (width/2)²)` in; into a tube's wall, the bore.
`through`, it goes on until it is out of the part all across its outline:
a tube's wall until it is in the bore all across (`R − √(r² − (width/2)²)`,
`r` the bore's radius), a solid rod right across it, out of its far side
(a slotted rod). One `through` a tube's wall as wide as its bore, or
wider, would open its far wall too: Forge asks whether through one wall
only or right across through both. Copies go round the side in a circle, as
holes do.

Its depth may be found where it is, each copy from its own point, as a
hole's round a side is (V2-stage4b-0c.md 3.5, revision 28, step 4):
`through_next`, until it is out of the part all across its outline for the
first time, as the shape says (into a tube's bore until it is in it all
across; across a solid rod and out of its far side; one as wide as the bore
on out of the far wall, which isn't asked), the preview finding how deep
that is on what is made before it; `through_all`, on through all that is
made before it behind its mouth, and past it; `up_to` a flat face square to
it (parallel to the plane its outline is on), its floor in that face's
plane less the offset, held to the material under it as a blind one is.
Round the side of what stands on a turned or leaning item's face, it is cut
as on that item upright, then moved with it.

A keyway is also cut out of a tube's bore, or a hollowed cylinder's
hollow, from inside (an inside keyway, a hub's keyseat: revision 28, step
4): its outline on the plane touching the bore along the line through its
point, out square to that plane, away from the axis, from the bore's air,
its depth from the bore's surface there; no deeper than the least of the
wall under it, at its long edges (`√(R² − (width/2)²) − r`, `R` the
outside's radius, `r` the bore's); `through`, out through the wall.

A slot may also run **round the side** (revision 28, step 4): `along` an
axis square to the side's (either), its outline on the same plane, its
`length` round the side and its `width` along the side's axis, as a
rectangular pocket's there is, its ends round or square at its ends round
the side. It is cut as a keyway is, to a depth, `through` (across a solid
rod; out of a tube's wall until it is in the bore all across, `R −
√(r² − (length/2)²)`), through the next face, through everything or up to
a face, its copies in a circle; its depth's least under it at its ends
round the side.

From outside, a slot's walls facing round the side start where the side
falls away under its edges round it, `R − √(R² − h²)` in (`h` half its
size round the side): a slot no deeper than that would have them in the
air, a flat narrower round the side than it says, and Forge asks.

A keyway, or a slot running round it, is also cut into a round-ended tab's
end (its half side: place.md, "On a round-ended tab's end"; revision 28,
step 4), as into a rod's side, all of it on its half: its depth no more
than the tab holds under its edges' lines, through the half-disc and the
tab's straight part behind it; right through, out of the tab's far flat
side all across, as a hole there goes (not down the tab, near its tip).

Its `top` edge, where its walls and ends meet the side, is rounded or
chamfered as any edge is.

## On a ball's surface

A slot is also cut into a ball's or a dome's surface (V2-stage4b-0c.md
3.5, revision 28, step 4's twenty-seventh part), as a pocket there is
(pocket.md, "On a ball's surface"): placed by a `latitude` and an `angle`
round the ball's pole, or a circle of them round it; its outline on the
plane that touches the ball at its point, centred there, `length` long
and `width` wide, its ends round or square. `along` names the way it runs
as round a side: the ball's pole's axis (the axis of the way it stands, z
for a ball standing up), along its meridian, towards its pole; either
other axis, round the pole (east at its point). It is placed as at the
ball's pole, then turned about the ball's centre down to its latitude and
round to its angle; it goes in square to that plane, along the ball's
radius, to its `depth` from its point, with a flat floor. Its depth must
fit in the material under it, the least under its outline, `ρ` the
farthest it reaches from its point (half its length, with round ends; to
a corner, `√((length/2)² + (width/2)²)`, with square ones); it must be
deeper than the ball falls away under that
reach, `R − √(R² − ρ²)`, or its floor would come out of the ball, which
is asked about. `through`, it goes as a hole `ρ` round there does: across
a free ball, out of a dome's flat face, on through what a dome or a ball
stands on, or into a hollowed one's hollow. Its floor takes nothing.

## On a cone's side

A slot is also cut into a cone's side (its twenty-seventh part too), as a
pocket there is (pocket.md, "On a cone's side"): by a position along the
cone's axis and an `angle` round it, or a circle of them; its outline on
the plane touching the side along its slope through its point. `along`:
the cone's axis, up its slope; either other axis, round the cone. Placed
as at the frame axis at or below its angle, cut in square to the plane
there, then leaned with the slope and turned round the axis; its depth
fits in the least material under it, deeper than the side falls away
under its edges round it, as a pocket's; `through`, as a hole as wide as
it reaches.

## Fields

### `on`

The face it is cut into ([frame.md](frame.md)).

### `place`

Where on the face ([place.md](place.md)).

### `width`

Its width across, from one long side to the other.

### `length`

Its overall length, from end to end, the round ends included. It can't be
less than the width.

### `along`

The axis of its face the slot runs along: one of the face's two axes, named by the
face's own (schema 1.4) or by the part's ([place.md](place.md), "Where on
the face").

- `u`: along the face's first axis.
- `v`: along the face's second axis.
- `x`: along X.
- `y`: along Y.
- `z`: along Z.

Round a side, on a ball's surface or a cone's side it names the axis of
the part it runs along: the side's, the ball's pole's or the cone's
axis, along it; either other, round it (u and v name a flat face's own
axes only).

### `ends`

- `round`: each end a half-circle of diameter `width`.
- `square`: square ends.

### `depth`

How deep it goes, from the face: a size, or `through` ([sizes.md](sizes.md)).
Schema 1.7: also `through_all` or `up_to` a face, with an offset
([sizes.md](sizes.md)); schema 1.8, `through_next`.

### `count`

How many slots there are in the whole part ([place.md](place.md)).

### `second`

How far it goes on out of its face (schema 1.15; frame.md, "Out of its
face"), cut square to a flat face: a size, from its mouth back along its
way in, through what stands over its mouth, made before it (a hole through
a plate and the boss standing on it, cut from the plate's face);
`{"through_all": true, "from": ...}`, out through everything in front of
its face; or `{"symmetric": true, "from": ...}`, its depth half each way
from the face (a blind slot's only). It must come out of what stands over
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

None: nothing stands on or is cut into a slot.

## Edges

- `top`: the rim of its mouth, where it meets the face.

## Checked as

Exact.
