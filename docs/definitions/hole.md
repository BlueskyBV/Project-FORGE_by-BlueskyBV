# hole

Status: **draft, for your approval.**

A round hole: a cut.

## The shape

A cylinder of the hole's diameter, its axis through the point `place` puts
it at, at right angles to the face; it goes in from the face, against the
face's outward direction, to its depth. It takes away every point of the
part inside it. A blind hole has a flat bottom.

- On a flat face, its depth is measured from the face.
- On a round side, its axis runs along the radius through its point
  ([place.md](place.md)), and its depth is measured along its axis from that
  point, where the axis meets the side's surface.
  - **Where it starts:** it takes away everything on its axis's open side:
    from outside a rod or tube (starting from the plane that touches the side
    at its point), or from the side's axis inside a bore or a hollow. So its
    mouth follows the curve.
  - **Blind:** its flat bottom is its depth in from its point. It must fit in
    the least material under its mouth: across a solid rod, the far side
    comes first at the hole's edge, radius + √(radius² − (hole's radius)²)
    from its point.
  - **Through a solid rod:** in, across the axis, and out of the far side all
    across its mouth.
  - **Through a tube's wall, or a hollowed cylinder's, from outside:** until
    it is in the bore all across its mouth, √(bore radius² − hole radius²)
    from the axis. A hole as wide as the bore is asked about: one wall, or
    both? Into a hollowed cylinder, it comes out into the hollow only
    between the hollow's ends: one reaching past them, beside an end's
    wall, is asked about too.
  - **Out through a wall from inside:** until it is out of the outside all
    across its mouth.
  - **From inside, through the next face, through everything or up to a
    face** ([sizes.md](sizes.md)): out of the wall's outside all across its
    mouth, as one through the wall is; on through what is beyond it, as far
    as all that is made before it reaches; to the plane of a face square to
    it, held as a blind hole is, in the wall under its mouth, which is least
    at its rim across the bore's axis.
  - A counterbore's or countersink's depth is measured the same way, from
    the hole's point, and a countersink's diameter is its diameter in the
    plane that touches the side there.
  - Inside a bore or a hollow, its counterbore and countersink start at the
    side's axis too, as the hole does: a counterbore is its cylinder from
    there; a countersink is a cylinder of its diameter from there to the
    plane that touches the side at the hole's point, and its cone from that
    plane in. So no lip of the wall is left in front of either. Not yet a
    countersink: its cylinder and cone meet in that plane along a circle
    the side touches at either end of the line along it there, which isn't
    made (UNABLE for now: V2-stage4b-0c.md 3.5, revision 28, step 4's
    sixty-sixth part).

## Fields

### `on`

The face it is cut into ([frame.md](frame.md)).

### `place`

Where on the face ([place.md](place.md)).

### `diameter`

The hole's diameter: a size, or a standard fit ([sizes.md](sizes.md)):
`clearance` for a bolt, `tapped` for a thread (the tap drill), or a
`bearing_seat`.

### `depth`

How deep it goes, from the face: a size, or `through` (through the material
under the face, coming out of the far side all across its mouth,
[frame.md](frame.md)). A blind hole as deep as the material under it is a
hole through. Schema 1.7: also `through_all` (through everything made
before it, cavities and all) or `up_to` a face of an item made before it,
with an offset ([sizes.md](sizes.md)), on a flat face; schema 1.8,
`through_next` (on until it first comes out all across its mouth, as the
preview finds).

### `counterbore`

A wider recess at the hole's mouth: a cylinder of the counterbore's
`diameter`, on the hole's axis, from the face to the counterbore's `depth`,
with a flat bottom. Its diameter is more than the hole's, and its depth less
than the hole's: a blind hole's by 0.1 mm at least (less leaves a sliver of
its wall, and you are asked).

### `countersink`

A cone-shaped recess at the hole's mouth, on the hole's axis: its
`diameter` at the face, narrowing in at its `angle` (the angle across the
cone's point, 90 degrees for most screws) until it meets the hole's diameter.
So it is (countersink diameter - hole diameter) / 2 / tan(angle / 2) deep,
less than a blind hole by 0.1 mm at least (as a counterbore).
A hole has a counterbore or a countersink, not both, for now. Either is at
least 0.01 mm wider than its hole all round: less is asked about (nothing
makes it, and nothing measures it).

### `tilt`

How far it leans from square to its flat face, towards `tilt_towards`
([place.md](place.md), "Leaning on the face"): more than 0, and at most 75
degrees for now; its `depth` is then along its lean. Schema 1.3.

### `tilt_towards`

Which way it leans: one of its face's two axes, + or -.

- `+u`, `-u`: towards the face's first axis, + or - (schema 1.4).
- `+v`, `-v`: towards the face's second axis, + or - (schema 1.4).
- `+x`, `-x`: towards +X or -X.
- `+y`, `-y`: towards +Y or -Y.
- `+z`, `-z`: towards +Z or -Z.

Only the face's two axes are ways it may lean (on a `+z` face, `x` or `y`).

### `count`

How many holes there are in the whole part ([place.md](place.md)).

### `second`

How far it goes on out of its face (schema 1.15; frame.md, "Out of its
face"), cut square to a flat face: a size, from its mouth back along its
way in, through what stands over its mouth, made before it (a hole through
a plate and the boss standing on it, cut from the plate's face);
`{"through_all": true, "from": ...}`, out through everything in front of
its face; or `{"symmetric": true, "from": ...}`, its depth half each way
from the face (a blind hole's only). It must come out of what stands over
its mouth all across it, or it is asked about; with nothing over its mouth
it changes nothing, and is asked about too. Not yet: leaning, with a counterbore or a countersink, or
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

None: nothing stands on or is cut into a hole.

## Edges

- `top`: the rim of its mouth, where it meets the face; with a counterbore or
  a countersink, the rim of that, at the face. Rounded or bevelled no more
  than its wall is high: a counterbored hole's, no more than its counterbore
  is deep; a countersunk one's, a bevel no wider than the countersink's cone's
  slant from its mouth to the bore, and a rounding set back no further along
  it, `r tan(b / 2)` for a cone `b` off the face (V2-stage4b-0c.md 3.5,
  revision 28, step 4's seventy-third part).

## Checked as

Exact.
