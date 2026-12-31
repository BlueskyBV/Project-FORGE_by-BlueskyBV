# post

Status: **draft, for your approval.**

A square or rectangular post standing on a face: a standing feature.

## The shape

A box standing on the face where `place` puts it: its base is centred
there, `length` along the face's first axis and `width` along its second,
and it rises `height` out of the face along the face's outward direction. It
is joined to the face over its base, and must lie wholly on the face.

On a round side its length runs round the side and its width along the
side's axis ([place.md](place.md)), `height` from its point, and its foot
follows the curve with no gap under it. Formally, with `u` its direction, `w` its point and the side's axis the line
`A`: every point whose position across `u` lies in its cross-section, that is
no more than `height` beyond `w` along `u` (`(p − w)·u ≤ height`), and that lies
on the open side of the side's round surface: on an outside, further than the
side's radius from `A` and on the side of the plane through `A` at right
angles to `u` that `u` points to; inside a bore or a hollow, nearer `A` than
the side's radius. Its
cross-section is its `length` by `width` rectangle.

## Fields

### `on`

The face it stands on ([frame.md](frame.md)).

### `place`

Where on the face ([place.md](place.md)).

### `length`

Its size along the face's first axis.

### `width`

Its size along the face's second axis.

### `height`

How far it rises out of the face.

### `tilt`

How far it leans from square to its flat face, towards `tilt_towards`
([place.md](place.md), "Leaning on the face"): more than 0, and at most 75
degrees for now; its `height` is then along its lean. Schema 1.3.

### `tilt_towards`

Which way it leans: one of its face's two axes, + or - (turned with it,
so it leans along its own length or width).

- `+u`, `-u`: towards the face's first axis, + or - (schema 1.4).
- `+v`, `-v`: towards the face's second axis, + or - (schema 1.4).
- `+x`, `-x`: towards +X or -X.
- `+y`, `-y`: towards +Y or -Y.
- `+z`, `-z`: towards +Z or -Z.

Only the face's two axes are ways it may lean (on a `+z` face, `x` or `y`).

### `count`

How many posts there are in the whole part ([place.md](place.md)).

### `second`

How far it goes on behind its foot, standing square to a flat face
(schema 1.14; frame.md, "Through what it stands on"): a size, along its
axis into the face and through what is under it, its section going on as it is in front; or
`{"symmetric": true, "from": ...}`, its height half each way from the
face. What it goes through is made before it. Only its far face
takes anything, for now: its sides and its far end behind take nothing yet
(they run on through what is there), nor is it rounded, chamfered,
threaded or hollowed. Gone on behind its foot wholly within material the
same under all of it, it changes nothing, and Forge asks.

### `start`

Where its foot is, off the flat face it stands square to (schema 1.16;
frame.md, "Where it starts"): `{"offset": size}`, signed, along the face's
outward normal (+ out of the face, - into it). Its height or length is
measured from there, and its `second` behind it. Out of the face, it must
reach back to it by its `second`, or it meets nothing and can't be made;
sunk into it, it rises out of it by what is left, and where all it goes on
into the face is within material the same under all its foot, it changes
nothing, and Forge asks. Not at its own place (its point is where it
starts), nor the first body; not yet leaning, turned in its face or
hollowed, and it isn't rounded, chamfered or threaded.

## Faces

- `+x`, `-x`, `+y`, `-y`, `+z`, `-z`: its flat faces, by the direction each
  faces, except the one it is joined by.

## Edges

- `vertical`: the four edges that run out of the face it stands on.
- `top`: the four edges round its top.
- `joint`: the inside corner round its base, where it meets the face (see
  [edges.md](edges.md)).

A list of edges names single ones, each by the two faces it lies between
(`["+x+z"]`; schema 1.17; [edges.md](edges.md), "Edges named one by one").
Its foot has none: they are its `joint`.

## Checked as

Exact.
