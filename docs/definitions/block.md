# block

Status: **draft, for your approval.**

A rectangular block, plate or bar: a body.

## The shape

A box: every point within `length`/2 of its centre along its first axis,
within `width`/2 along its second, and between its base and `height` above
it along its up direction.

- As the first body: its first axis is x, its second y, and up is +z. Its
  bottom face is centred on the origin.
- Standing on a face: its base is centred where `place` puts it on that
  face, its first and second axes are the face's, and up is the face's
  outward direction. It may overhang the face, but must meet it (not a
  pocket's floor or a hollow's inside: frame.md).
- Round a round side, on a ball's or a dome's surface, or on a cone's
  side (V2-stage4b-0c.md 3.5, revision 28, step 4's thirtieth part): it
  stands as a post there does ([place.md](place.md), "Round a side", "On a
  ball's surface", "On a cone's side"): out along the radius at an `angle`
  round the side, by a `latitude` and an `angle` round the ball's pole, or
  by a position along the cone's axis and an `angle` round it, or a circle
  of them; placed as at the frame axis at or below its angle (as at the
  ball's pole), then moved. Its `length` runs round the side (the pole, the
  cone) and its `width` along the side's axis (the meridian, up the slope);
  its foot is carried into what it stands on and follows its curve, with no
  gap under it. Its far face and its sides from its point out take things
  as a post's there do. It isn't hollowed there, nor leaned, nor given a
  second direction or a start, for now.

## Fields

### `length`

Its size along its first axis: along x as the first body, along the face's
first axis when it stands on a face.

### `width`

Its size along its second axis.

### `height`

Its size along its up direction: up from the origin, or out of the face it
stands on.

### `on`

The face of an earlier item it stands on: a body's, or a feature's (a boss's top, a pocket's floor). The first body has none.

### `place`

Where on that face it stands ([place.md](place.md)). The
first body has none.

### `tilt`

How far it leans from square to the flat face it stands on, towards
`tilt_towards` ([place.md](place.md), "Leaning on the face"): more than 0,
and at most 75 degrees for now; its `height` is then along its lean. Schema
1.5.

### `tilt_towards`

Which way it leans: one of its face's two axes, + or - (turned with it, so it leans along its own length or width).

- `+u`, `-u`: towards the face's first axis, + or - (schema 1.4).
- `+v`, `-v`: towards the face's second axis, + or - (schema 1.4).
- `+x`, `-x`: towards +X or -X.
- `+y`, `-y`: towards +Y or -Y.
- `+z`, `-z`: towards +Z or -Z.

### `at`

A body other than the first, standing on no face: where its own origin
goes, the point the first body sits on at the origin, in the part as
drafted (frame.md, "A body at its own place"; schema 1.13). It is made as
the first body is, turned by its own `orientation` about that point, moved
there and fused with what is made before it, which it must meet.

### `second`

How far it goes on behind its foot, standing square to a flat face
(schema 1.14; frame.md, "Through what it stands on"): a size, along its
axis into the face and through what is under it, its section going on as it is in front; or
`{"symmetric": true, "from": ...}`, its height half each way from the
face; at its own place, from its point, along its own axis (the size form there is a fault: move its point). What it goes through is made before it. Only its far face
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

### `orientation`

The first body's: the whole part, drafted as it stands before it is
turned, then turned about the part's axes through the origin (frame.md,
"The part turned"; schema 1.12). A body at its own place's: that body
alone, turned so about its own origin before it is moved there (schema
1.13). Standing on a face, a body turns and leans there instead.

## Faces

- `+x`, `-x`, `+y`, `-y`, `+z`, `-z`: its six flat faces, by the direction
  each faces. The one it is joined by, standing on a face, can't be used.
- `inner +x`, `inner -x`, `inner +y`, `inner -y`, `inner +z`, `inner -z`:
  only when a shell hollows it: the inside face of each wall, facing into
  the hollow. `inner -z` is the inside of its -z wall, a tray's floor,
  facing up. A wall the shell leaves open has no inner face; the face is
  its rim, a frame round the hollow's mouth, or what of one is left beside
  other open faces, with the walls under it (shell.md, "The rim").

## Edges

- `vertical`: the four edges that run along its up direction.
- `top`: the four edges round the face it rises to.
- `bottom`: the four edges round its base, as outside edges. Where a block
  stands on a face its base is joined to the face, and the corner there is
  its `joint`; only where it overhangs the face does its base have outside
  edges.
- `all`: all twelve.
- `joint`: see [edges.md](edges.md).

A list of edges names single ones, each by the two faces it lies between
(`["+x+z"]`; schema 1.17; [edges.md](edges.md), "Edges named one by one").

## Checked as

Exact.
