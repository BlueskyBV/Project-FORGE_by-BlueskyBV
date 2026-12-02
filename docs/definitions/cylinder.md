# cylinder

Status: **draft, for your approval.**

A solid round rod, disc or puck: a body.

## The shape

Every point within `diameter`/2 of its axis, between its -end and its +end,
`length` apart along the axis.

- As the first body: its axis is the frame axis `axis` names (Z when the
  spec doesn't say, an assumption); its -end is centred on the origin, and it
  runs from 0 to +`length` along that axis.
- Standing on a face: its -end is centred where `place` puts it, and it runs
  out of the face along the face's outward direction. It may overhang the
  face, but must meet it (not a pocket's floor or a hollow's inside:
  frame.md).
- Round a round side, on a ball's or a dome's surface, or on a cone's
  side (V2-stage4b-0c.md 3.5, revision 28, step 4's thirtieth part): it
  stands as a boss there does ([place.md](place.md), "Round a side", "On a
  ball's surface", "On a cone's side"), its axis out along the radius (an
  `axis` given is that one), placed so and moved; its foot is carried into
  what it stands on and follows its curve, with no gap under it. Its `+end`
  and its round side from its point out take things as a boss's there do.
  It isn't hollowed there, nor leaned, nor given a second direction or a
  start, for now.

## Fields

### `diameter`

Its outside diameter.

### `length`

Its length along its axis, from its -end to its +end.

### `axis`

The frame axis it runs along, as the first body. A cylinder standing on a
face runs out of the face, and gives no axis (or the one the face's
direction already fixes).

- `x`: along X.
- `y`: along Y.
- `z`: along Z, upright.

### `on`

The face of an earlier item it stands on: a body's, or a feature's (a boss's top, a pocket's floor). The first body has none.

### `place`

Where on that face it stands ([place.md](place.md)). The first body has
none.

### `tilt`

How far it leans from square to the flat face it stands on, towards
`tilt_towards` ([place.md](place.md), "Leaning on the face"): more than 0,
and at most 75 degrees for now; its `length` is then along its lean. Schema
1.5.

### `tilt_towards`

Which way it leans: one of its face's two axes, + or -.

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
`{"symmetric": true, "from": ...}`, its length half each way from the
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

- `+end`: its flat end at the far end of its axis, a disc.
- `-end`: its flat end where it starts, a disc. Standing on a face, it is
  joined by this end, which can't be used.
- `side`: its round side.
- `inner +end`, `inner -end`, `inner side`: only when a shell hollows it:
  the inside faces of its +end wall, its -end wall (facing into the hollow
  along the axis) and its side wall (facing the axis). An end the shell
  leaves open has no inner face, and is its rim: a ring round the hollow's
  mouth, the wall under it (shell.md, "The rim").

## Edges

- `top`: the rim of its +end.
- `bottom`: the rim of its -end, as an outside edge (see the block's
  `bottom`: standing on a face, the corner there is its `joint`).
- `both`: the rims of both ends.
- `joint`: see [edges.md](edges.md).

## Checked as

Exact.
