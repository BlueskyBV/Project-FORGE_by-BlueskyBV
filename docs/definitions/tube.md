# tube

Status: **draft, for your approval.**

A hollow round tube, ring or bushing: a body.

## The shape

Every point between `inner_diameter`/2 and `outer_diameter`/2 from its axis,
between its -end and its +end, `length` apart along the axis. The bore goes
all the way through.

- As the first body: its axis is the frame axis `axis` names (Z when the
  spec doesn't say, an assumption); its -end is centred on the origin, and it
  runs from 0 to +`length` along that axis.
- Standing on a face: its -end is centred where `place` puts it, and it runs
  out of the face along the face's outward direction.
- Round a round side, on a ball's or a dome's surface, or on a cone's side
  (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-second part): it
  stands as a cylinder there does ([place.md](place.md), "Round a side",
  "On a ball's surface", "On a cone's side"), its axis out along the
  radius, its foot carried into what it stands on and following its curve,
  with no gap under its wall; its bore is open down to what it stands on,
  which shows there. Its `+end` (a ring) and its side from its point out
  take things as a cylinder's there do; its bore from its point out takes
  things as one standing on a face does, a cut out of it out through its
  wall into the air (V2-stage4b-0c.md 3.5, revision 28, step 4's
  forty-fifth part).

## Fields

### `outer_diameter`

Its outside diameter.

### `inner_diameter`

The diameter of its bore. It must be less than the outside diameter.

### `length`

Its length along its axis.

### `axis`

The frame axis it runs along, as the first body; standing on a face it runs
out of the face.

- `x`: along X.
- `y`: along Y.
- `z`: along Z, upright.

### `on`

The face of an earlier item it stands on: a body's, or a feature's (a boss's top, a pocket's floor). The first body has none.

### `place`

Where on that face it stands ([place.md](place.md)). The first body has
none.

### `at`

A body other than the first, standing on no face: where its own origin
goes, the point the first body sits on at the origin, in the part as
drafted (frame.md, "A body at its own place"; schema 1.13). It is made as
the first body is, turned by its own `orientation` about that point, moved
there and fused with what is made before it, which it must meet.

### `second`

How far it goes on behind its foot, standing square to a flat face
(schema 1.14; frame.md, "Through what it stands on"): a size, along its
axis into the face and through what is under it, its section going on as it is in front (its bore is its own: fused with what it goes through, that stays whole within it); or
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

- `+end`: its far end, a ring.
- `-end`: the end it starts from, a ring. Standing on a face, it is joined
  by this end, which can't be used.
- `side`: its round outside.
- `bore`: the round inside of its bore, facing the axis.

## Edges

- `top`: both rims of its +end, the outside one and the bore's.
- `bottom`: both rims of its -end, as outside edges.
- `both`: all four rims.
- `outer`: the outside rims, at both ends.
- `bore`: the bore's rims, at both ends.
- `joint`: see [edges.md](edges.md).

## Checked as

Exact.
