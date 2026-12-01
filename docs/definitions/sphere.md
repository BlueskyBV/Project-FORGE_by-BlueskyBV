# sphere

Status: **draft, for your approval.**

A ball, or half of one (a dome) with its flat side down: a body.

## The shape

- A whole ball: every point within `diameter`/2 of its centre. As the first
  body it rests on the origin, its centre at (0, 0, `diameter`/2). Standing
  on a face, its centre is on the face, where `place` puts it: its lower half
  is joined with whatever it overlaps, and comes out of the far side of a
  host thinner than its radius.
- A dome: every point within `diameter`/2 of the centre of its flat face,
  on the side its flat face faces away from. As the first body its flat face
  is centred on the origin and it rises along +Z, as drafted; one the brief
  has sit another way ("flat side to the right") is turned so with the whole
  part (frame.md, "The part turned"). Standing on a face, its
  flat face lies on the face, centred where `place` puts it, and it rises out
  of the face.

## Fields

### `diameter`

The ball's diameter; a dome's is the diameter of the ball it is half of.

### `portion`

- `whole`: the whole ball.
- `upper_half`: a dome: the half of the ball above its flat face.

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

### `orientation`

The first body's: the whole part, drafted as it stands before it is
turned, then turned about the part's axes through the origin (frame.md,
"The part turned"; schema 1.12). A body at its own place's: that body
alone, turned so about its own origin before it is moved there (schema
1.13). Standing on a face, a body turns and leans there instead.

## Faces

- `-end`: a dome's flat face, a disc. A whole ball has none. Standing on a
  face, a dome is joined by it, and it can't be used.
- `surface`: its curved surface. A hole, a boss, a post, a rib, a tab, a block, a cylinder, a tube or a cone goes on it, at a
  latitude and an angle round its pole ([place.md](place.md), "On a ball's
  surface"; schema 1.6), and a pocket or a slot (pocket.md, slot.md, "On a
  ball's surface"; revision 28, step 4); on a hollowed ball's, where all of it is over the
  hollow, into its wall or right through into the hollow (revision 28, step
  4).

## Edges

- `bottom`: a dome's rim, where its curved surface meets its flat face, as
  an outside edge. A whole ball has none.
- `joint`: see [edges.md](edges.md).

## Checked as

Exact.
