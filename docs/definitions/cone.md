# cone

Status: **draft, for your approval.**

A cone or truncated cone: a body.

## The shape

Every point between its -end and its +end, `length` apart along its axis,
within a radius of its axis that changes in a straight line from
`base_diameter`/2 at the -end to `top_diameter`/2 at the +end. Either end
may be the wider one; a `top_diameter` of 0 makes a point.

- As the first body: its axis is the frame axis `axis` names (Z when the
  spec doesn't say, an assumption); its -end is centred on the origin, and it
  runs from 0 to +`length` along that axis.
- Standing on a face: its -end is centred where `place` puts it, and it runs
  out of the face along the face's outward direction.
- On a ball's or a dome's surface (V2-stage4b-0c.md 3.5, revision 28,
  step 4's thirty-second part): it stands as a cylinder there does
  ([place.md](place.md), "On a ball's surface"), its axis out along the
  radius, its foot as wide as its base carried into the ball and following
  its curve, with no gap under it. Round a side and on a cone's side, which
  are straight along their axis, a foot as wide as its base would have its
  rim touch them there, where it has no height (a touch OpenCascade
  doesn't join): there its foot follows its taper instead, one cone with
  it carried down 0.05 mm past where it meets them all round
  (V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-seventh part), where
  it does: a steep one on a thin rod would outgrow the side first, or all
  but run along it (where it meets it and where it would come out of it
  again less than 0.1 mm apart), and waits (UNABLE). Its
  `+end` takes things as a
  cylinder's does there; wider than its base, the material under it past
  its base's radius is its own alone, falling away to its rim, as on a flat
  face (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-first part:
  it took nothing there). Its side takes things there as one standing on
  a face does, placed on as with it standing upright and moved with it,
  nothing right through it on through its foot (V2-stage4b-0c.md 3.5,
  revision 28, step 4's forty-fifth part); in a tube's bore so too, what
  is on it clear of the bore's wall (place.md, "On a round side"; its
  forty-seventh part). Hollowed, it is hollowed as on a flat face
  (shell.md; revision 28, step 4's thirty-sixth part).
  Its foot's side, carried down to the ball, meets its own at a crease
  round its base: a rounding of its joint runs up that side no further
  than it is high at the least (`R - sqrt(R^2 - r^2)`, the ball's radius
  R and its base's r), less 0.05 mm, and bigger waits, for now (its
  thirty-third part). It has no `bottom` edges there (edges.md).

## Fields

### `base_diameter`

Its diameter at its -end, where it starts or stands.

### `top_diameter`

Its diameter at its +end; 0 for a point.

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
axis into the face and through what is under it, its side going on at its slope, its base wider (or narrower) so: one whose side would meet its axis there is a fault; or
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

- `+end`: its flat +end, a disc. A cone that comes to a point has none.
- `-end`: its flat -end, a disc. Standing on a face, it is joined by this
  end, which can't be used. An end a shell leaves open is its rim, a ring
  round the hollow's mouth (shell.md, "The rim").
- `side`: its tapered side. A hole, a pocket, a slot, a boss, a post, a rib, a tab, a block, a cylinder or a tube goes
  on it, along its axis and round it ([place.md](place.md), "On a cone's
  side"; a pocket, a slot: pocket.md, slot.md, "On a cone's side"); on a
  hollowed cone's, where all
  of what is cut into it is over the hollow, into its wall or right through
  into the hollow (revision 28, step 4).

## Edges

- `top`: the rim of its +end.
- `bottom`: the rim of its -end, as an outside edge.
- `both`: the rims of both ends.
- `joint`: see [edges.md](edges.md).

## Checked as

Exact.
