# extrusion

Status: **draft, for your approval.**

A flat outline pushed straight along an axis: a body.

## The shape

The outline, a closed curve of straight lines and circular arcs, swept
straight along the axis from its -end to its +end, `length` apart: every
point whose position across the axis lies inside the outline, between the
two ends.

- As the first body: its axis is the frame axis `axis` names (Z when the
  spec doesn't say, an assumption), and its -end lies in the plane through
  the origin across that axis. The outline's two coordinates are measured
  along the axes of the face its +end faces (for Z, x then y), from the
  origin.
- Standing on a face: its -end on the face, its axis out of the face, the
  outline's two coordinates along the face's own axes from the point
  `place` puts it at (its point `(0, 0)`). Its -end lies wholly on the face.
- Round a side, on a ball's or a dome's surface and on a cone's side
  (place.md; V2-stage4b-0c.md 3.5, revision 28, step 4's thirty-fourth
  part): as a block there does, its axis out along the radius, its outline
  on the plane touching what it stands on at its point, its two coordinates
  along the axes a flat face facing its way out has (at the frame axis at or
  below its angle round a side or a cone, at a ball's pole), as it stands on
  such a face, then moved there; carried into what it stands on and
  following its curve. Its +end takes things as a block's far face does
  there, over its length (and what it stands on's, as there: V2-stage4b-0c.md
  3.5, its forty-third part); its side and its -end (it has none there) take nothing, and
  hollowed it waits, for now. It has no `bottom` edges there (its foot
  carried in), nor a joint to round instead, for now; its edges along it run
  on down to what it stands on.

## Fields

### `profile`

The outline, in millimetres: a start point, then segments, each a straight
line to a point or an arc about a centre to a point, clockwise or
anticlockwise (anticlockwise when not said) in the outline's own plane,
drawn with its first coordinate to the right and its second up. An arc's end
is on its circle: as far from its centre as its start, within 0.001 mm. The
arc is read as the circle through both its ends whose centre is nearest the
centre written (the written centre moved square to the chord, onto the line
through the chord's middle square to it), so it starts and ends exactly
where it is written to. The outline must close, no segment may end where it
starts (a whole circle is two arcs), and it may not cross or touch itself:
nor may it turn straight back where one segment meets the next.

A position on an end is measured as on a rectangle: from the box round the
outline (its edges where the outline ends along each axis, its centre the
box's centre).

### `length`

How far the outline is pushed, along the axis.

### `axis`

The frame axis it runs along, as the first body.

- `x`: along X.
- `y`: along Y.
- `z`: along Z.

### `on`

The face of an earlier item it stands on: a body's, or a feature's (a boss's top, a pocket's floor). The first body has none.

### `place`

Where on that face it stands ([place.md](place.md)). The first body has
none. A `turn` turns its outline in the face's plane about its point
(place.md, "Turned in the face"): its far end is its outline turned with
it, the middle of the box round it turned so about its point, and its
axes turned with it; so too on a turned item's face, with that face's
turn.

### `at`

A body other than the first, standing on no face: where its own origin
goes, the point the first body sits on at the origin, in the part as
drafted (frame.md, "A body at its own place"; schema 1.13). It is made as
the first body is, turned by its own `orientation` about that point, moved
there and fused with what is made before it, which it must meet.

### `second`

How far it goes on behind its foot, standing square to a flat face
(schema 1.14; frame.md, "Through what it stands on"): a size, along its
axis into the face and through what is under it, its outline going on as it is in front; or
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

- `+end`: the flat outline at its far end.
- `-end`: the flat outline where it starts (standing on a face, joined to
  it).
- `side`: what the outline sweeps: nothing is placed on it, for now.

## Edges

- `vertical`: the edges that run along its axis, where the outline has a
  corner: two segments meeting at an angle, not one running on smoothly
  into the next. An outline with no corners has none.
- `top`: the edges round its +end.
- `bottom`: the edges round its -end.
- `all`: every edge.

A list of points names single edges along its axis, each by the corner of its
`profile` it runs from (`[[5, 5]]`; schema 1.17; [edges.md](edges.md), "Edges
named one by one").

## Checked as

Exact.
