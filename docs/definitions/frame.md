# The frame, faces, and how the part is made

Status: **draft, for your approval.**

## The frame

- The frame is right-handed. X is the part's length, Y its width and Z its
  height; Z is up. Positions are in millimetres.
- **The first body** sits on the origin, and nothing places it:
  - a block has the centre of its bottom face at the origin: it fills
    x from -length/2 to +length/2, y from -width/2 to +width/2, z from 0 to
    height;
  - a cylinder, tube or cone runs along its `axis` (Z when the spec doesn't
    say, an assumption). The centre of its -end is at the origin, and it
    runs from 0 to +length along that axis;
  - a whole ball rests on the origin: its centre is at (0, 0, diameter/2);
  - a dome has the centre of its flat face at the origin and rises along +Z.
- Every other item stands on, or cuts into, a face of an item made before
  it, but a body at its own place (below), the one thing placed by
  coordinates.

## The part turned

The first body may take `orientation` (schema 1.12): `{"turns": [{"about":
{"choose": "y"}, "angle": -90 deg}, ...]}`, one to three turns. Each turn is
about one of the part's axes through the origin, by its angle, anticlockwise
seen from that axis's + end (the right-hand rule), in the order given, each
about the part's fixed axes.

- **The part is drafted as it stands before it is turned.** Every face
  name, axis, position and size is as if there were no orientation: the
  first body sits on the origin as above, `+z` is its own top, and what
  stands on or cuts into it is placed on its faces as drafted. The part as
  made is that, turned.
- **Only what the brief asks of the part as a whole is of the part
  turned:** its limits (`requirements.limits`, along the part's axes as it
  is turned) and its mass.
- **Which way a face of it points:** seen from the front, X runs to the
  right and Z up, so right is +x, left -x, front -y, back +y, up +z and
  down -z. A quarter turn takes the part's own top (+z) to +x by 90
  degrees about y, to -x by -90 about y, to +y by -90 about x, to -y by 90
  about x; 180 degrees about x turns it upside down.
- **A dome** is drafted flat side down. One the brief has sit another way
  ("flat side to the right", "flat side up", "sideways") is turned so its
  flat side faces that way, or the draft is at fault.
- A turn of 0 degrees, of a whole turn or more either way, and two turns in
  a row about one axis (give them as one) are faults. A body standing on a
  face doesn't take an orientation: it turns in the face's plane and leans
  on it there (place.md, `turn`; `tilt`).

## A body at its own place

A body other than the first may take `at` in place of `on` (schema 1.13):
`{"x": size, "y": size, "z": size}`, signed, an axis not given 0 (assumed,
and said so). It is for bodies that cross where no face is there to stand
on: a plus sign's two bars, a jack's three rods, balls in a row, a rod
through a block.

- **Its point is where its own origin goes**, in the part as drafted (before
  the whole part is turned, where it is): the point the first body sits on
  at the origin, as above (a block's or a cylinder's bottom face's centre, a
  ball's lowest point, a dome's flat face's centre).
- **It is made as the first body is**, at the origin; turned by its own
  `orientation`, if it has one, about that point (the turns as above, of it
  alone); moved to its point; and fused with what is made before it.
- **It must meet what is made before it**, or the part would come apart:
  the solver can't make one whose box meets nothing made before it, and one
  whose box does and that itself doesn't, or only touches it, is found when
  it is built (a CAN'T that says how far clear it is; V2-stage4b-0c.md 3.5,
  revision 28, step 4's seventy-eighth part).
- **A cut made before it doesn't go into it.** One that goes through it is
  made after it; one made before it, where the body would fill it, is asked
  about. Made before the cut or after it, a body over a cut's mouth, or over
  where a cut right through its body comes out, closes it: asked about too.
  A cut made after the body, where the body is, cuts it as it cuts the rest
  (a rod through a plate, cross-drilled by the plate's hole).
- What stands on it or cuts into it is placed on its faces as they are made,
  turned with it.
- The first body itself can't take `at`: it is where the part starts. A body
  that stands on a face takes `on`, not `at`.

## Faces

- A face is named by the direction it faces: a block's top is `+z`. A round
  item's faces are its `+end`, its `-end` and its `side`; a tube also has its
  `bore`; a pocket's floor is its `bottom`; a hollowed body has the inside
  faces of its walls (`inner -z`, `inner side`). Each kind's page lists its
  faces. One name means one face, and one face has one name.
- A face faces **outward**, out of the material. The inside face of a wall
  faces into the hollow; a bore faces its own axis.
- A flat face has a centre, its outward direction, and two axes of its own:

  | face | first axis | second axis |
  |---|---|---|
  | +z, -z | x | y |
  | +x, -x | y | z |
  | +y, -y | x | z |

  A round item's end has the axes of the direction it faces: the +end of a
  cylinder along Z has x and y.
- A flat face is a rectangle (a round-ended tab's flat sides have two
  rounded corners), a disc, or a ring. Its **edge on a side** (its `-x`
  edge, say) is where it ends along that axis: for a rectangle, its side;
  for a disc or a ring, the line along which its rim reaches furthest that
  way.
- A **round side** has an axis, a radius, and a length between its two ends.
- Some faces can't take anything, and an item put on one is turned back
  with the reason: the face a standing item is joined by; a face a shell
  leaves open but for its rim (a ring round a cylinder's mouth, a frame
  round a block's: shell.md, "The rim"); and, for now, curved faces other than a round body's side
  (a cone's side, a ball's surface, a round-ended tab's end), and the faces
  of an item standing round a side other than its far face and its flat
  sides (which are its box's from its point out, clear of where its foot
  follows the curve).

## Standing on a face

An item that stands on a face at a point on it (a body, a boss, a post, a
tab, a rib, a region):

- has its base in the face's plane, centred on the point;
- rises out of the face along the face's outward direction, by its height;
- has its length along the face's first axis and its width along its second,
  unless its kind says otherwise (a rib's `along`, a tab's
  `thickness_along`);
- is joined to the face over its base: the two become one solid, and the face
  it is joined by can't be used.

A body may overhang the face it stands on, as a bolt's head overhangs its
shank, but it must meet the face; on a pocket's floor (turned with its
pocket too) or a hollow's inside, whose edges are walls, it lies wholly on
the face, its flat sides flush with a wall at most, or it would run into
them (V2-stage4b-0c.md 3.5, revision 28, step 4's forty-eighth part): as
high as they rise (a pocket's depth; across a hollow), as wide as it is
there (a cone wider at its top), and leaning, its section by the face
drawn along its lean as far (its fifty-third part). Touching a wall from
within along a line (a rod's side a rectangular pocket's wall; a ball as
wide as a round pocket, all round it), the part would meet itself there:
Forge asks. A rod as wide as a round pocket rises along its wall, flush,
and joins it. A standing feature must lie wholly on the
face. A whole ball standing on a face is centred on the point, half sunk into
what it stands on.

## Through what it stands on

A block, a cylinder, a tube, a cone, an extrusion, a boss or a post
standing square to a flat face may go on behind its foot (schema 1.14),
its `second`:

- **A size:** how far it goes on along its axis into the face and through
  what is under it, its section going on as it is in front (a cone's side
  at its slope): a pin through a plate, sticking out below it. Its height
  or length is still how far it rises out of the face.
- **Symmetric** (`{"symmetric": true}`): its height or length half each
  way from the face, its own shape moved back along its axis by half of
  it. A body at its own place may be symmetric about its point, along its
  own axis (three rods crossing at their centres); only so.
- It is one solid with what it goes through, fused. What it goes through is
  made before it: a cut made before it there, that it would fill or whose
  way out it would close, is asked about, as at its own place; one made
  after it cuts it too (a plate's hole made after the pin, through the
  pin).
- Gone on behind its foot wholly within material the same under all of it
  (a pin into a plate thicker than it goes), it changes nothing: Forge
  asks where it is to come out.
- For now, only its far face takes anything: its sides and its far end
  behind it take nothing yet, and it isn't turned or leaning on its face,
  hollowed, rounded, chamfered or threaded. The first body has no second
  direction (it is where the part starts); a body round a side, or on a
  ball or a cone, has none either.

## Cutting into a face

A cut on a face at a point on it (a hole, a slot, a pocket, engraved letters)
has its mouth in the face's plane, centred on the point, and goes into the
material, against the face's outward direction, by its depth. Embossed
letters stand out of the face instead.

What stands on the face over a cut's mouth, all across it, closes it: a
cut is made into the face as it is, so one under a boss made before it
would leave a hollow sealed in the part (or open only from the far side).
Forge asks: cut it into the face of what covers it, or on out through it.
What is made after a cut and covers its mouth is a lid, as drafted: the
hollow sealed under it is made so.

Cuts in one face may meet: what each takes away is taken away, and where
one's wall lies in the other's mouth, as deep or deeper, that wall isn't
made (a slot's side in a round pocket as deep, a keyway's end in another
in a bore). A cut wholly within another's mouth on the same face, no
deeper, is nowhere on the part: Forge asks (V2-stage4b-0c.md 3.5, revision
28, step 4's fifty-second part); round a side alike, each cut as it is,
square to the side at its point (its fifty-ninth part). So too a round cut
whose whole tool lies within another round cut's, wherever each is (a hole
on a pocket's floor where a hole through everything comes out across the
pocket); and a round cut whose wall just touches a side of a box it goes
into or through, along it, meets the part along a line there: Forge asks
(its seventy-fifth part).

What sinks into the face it stands on (a whole ball, half sunk into it),
over a cut made there before it where its foot meets the cut's mouth, fills
the cut there (its widest section is at the face): not the cut drafted.
Forge asks: make the cut after it (cutting it too), or stand them apart.

A face may lie inside another body where it is (a copy of a block beside
it in a row overlapping it, or a body standing elsewhere over it). What is
cut there has its mouth closed by that body; what stands there all within
it (its foot, and as far out as it reaches along its way) is lost in it.
Forge asks: on the part's surface, or the body clear of it (V2-stage4b-0c.md
3.5, revision 28, step 4's fiftieth part). What stands there and comes out
of it is one solid with it, as anything that meets another body is. So too
what stands on a face all within a body standing on the same face round it
(a post inside a block standing there, or a rod): it is lost in it, and
Forge asks (its fifty-seventh part; a dome all within a rod standing round
it, its box's corners out of the rod, too: its sixtieth part, as what is
all within others standing there, its points and those just within its
surface each within one of them). In a tube's bore, its middle is in the
bore, and it isn't.

## Out of its face

A hole, a slot or a pocket cut square to a flat face may go on out of the
face too, back along its way in from its mouth (schema 1.15), its `second`:

- **A size:** how far it goes on out of the face, through what stands over
  its mouth, made before it: a hole through a plate and the boss standing
  on it, cut from the plate's face.
- **Through everything** (`{"through_all": true}`): out through all made
  before it in front of its face, and on past it.
- **Symmetric** (`{"symmetric": true}`): a blind cut's depth half each way
  from the face.
- Over its mouth, the first thing standing on the face that its mouth lies
  wholly within, and what stands on that in turn, it cuts as far as it
  goes: ending within one all across its mouth, it is closed there, and
  Forge asks; with nothing over its mouth, it changes nothing, and Forge
  asks too. A body made after it standing over its mouth, within its reach,
  fills it: asked, as for any cut.

## Where it starts

An item that takes a `second` (a block, a cylinder, a tube, a cone, an
extrusion, a boss or a post standing square to a flat face; a hole, a slot
or a pocket cut square to one) may start off the face (schema 1.16), its
`start`: `{"offset": size}`, signed, along the face's outward normal (+ out
of the face, - into it). Its sizes are measured from there.

- **A body** measures its height or length from its foot, and its `second`
  behind its foot. Out of the face, it reaches back to it only by its
  `second` (as far behind its foot, or further): one that doesn't meets
  nothing made before it, and can't be made. Sunk into the face, it rises
  out of it by what is left of its length (sunk wholly, Forge asks); where
  all it goes on into the face is within material the same under all its
  foot, it changes nothing there, and Forge asks, as of a second direction.
- **A cut** measures its depth from its mouth: out of the face, so much
  less of it goes into the face, and the stretch out of it is cut as a
  second direction is (through what stands over its mouth, made before it;
  ending within one, it is closed there, and Forge asks). Through, through
  everything or up to a face, it goes as far into the face as it would
  from the face. Its mouth inside the material is closed (asked), and a
  depth no more than its offset doesn't reach the face (asked).
- Not at its own place (its point is where it starts already), nor the
  first body; not yet leaning or turned in its face, hollowed, rounded,
  chamfered or threaded, nor a cut with a counterbore or a countersink or
  through the next face. Starting from a vertex, or up to one, waits for
  datums.

## The material under a face

How deep "through" goes, and whether a blind cut fits, are measured in the
material under a face: from the face, straight in against its outward
direction.

- A body's outer face: the body's own thickness to its opposite face. A
  block's face: the block's size across it. A cylinder's or tube's end: its
  length.
- A cone's end: its length out to the radius of its smaller end; from there
  the cone's own material falls in a straight line to nothing at the radius
  of its larger end. What the cone stands on is under it only within its
  smaller end.
- A dome's flat face: the dome's height above the point,
  √(radius² - distance from the centre²).
- A round side: the material a cut along the radius meets. A solid rod's is
  its whole diameter: a cut goes in, across the axis, and out of the far
  side. A tube's, or a hollowed cylinder's, is its wall.
- A hollowed body's face: its wall's thickness there, and no more than the
  body's own (near a cone's larger end's rim, or a dome's, the body is
  lower than its wall).
- A leaning item's far face: its own, from each point back along its axis to
  the face it leans on: its height on the axis, less by tan(tilt) for each
  millimetre towards the way it leans (place.md, "A leaning item's far
  face").
- A pocket's floor: what is left under it (the material under the face it
  was cut into, less its depth).
- The far face of an item standing on a host (the top of a post on a
  plate): the item's own height, and, at a point over the host's face, the
  material under the host's face there too. Where the item overhangs its
  host, a point over the overhang has only the item's own height under it.
  Standing round a side (a boss on a pipe), the host's is the side's, each
  line square to the plane touching the side along the line through the
  item's point, read from that plane: over a tube's bore or a hollow, to
  the bore, which falls away from the plane either side of that line, so a
  hole right through goes on until all its mouth is out in the bore; a
  solid rod's, to where the line leaves its far side (V2-stage4b-0c.md 3.5,
  revision 28, step 4's seventy-eighth part: it was taken as deep as on
  that line alone, and a hole through a boss on a pipe left a skin of the
  pipe's wall at the mouth's edges). Where some of the mouth is over the
  bore and some past it, right through waits, for now.

What stands on a body's far face is not under the body's faces: it is made
on top of the body. A blind cut up through a knob's neck into the knob
standing on the neck is deeper than the material under the neck's end; made
the other way round, the knob first and the neck standing on it, the
material under the neck's far end is the neck and the knob, and the cut goes
on into the knob. The writer is told so.

Under a cut's mouth the material may vary (on a cone, a dome, a round side,
an overhang). A blind cut must fit in the **least** material under its mouth.
A cut **through** goes through the **most**: it comes out of the far side
everywhere across its mouth. Through a hollowed body's wall, that is into
the hollow: a cut whose mouth runs past the hollow's edge, over more than
the wall there, is asked about, as is one coming out under what stands on
the wall's other face. A cut **through everything** (schema 1.7) isn't
measured in the material under its face: it goes on past everything made
before it, as far as the part reaches behind its mouth ([sizes.md](sizes.md)).
A cut **up to a face** goes to that face's plane, less its offset, and must
fit in the least material under its mouth as a blind cut does. A cut
**through the next face** (schema 1.8) goes as the shape says: until it is
out of the part all across its mouth for the first time, which the preview
finds and the spec records ([sizes.md](sizes.md)).

The material under a face is what its own items make it. Cuts made before
don't change it: a blind hole that reaches a pocket cut from the far side
breaks into the pocket, as the shapes say.

## The order the part is made in

The part is made one item at a time.

1. Each time, the next item made is the earliest in the spec of those whose
   dependencies are all made. An item depends on what it stands on or cuts
   into, what it is concentric with, what it hollows, rounds or threads, the
   item whose face it is cut up to, and what it says it is made `after`.
2. A body or a standing feature adds its points to the part.
3. A cut takes its points away from what has been made so far. What is made
   after it is not cut by it: a post standing on a pocket's floor stands in
   the pocket.
4. A hollowed body is made whole, before anything stands on it or cuts
   into it: the body; the roundings and chamfers of those of its own edges
   that don't border a face its shell leaves open, in the spec's order, so
   its walls follow them; its hollow; then the roundings and chamfers of its
   edges that do border an open face, which round the rim's outside and
   inside edges alike. A rounding with edges of both sorts is made in both
   places. The shell hollows that body alone, never what stands on it.
   Where an edge rounded after the hollow meets one rounded before it, the
   rim runs on smoothly round that one's end, and the round with it: on
   up the rim's edge beyond, which is rounded too, by the same rounding,
   or Forge asks (edges.md).
5. Every other rounding and chamfer, and every thread, is made last, in the
   spec's order, on the shape made so far.
6. An item may say what it is made **`after`** (schema 1.19): the ids of
   other items, a rounding, a chamfer or a thread among them. Then all that
   doesn't wait on a rounding is made first, as above; when all that is left
   to make waits on one, the roundings are made in the spec's order, up to
   the one waited on; then what waited; and so on until all is made. So a
   hole drilled `after` a rounding cuts the round as it stands, and may run
   over it; a boss, a post, a rib or a tab stood `after` one stands wholly
   on what the rounding has left of its face; a rounding of an edge that
   hole made comes after the hole. A rounding of a hollowed body's own edges
   that says what it is made after is made there, not with the body (4). A
   shell says nothing of the kind: its body is hollowed as it is made. Items
   that wait on each other in a loop are a fault.

The **part** is the one solid all of this makes. Every body stands on an
earlier one, so the part is one piece; a cut that would cut it in two is a
CAN'T.

## Copies

An item on a face of something with several copies goes on every copy:
four bosses each with a hole make four holes. Copies are numbered in the
order they are made (see [place.md](place.md)).
