# Where an item goes

Status: **draft, for your approval.**

An item's `on` names the face it stands on or cuts into. Its `place` says
where on that face it goes: a position along each axis of the face, or an
angle round a round side, or a pattern of copies, or `concentric` with
another item. What the spec leaves out is not guessed: it is centred, or
started at 0 degrees, or measured to the centre, and that is recorded as an
**assumption** you see first when you confirm.

An item's **footprint** is its outline on the face: a hole's circle (its
counterbore's or countersink's, if wider), a slot's stadium, a pocket's
rectangle, a post's base, the box round a line of letters. Its **reach
along an axis** is half the footprint's size along that axis.

A face's edges and ends are its own: the inside face of a hollow's wall runs
between the hollow's ends, so a position on it is measured from those, and
a round-ended tab's broad face is measured as the rectangle round it.

## On a flat face

A flat face has two axes in its plane, its first and its second (frame.md's
table), named in a draft by the face's own names, `u` and `v` (schema 1.4),
or by the part's axes they run along (`x`, `y`, `z`), on a face whose axes
are the part's. On a turned face (a turned item's far face, below) only `u`
and `v` name them: the part's axes don't run along them, and naming them so
is a fault. An item names its face's axes one way, in its positions and
their sides (`+u`, `-v`), its pattern's values, counts and axis (`inset_u`,
`pitch_v`), its `along` or `thickness_along`, and the way it leans
(`tilt_towards`); naming them both ways is a fault. Round a side, `u` and
`v` name nothing: an item is placed along the side's axis and by angle.

Each of the face's two axes takes one position, or none:

- **none:** the item is centred along that axis (an assumption).
- **`centred`:** the item's centre is on the face's centre line along that
  axis, as the brief says.
- **`offset`:** the item's centre is that far from the face's centre, along
  the axis; a negative offset is towards the axis's minus side.
- **`side`, `distance`, `to`:** measured from the face's edge on that side
  (`-x` is its edge at the smallest x), in towards the face:
  - `to` `centre`: the item's centre is `distance` from the edge;
  - `to` `edge`: the item's nearest edge is `distance` from the face's edge,
    so its centre is `distance` + its reach along the axis;
  - no `to`: to the centre (an assumption).

A position along an axis the face doesn't have is a fault, as is an angle on
a flat face.

### Turned in the face (`turn`)

On a flat face, `place.turn` (an angle; schema 1.2) turns the item in the
face's plane about its own point, from the face's first axis towards its
second: turned 30 degrees on a `+z` face, what ran along x runs 30 degrees
round from x towards y. None is no turn. Its footprint is its outline
turned: what it covers, its fit on the face, its copies held apart and the
material under it are all read on the turned outline, and a position
measured `to` `edge` is to the turned outline's farthest point along that
axis (its reach is half the size of the box round it there). A pattern's
copies are placed as an unturned item's would be, each turned about its own
point.

What turns: a slot, a rectangular or hexagonal pocket or one of its own
outline (about its point), a rib, a tab, a block, a post, an extrusion
(its outline about its point, its far end turned with it) and a line of
letters (up the face's second axis turned; they
read along their up across outward, as unturned letters do). A hexagon
turned 60° is the same hexagon. A round footprint turns into
itself, so a turn of a hole, a boss, a round pocket or any other kind is a
fault, as is a turn on a round side or with `concentric`.

A turned item's edges are rounded and chamfered as an upright one's are
(edges.md, "A turned item's edges"). A turned block is hollowed as it
stands upright, its walls, floor and inside faces then turned with it
(shell.md). Its far
face and, a box's, its sides take things (below).

### A turned item's far face

The face of a turned block, post, rib or square-ended tab opposite the one
it stands on (its top, or a tab's end), and a turned pocket's floor, face
the way its host's face does; its axes are turned in its plane with it, by
its turn. On a turned face
itself, a turn is the face's and the item's own together: turns in one
plane add. What is placed on such a face is placed along its own axes, `u`
and `v`, from its own edges and centre, and is turned with it: an item
turned there turns by its own turn from the face's first axis, so by both
from the part's. A round item (a hole, a boss, a round pocket, a cylinder,
a tube, a cone, a revolution: its half outline turned about its axis) is
the same turned, its own faces turned with it: its far face (a cylinder's,
a tube's, a cone's or a revolution's `+end`) turned so, and its round side
(a tube's bore too) where it was, an angle round it measured from its own
turned axes (V2-stage4b-0c.md 3.5, revision 26); an extrusion is turned
with it as it turns in its face; a region, whose shape is designed later,
waits for a later step there.

Under it is the turned item's own height of material and, where its turned
outline lies wholly on a host with the same material under all of it
(frame.md), the host's too, under all of it: a cut right through goes
through both and comes out where a cut through the host would. On a face
without the same material under all of it (a ledge over an edge, a pocket's
floor, a leaning item's far face), it is as with the item upright
(frame.md): under each point, its own height and, where what is cut there
is wholly over its host's face, the host's material there too, read along
the host's axes, so a blind cut fits in the least of that under it and one
right through goes as deep as the most. Under a turned pocket's floor is
the material under its face less its depth: where that face has the same
material under all of it, that; on any other face, what is under its face
at each point of its floor, read along that face's axes, less its depth
(a pocket turned in a ledge's top over an edge: over the host, the ledge's
and the host's; over the overhang, the ledge's). On a turned or leaning
item's face, a turned item stands as on that face upright, and its far
face is moved with it, the material under it read so. A turned cut's other
faces take nothing yet, nor do a leaning item's but its far face and its
sides (below).

### A turned item's faces

A turned block's or post's sides are faces too, each turned with it. Each is named as it is with the item
upright, by the axes of the face it stands on (its length's ends `+` and `-`
the face's first axis, its width's the second), and faces the way that side
faces once the item is turned; under it is the item's own size across it,
and a cut right through it comes out on the side across. The face it is
joined by is no face: placing on it is a fault.

What is placed on such a face is placed along the face's own axes, `u` and
`v` (the part's are a fault there), as it would be on that face with the
item upright, then turned with the item: its positions, patterns, turns and
leans are all the face's own, and what is placed is any item a face of that
item upright takes (a hole, a counterbore, a slot, a pocket, letters, a
boss, a post or a block, turned there too, a cylinder, a tube, a rib, a tab,
an extrusion). What stands on it has its own faces, turned with it: a
boss's far end, a post's far face and sides (turned again where it is
turned there). A turned item's sides take things wherever it stands, as an
upright item's do; a round item on one is the same turned, and what is
placed round its side is placed as round that side upright, then moved with
it. An item there may be concentric with another (its partner's axis seen as
with that face upright), and what stands there may be hollowed, as it is
upright, then moved with it (V2-stage4b-0c.md 3.5, revision 26). Its edges, and those of
what is on its faces, are rounded and chamfered as an upright one's are
(edges.md, "A turned item's edges").

### Leaning on the face (`tilt`)

On a flat face, a hole, a boss or a post may lean, and so may a block or a
cylinder standing on it: `tilt` (an angle; schema 1.3, and 1.5 for a block
or a cylinder) from square to the face, towards `tilt_towards`, one of the
face's two axes, `+` or `-` (turned with the item where `place.turn` turns
it, so a post or a block leans along its own length or width). Its
**direction** is the face's outward normal turned `tilt` towards that way: a
boss, a post, a block or a cylinder stands out along it, its `height` (a
cylinder's `length`) along it from its point; a hole's way out of its mouth
is along it, so it goes in against it, its `depth` along it from its point.
Its cross-section, square to its direction, is what it would be unleaning: a
disc, or the post's or block's `length` by `width`.

Its **foot** (what it covers on the face, its fit, what it is held apart
from, and what a position `to` `edge` is measured to) is that
cross-section's section by the face's plane: drawn out along the lean by
1 / cos(`tilt`), an ellipse for a round one. A boss's or a post's foot is
where it meets the face; it is joined to the face over it, and what of its
cross-section lies under the face's plane is the face's own material.

Under the face, what leans is measured along its direction. On a face with
**the same material under all of it** (`T` deep: a block's face, a
cylinder's end, the side of a box standing on a face):

- a hole right through goes on until all of its circle is past the far
  side, `(T + r sin(tilt)) / cos(tilt)` along it, and comes out there
  `T tan(tilt)` from its point, back against the lean;
- a blind hole (or a counterbore) of radius `r` and `depth` `D` stays in
  the material while `D cos(tilt) + r sin(tilt) <= T`: its floor is square
  to its direction;
- a boss or a post reaches back into the face from its foot by its half
  size along the lean times tan(`tilt`), which must be less than `T`.

On any other flat face (a standing item's far face partly over an
overhang, a pocket's floor, a dome's flat face), the material is a depth at
each point of the face, and each copy's is its own (V2-stage4b-0c.md 3.5,
revision 25):

- a blind hole of radius `r`, `D` along its axis, goes deepest at each
  distance `x` along its lean from its point (from its mouth's back edge,
  `r / cos(tilt)` back, to its floor's front edge, `D sin(tilt) + r
  cos(tilt)` on) to `(min(D, (x + r cos(tilt)) / sin(tilt)) - x
  sin(tilt)) / cos(tilt)`: it stays in the material where, over each strip
  of the face square to its lean (sixteen, along its reach), the deepest it
  goes is no more than the least material under the strip;
- a hole right through goes on until all of its circle is past the
  material, where that is the same under all it crosses (`(T + r
  sin(tilt)) / cos(tilt)` with that `T`); where it isn't, Forge can't make
  it yet;
- a boss or a post's reach back into the face is held to the least
  material under its foot.

A lean of 0, or of 90 degrees or more, is a fault, as is a lean without its
`tilt_towards`, a way that isn't one of the face's axes, or a lean round a
side or with `concentric`. Forge leans an item at most 75 degrees, a plain or
counterbored hole (not a countersunk one), for now: anything else that
leans is CAN'T. A leaning item's far face takes things,
and its sides take cuts and, its flat ones, what stands (below); a leaning
block or cylinder is hollowed as with it upright, its floor raised clear of the face it
leans on (shell.md), and its far face, its sides and its inside faces take
things as a leaning item's do; a leaning rod is threaded along its lean
from its far end, clear of its foot (thread.md); its far end's edges and a box's
along its lean are rounded and chamfered as with it upright, not yet where
it meets its face (edges.md, "A leaning item's edges").

### A leaning item's far face

The far face of a leaning boss, post, block or cylinder (its top, or its
far end: `+end`), not turned in its face, takes a hole, a pocket, a slot
or what stands on a face; hollowed, its wall is the material under it, and
a cut right through comes out in the hollow. A hollowed leaning block's
inside floor is as its far face is: the material under it its own, back
along its axis to the face it leans on, and a cut right through it goes on
through that face as one through its far face does. It is named as with
the item
upright, and what goes on it is placed along its own axes, `u` and `v`, as
on it upright, then leaned with it: about the line through the item's point
square to its face's normal and its lean, by its tilt. So its `u` runs
along the lean where the item leans along the face's first axis, tipped
with it.

The material under it is the item's own (frame.md): from each point back
along the item's axis to the face it leans on. That is its height on the
axis, and less on the side it leans towards, by tan(`tilt`) for each
millimetre that way: a blind cut must fit in the least under its mouth. A
cut right through it goes on along its axis through the face it leans on,
as a cut right through a standing item's far face goes on through its
host: through its own material to that face, then until all of it is past
that face's material, `(T + a sin(tilt)) / cos(tilt)` more, `T` the
material under all it crosses there (the same under all of it, else Forge
can't make it yet) and `a` how far its outline reaches along the lean (a
hole's radius; any other cut's, the box round its outline). It comes out
of that face's far side `T tan(tilt)` on against the lean from where its
axis meets the face, and what stands there over it is asked about. So does
a cut right through what stands on the far face square to it or what is
cut into it (a boss on it, a block turned on it, a pocket's floor), along
the leaning item's axis, through its own height and on as through the far
face. Leaning on a turned or leaning item's face, or a leaning cut right
through there, Forge can't make yet; nor one through everything or up to a
face, there, for now. A cut through the next
face goes on along its axis until it comes out all across its mouth,
through the face it leans on and what is under that (sizes.md, "Through
the next face"), as on a turned item's faces.

### A leaning item's sides

The four sides of a leaning post or block, not turned in its face, take a
hole, a pocket, a slot or letters cut square into them,
blind or right through, and what stands square on a face. Each is its side as with the item upright, less the
band along its foot as high as its foot rises on the side it leans towards:
its half size along its lean times tan(`tilt`). Above that band all of its
cross-section is clear of the face it leans on, and the side is its upright
one leaned with it, as its far face is. What goes on it is placed along its
own axes, `u` and `v`, on that side less the band: its middle, its edges
and its offsets are that rectangle's. The material under it is the box's
own size across it (hollowed, its wall's, a cut right through coming out
in the hollow, whose inside walls take things as its sides do), and a cut
right through comes out on the side across;
a cut through the next face goes on until it comes out all across its
mouth. What stands on it stands square to it, and is clear of the face the
box leans on: where any corner of the box round it, leaned with the item,
comes down to that face's plane, Forge asks whether it should be shorter or
stand higher up the side.

The round side of a leaning boss or cylinder, likewise, takes a hole along
its radius, blind or right through, one or a circle of them: placed along
its axis and at an angle round it (below, "On a round side"), on its
upright side less the band along its foot as high as its foot rises on the
side it leans towards, its radius times tan(`tilt`); its ends and its
middle are that side's, and its angles are as with it upright, leaned with
it.

What stands round a side (below, "On a round side": a boss, a post, a tab
or a rib) stands round a leaning boss's or cylinder's too, as round its
upright side less that band, at any angle, then leaned with it: its far
face and its flat sides take things as such an item's do, leaned so; and
where any corner of the box round it as it stands upright, leaned with
the item, comes down to the face the item leans on, Forge asks whether it
should be shorter or stand higher up the side. A hole, a boss or a post
leans on a leaning box's side as on that side upright (above, "Leaning on
the face": the material under it the box's size across it, a hole right
through coming out on the side across), then leaned with the box; what
leans so is asked about where it comes down to the face the box leans on,
as what stands there is. An item leaning so far that its foot reaches all
the way up its sides has none to take anything.

## On a round side

On a round side, an item is placed by a position along the side's axis and
an angle round it.

- **Along the axis:** as on a flat face, measured from the side's ends:
  `side` `+z` is the end at the larger z. `offset` is from the middle of the
  side; none, or `centred`, is halfway along (none is an assumption).
- **The angle** (`place.angle`) is measured round the axis, from the first
  of its reference axes towards the second:

  | side's axis | 0 degrees | 90 degrees |
  |---|---|---|
  | z | +x | +y |
  | x | +y | +z |
  | y | +z | +x |

  None is 0 degrees, an assumption.
- The item's **point** is on the side's surface at that angle and position.
  Its **direction** is along the radius through the point: outward from a
  rod's or tube's outside, inward towards the axis from a bore or the inside
  of a hollowed cylinder's wall. A hole goes in against that direction; a
  standing feature stands out along it. A slot (a keyway, slot.md, "Round a
  side") goes in against it too, its outline on the plane touching the side
  along the line through its point, along the side's axis or running round
  it, at any angle; a pocket so too (pocket.md, "Round a side"), its length
  round the side and its width along its axis. An outline's first axis on
  that plane runs round the side the way the angle grows (the side's axis
  across the way out at its point: at 0 degrees round a side along z, +y),
  its second along the side's axis.
- A standing feature round a side has its length running round the side
  (along the third frame axis, the one that is neither the side's axis nor
  its own direction) and its width along the side's axis. It stands at any
  angle: at one where its direction isn't a frame axis (not 0, 90, 180 or
  270 degrees) it is placed as at the frame axis at or below its angle (30
  degrees: as at 0; 200: as at 180), then turned with the side about its
  axis by the rest, its faces, its edges and what is on them turned with
  it. Its faces and its axes are named as at that frame axis (a rib's
  `along` and a tab's `thickness_along` name the axis it runs along there,
  or the side's axis), and what is put on its far face is placed along
  that face's own axes, `u` and `v`, as on a turned item's faces. Copies
  round the side stand as at different frame axes, so a far face's own `u`
  is the part's y on one and its x on another: what runs along it there (a
  slot's or a rib's `along`, a tab's `thickness_along`) runs along each
  copy's face's own `u` (V2-stage4b-0c.md 3.5, revision 28, step 4's
  sixtieth and sixty-second parts).
- Its far face and its flat sides take things (a lug's cross hole): its
  sides are its box's, from its point out (its height is measured from
  it), so they lie wholly clear of the side where its foot follows the
  curve below them; each has the item's size across it under it, and a
  cut right through comes out on the side across. Positions on a side are
  along its own axes, from its edges and its middle, its edge towards the
  rod at its point's level. A boss's round side, from its point out, takes
  things as a round side does (revision 28, step 3), and a tube's bore
  (its forty-fifth part); a ball's or a dome's surface, or a cone's side,
  as one standing on a face does (a ball's above its equator), placed on
  as with it standing upright and moved with it, nothing right through it
  on through what it stands on (its forty-fourth and forty-fifth parts),
  in a tube's bore too (its forty-seventh part).
- A block stands there as a post does, a cylinder as a boss does, its
  axis out along the radius (block.md, cylinder.md; revision 28, step 4's
  thirtieth part); a tube so too (tube.md; its thirty-second part), and
  a ball centred on its point, its lower half in the rod (sphere.md; its
  thirty-third part), and an extrusion as a block does, its outline along
  the axes a flat face facing its way out has (extrusion.md; its
  thirty-fourth part), and a revolution as a cylinder does, its -end
  carried in (revolution.md; its thirty-fifth part). A block, a cylinder
  or a cone there is hollowed as it stands on a flat face, its floor its
  wall above the plane touching the side (shell.md; its thirty-sixth
  part; in a bore, whose wall rises from that plane, rising no further
  than its floor under its hollow's edge, or Forge asks: its fifty-fourth
  part), its inside and an open end's rim taking things as there, placed
  on as it stands upright and moved with it, nothing right through its
  floor over its solid foot (its forty-sixth part); a ball or a dome hollowed, leaning, with a second direction or a
  start off its face, it waits, for now. A
  cone stands there as a cylinder, its foot following its taper, where
  that meets the side all round (cone.md; its thirty-seventh part), and a
  dome as the ball it is half of, centred on its point, its foot following
  its curve (sphere.md; its thirty-eighth part), a revolution whose side
  slopes away from its -end's rim its foot following it, as a cone's its
  taper, its bore its own slope (revolution.md; its thirty-ninth and
  fortieth parts). Where a side leaves the -end's rim along it (a lip
  curling out), that rim would touch the side along its axis, where its
  foot has no height, and it waits.
- In a tube's bore (or a hollow's inside) the wall rises round what stands
  there from its point, where a rod's side falls away: what stands on it,
  or is cut into its ball's or cone's surface, keeps clear of that wall
  (its box as it stands, its foot following the ball's or the cone's curve
  back past its point with it, a cut's mouth from where its farthest reach
  meets the surface out to its point, all within the bore), or is asked
  about (revision 28, step 4's forty-seventh and fifty-sixth parts).
- What stands there has its foot carried into the rod: it has no base,
  nor edges round one. Its `bottom` edges are asked about (its joint is
  meant), or said where it has no joint to round (an extrusion's, a
  revolution's, for now); an edge set that holds them (`both`, `all`,
  `outer`, a tube's `bore`) rounds the rest (edges.md).
- Only holes, keyways, pockets, bosses, posts, tabs, ribs, blocks,
  cylinders, tubes, cones, balls, extrusions and revolutions go on a round
  side, for now (a cone or a revolution where its foot following its side
  meets it, a revolution not curling out from its -end), and only one at a
  place, a `circle` or `arc` of them round
  it, or a `row` of them along its axis: no other pattern, and nothing
  `concentric`.

### On a round-ended tab's end

A round-ended tab's far end (tab.md; item 3b's fourth step, no schema
change) is a round side over its half: its axis along the tab's
`thickness_along`, as long as its thickness, its radius half the tab's
width, the half facing the way the tab sticks out. The face is named by
that way (a tab standing on +z: its `+z` end).

- A hole, a boss or a post goes on it as on a round side: by a position
  along its axis and an angle round it, measured as round a side. None is
  its middle through its thickness, and its tip (the middle of its half),
  assumptions.
- All of it stays on the half: no further round from its middle than a
  quarter turn, its reach round it from its point included. Copies go in an
  `arc` (it gives a step), not a `circle`.
- A blind hole is no deeper than the tab holds under its mouth: on through
  the half-disc and the tab's straight part behind it, until it would come
  out of the tab's side or reach its foot. It goes through the next face,
  through everything or up to a face as from any round side. **Right
  through** (revision 28, step 4), it goes past the end's axis and on until
  it is out of the tab's far flat side all across: in the tab's section
  across its thickness, the farther of its edges' lines, `R + R / sin(a) +
  r cot(a)` at `a` from its tip. Where it would reach the tab's foot
  first (near its tip), it goes on down the tab, through its foot and what
  the tab stands on, where all of it reaches the foot within the tab
  (`behind |tan(a)|` off its middle where its axis does, `r / cos(a)`
  either way along its lean, within the end's radius): along its axis to
  the foot's plane, `(behind + R cos(a)) / cos(a)`, then on through the
  flat face's material as a leaning cut right through it goes, `(T + r
  sin(a)) / cos(a)` through a slab `T` thick (revision 28, step 4); a
  keyway or a pocket so too, `r` its half size round the end. Some of it
  out of the tab's side and some down it waits, for now; out of what the
  tab stands on under what stands there is asked about.
- Holes, keyways and pockets (slot.md, pocket.md, "Round a side"), bosses
  and posts go on it, for now; a turned tab's end takes them as with the tab
  upright, turned with it.

## On a ball's surface

On a ball's or a dome's curved surface (sphere.md, its `surface` face;
schema 1.6), an item is placed by a **latitude** and an **angle round its
pole**:

- **Its pole** is the way the ball stands: +z for the first body (a dome),
  the way the face it stands on faces for one standing on a face. Its
  **equator** is the circle square to it through the ball's centre: a
  dome's rim, or where a whole ball standing on a face meets it.
- **`place.latitude`** is how far from the equator towards the pole, in
  degrees: 90 is the pole, 0 the equator. None is 90, an assumption.
- **`place.angle`** is how far round the pole, from the first of the
  reference axes towards the second, as round a side whose axis is the
  pole's (about z: from +x towards +y). None is 0, an assumption where it
  matters (not at the pole).
- The item's **point** is on the surface there, its **direction** the way
  out along the ball's radius. A hole goes in against it, its depth from
  its point; a boss or a post stands out along it, its height from its
  point, its foot following the ball's curve. A post's length runs round
  the pole (east), its width along the meridian.
- It is placed as at the pole, then turned about the ball's centre, down to
  its latitude and round to its angle; a boss's or a post's far face and
  its sides, from its point out, take things, placed on as with it at the
  pole, then moved with it (revision 28, steps 1 and 3), a tube's bore, and
  a ball's or a dome's surface and a cone's side as one standing on a face
  (its forty-fourth and forty-fifth parts). A hole right
  through its far face, on its axis, goes through its height to the ball
  and on as a hole there along that axis goes (below; on a hollowed ball,
  into its hollow), on a cone so too (revision 28, step 4); off its axis,
  or through what stands on it, it waits, for now. Its
  edges, its joint with the ball and a hole's mouth are rounded or
  chamfered as edges.md, "Round a side, and on a ball's surface or a cone's
  side", says.
- A `circle` or an `arc` of copies goes round the pole at its latitude.
- What it covers must stay on the surface: above a dome's rim, above a
  standing ball's equator (below it is what it stands on). A hole goes right
  through a ball standing on nothing, across it; through a dome, along its
  axis through the dome's centre on its flat face, until it is out of that
  face all across, `R + r cot(latitude)` in; through a dome standing on a
  flat face, on through that face's material from the dome's centre, as a
  leaning cut right through it goes (tilted from the face's normal by
  `90 - latitude`), until its whole circle is past it: `R + (T + r
  cos(latitude)) / sin(latitude)` on a slab `T` thick, where the material
  under all it crosses is the same (revision 28, step 4). Through a whole
  ball standing on a flat face, alike, its lower half in that face (or out
  of its far side, a face thinner than its radius: sphere.md), the hole's
  axis through the centre a radius on in the ball and every other line of
  it less: `R + max(R, (T + r cos(latitude)) / sin(latitude))`. Coming out
  under what stands on that face, or on the far face of what it stands on,
  is asked about; right through a ball standing on nothing, coming out
  under what stands on its surface across it (the cap its mouth's is,
  about the point across), so too (its fifty-fifth part). Otherwise it has a depth no more than the material under it, or goes
  through the next face, through everything, or up to a flat face square to
  it (sizes.md).
- On a hollowed ball's or dome's surface (shell.md), its wall is the
  material under it: what goes there is placed only where all of it is over
  the hollow, every line of it along its axis meeting the hollow's sphere
  (`R - t` round the centre) above a sealed dome's floor (its line nearest
  the rim, `r` off its axis, meets it `sin(latitude) sqrt((R - t)^2 - r^2)
  - r cos(latitude)` over the flat face; near the rim it would meet the
  floor or the wall over it first, and waits, for now). A hole there is
  blind, no deeper than the wall on its axis, `t`, or right through into
  the hollow all across, `R - sqrt((R - t)^2 - r^2)`; a boss's or a post's
  foot is in the wall, and a hole right through its far face goes on into
  the hollow so (revision 28, step 4).
- A cut there is cut from the plane touching the ball at its point,
  flush with it there only: round its mouth, between that plane and the
  surface, it would take what stands there too, a sliver no thicker than
  the surface falls away under its mouth. Its mouth under what stands on
  the surface, made before it (their caps, each within its reach of its
  axis, overlapping), is asked about: the cut made first, what stands
  there standing over it as on a flat face, or the two apart (revision 28,
  step 4's fifty-fifth part).
- A pocket goes there too, its outline on the plane touching the ball at
  its point, its length round the pole and its width along its meridian,
  in along the ball's radius to a flat floor (pocket.md, "On a ball's
  surface"; revision 28, step 4). A slot so too, along its meridian
  where it runs along the pole's axis, round the pole where along either
  other (slot.md, "On a ball's surface").
- A rib or a tab stands there as a post does, its foot following the
  ball's curve; what it runs along named so (rib.md, tab.md; revision 28,
  step 4's twenty-ninth part). A block so too, a cylinder, a tube, a
  cone or a dome as a boss does (block.md, cylinder.md, tube.md, cone.md,
  sphere.md; its thirtieth, thirty-second and thirty-third parts), a ball
  centred on its point, its lower half in the ball (what of it is outside
  the ball is joined to it: it fills no hollow of it), an extrusion as a
  block does, its outline along the axes a flat face facing the ball's
  pole has, then moved (extrusion.md; its thirty-fourth part), and a
  revolution as a cylinder does (revolution.md; its thirty-fifth part).
- Only holes, pockets, slots, bosses, posts, ribs, tabs, blocks,
  cylinders, tubes, cones, balls, extrusions and revolutions go on a
  ball's surface, for now.

## On a cone's side

On a cone's tapered side (cone.md, its `side` face; item 3b's third step,
no schema change), an item is placed as round a round side: by a position
along the cone's axis and an angle round it.

- **Along the axis** and **the angle** are as on a round side (above): the
  axis is the cone's, measured from its ends; the angle from the first of
  its reference axes towards the second. None is halfway along, and 0
  degrees, assumptions.
- The item's **point** is on the side there. Its **direction** is the
  side's normal: out along the radius through the point, leaned towards the
  cone's narrower end by the cone's half angle (square to the side). A hole
  goes in against it, its depth from its point; a boss or a post stands out
  along it, its height from its point.
- A standing feature's length runs round the cone and its width up its
  slope. It is placed as at the frame axis at or below its angle, standing
  out along the radius there, then leaned with the slope about the line
  through its point round the cone, then turned with the side about its
  axis by the rest; its far face and its sides, from its point out, take
  things, placed on as with it there, then moved with it, a tube's bore,
  and a ball's or a dome's surface and a cone's side as one standing on a
  face (revision 28, steps 2 and 3; step 4's forty-fourth and forty-fifth
  parts). Its foot is carried
  into the cone twice as far as the side falls away under its farthest
  reach from its point, there where the cone is narrowest under it (the
  side's curve round it, square to its slope, has that radius over the
  cosine of the half angle), and all of it stays in the cone: measured
  from an end to its edge, its width up the slope counts as far along the
  axis as it reaches there.
- A `circle` or an `arc` of copies goes round the axis at its place along
  it.
- What it covers must stay on the side, short of the cone's ends; it must
  be narrower than the cone where it is; and a blind hole is no deeper
  than the least material under its mouth (the cone is convex, so that is
  at its rim, where the far side or an end comes first).
- A hole **right through** a cone's side goes in until it is out of the
  cone all across. In the plane through its point and the cone's axis its
  lines go furthest (the cone is convex, and the same either side of that
  plane); each starts on the side (the plane touching a cone touches it
  all along its slope) and leaves by the far side or an end, a straight
  function of where up the slope it starts, so the most of those is at an
  edge of the hole or where the far side and an end change over: that is
  its depth. It comes out of the cone's far side, or a free end; or on
  through the end the cone stands on, where all of it leaves the cone so
  (the ellipse its circle crosses that end's plane in, `r / cos` along its
  lean from where its axis does, `cos` its tilt's from the face's normal,
  within the end's circle): along its axis to that plane, then on through
  the flat face's material as a leaning cut right through it goes, `(T +
  r sin) / cos` through a slab `T` thick (revision 28, step 4). Some of it
  out of the far side and some on through that end waits, for now
  (through the next face or through everything is how). Out of a free end
  under what stands there, or out of what it stands on under what stands
  there, is asked about; and out of its far side under what stands there
  (its axis comes out `2 rho q / (1 - k^2)` in, `rho` the radius at its
  point, `k` how fast the radius grows along the axis and `q` the root of
  `1 + k^2`, its mouth there drawn out to `r q^2 / (1 - k^2)`: its
  fifty-fifth part).
- A cut there is cut from the plane touching the side along its slope
  through its point, flush with it along that line only: its mouth under
  what stands on the side, made before it, is asked about, as on a ball's
  surface (above; its fifty-fifth part).
- On a hollowed cone's side (shell.md, "cone"), its wall is the material
  under what is cut there, which goes only where all of it is over the
  hollow: in the plane through its point and the axis the hollow's side is
  parallel to the cone's, `t` in, so a cut's lines there meet it `t` in,
  `t sin` of the half angle on along the axis, its edges up and down the
  slope the farthest along it; within the hollow's stretch along the axis,
  clear of its ends' walls (nearer an end it waits, for now). A blind cut
  there is no deeper than `t`; right through, it goes into the hollow all
  across, as far as the most of its lines' ways in (off that plane they
  meet it a little deeper; the most is on its rim). What stands there has
  its foot in the wall, and a hole right through its far face on its axis
  goes on into the hollow so (revision 28, step 4).
- A pocket goes there too, placed as a standing feature is, its outline on
  the plane touching the side along its slope through its point, its length
  round the cone and its width up its slope, in square to that plane to a
  flat floor (pocket.md, "On a cone's side"; revision 28, step 4).
- A slot goes there too, as a pocket does, up its slope where it runs
  along the cone's axis, round the cone where along either other (slot.md,
  "On a cone's side").
- A rib (a fin up its slope, or round it) or a tab stands there as a post
  does (rib.md, tab.md); a block so too, a cylinder or a tube as a boss
  does (block.md, cylinder.md, tube.md), a ball centred on its point, a
  dome as the ball it is half of, its foot following its curve
  (sphere.md), an extrusion as a block does (extrusion.md), a revolution as
  a cylinder does (revolution.md), a cone as a cylinder, its foot following
  its taper where that meets the side all round, where it is narrowest
  (cone.md), a revolution whose side or bore slopes away from its -end so
  too (revolution.md); not one curling out from its -end, its rim along
  it, which would touch the side along its slope.
- Only holes, pockets, slots, bosses, posts, ribs, tabs, blocks,
  cylinders, tubes, cones, balls, extrusions and revolutions go on a
  cone's side, for now.

## Concentric

`concentric` with an item puts this item's centre on that item's axis, where
the axis passes through the face. That item's axis (the direction it stands
out along, or cuts in along) must be at right angles to the face. With
several copies of either:

- concentric with the item it is on: each copy of the host takes one, on its
  own axis;
- one host copy: one copy on the axis of every copy of the other item;
- one copy of the other item: one copy on each host copy, on that one axis;
- the same number of each: copy n with copy n;
- otherwise it is a fault: the spec must say which goes with which.

`concentric` gives no position along the axes, and no pattern.

## Patterns

A pattern makes copies. Every pattern also takes `each`, how many copies
stand at each of its points: only one, for now. Positions along an axis that
a pattern itself fixes (both axes for `corners`, the `ends` axis for `ends`)
are a fault.

Where the copies go along each axis of the face:

- **centred, offset, or none:** the pattern's **centre** is where the
  position puts it;
- **from an edge** (`side`): a `row`, `grid` or `rectangle` is measured to
  its **nearest copy** along that axis, its centre or its near edge as `to`
  says, as a brief means "the first hole 5 mm from the end"; a `circle` or
  `arc` is measured to the circle's **centre**, and only to its centre.

On a flat face, a pattern's lengths run along the face's axes, named by the
frame axis (`pitch_x` runs along x). Angles are measured on the face from its
first axis towards its second.

### `corners`

One copy at each of the four corners of a rectangular face, centres
`inset_<a>` in from the face's edges along each of its axes `a`: at
(±(half the face's size along its first axis − its inset),
±(half along its second − its inset)) from the face's centre. Only on a
rectangular face.

### `rectangle`

Four copies at the corners of a rectangle `<a>` by `<b>` (the face's axes'
names: `x`, `y`): at (±a/2, ±b/2) from the pattern's centre.

### `ends`

Two copies along `axis`, centres `inset` in from each end of the face along
that axis. Along the other axis they are where the item's position puts
them. Only on a rectangular face.

### `row`

`count` copies in a line along `axis`, `pitch` apart: copy k (from 0) at
(k − (count − 1)/2) × pitch from the pattern's centre.

Round a side: along the side's axis (its `axis` must be that), all at
`place.angle`, placed along the axis as on a flat face: from an end to its
nearest copy, else by its centre. It takes a count and a pitch only.

### `grid`

`count_<a>` × `count_<b>` copies, `pitch_<a>` and `pitch_<b>` apart along
the face's two axes: copy (i, j) at
((i − (count_a − 1)/2) × pitch_a, (j − (count_b − 1)/2) × pitch_b) from the
pattern's centre.

### `circle`

On a flat face: `count` copies equally spaced round a circle of `diameter`
about the pattern's centre, the first at `start` (0 degrees when not given,
an assumption), measured from the face's first axis towards its second;
copy k at start + k × 360/count degrees.

Round a side: `count` copies equally spaced round the side, the first at
`place.angle`. It takes only a count.

### `arc`

As a circle, but copies are `step` degrees apart rather than spread over the
whole turn ("two holes 90 degrees apart"): copy k at start + k × step. Round
a side it takes a count and a step, the first at `place.angle`.

## Copies and the order they are numbered in

Copies are numbered in the order they are made: every copy on the host's
first copy, then every copy on its second, and so on. On one host, a
pattern's copies come in this order:

- `corners`, `rectangle`: (−, −), (−, +), (+, −), (+, +), by the face's
  first axis and then its second;
- `ends`: the minus end, then the plus end;
- `row`: from the minus end of the row;
- `grid`: along the second axis for each step along the first,
  starting at the minus corner;
- `circle`, `arc`: by angle, from the first.

## Counts

An item's `count` is how many there are in the whole part. It says nothing
about where they are: it must equal the number of copies the placement
makes, or the draft is turned back (or, when the brief itself gives a count
and a pattern that disagree, you are asked).

## When it doesn't fit

Nothing is quietly moved to make it fit. Each of these is a question for
you, a fault the spec writer fixes, or a CAN'T, with the numbers that cause
it:

- a cut or a standing feature that doesn't lie wholly on its face (on a
  ring, a cut may instead cover the whole central opening: a recess round
  the bore's end, as a counterbore is);
- a cut whose outline touches the face's edge at a point from inside: a
  hole against a plate's side, or a disc's rim, or a ring's bore. The
  material between them is pinched to nothing there, an edge on which the
  part meets itself, which no kernel builds soundly. A straight side lying
  along the edge only opens the cut there (a rebate, a groove right across,
  a square-ended slot along the edge), and is no pinch; a round end meeting
  the edge just where such a side ends (a round-ended slot along the edge,
  a rounded corner of a pocket there) leaves a knife edge, the wall growing
  from nothing, and is asked about too;
- a cut right through its body that comes out under something standing on
  the face across from it: through is through the body it is cut into, so
  what stands over its far mouth closes it (a hole drilled up through a
  plate under a boss ends in the boss). Drill it from the top of what
  stands there instead, through both, or give its depth. Inside a tube's
  bore it comes out into the bore, which is open. Right through a standing
  item's far face, leaning or not, and on through what it stands on, it
  comes out of the face across from that one: what stands there over it
  is asked about alike, and so right through a dome from its flat face,
  coming out of its surface under what stands there (V2-stage4b-0c.md 3.5,
  revision 28, step 4's fifty-fourth part), right through a whole ball or
  a cone's side, coming out across it under what stands there (its
  fifty-fifth part);
- a cut on a ball's surface or a cone's side whose mouth runs under what
  stands there, made before it: cut from the plane touching it at its
  point, it would take a sliver off that one's foot (its fifty-fifth
  part; each outline as it lies, seen along the cut's axis: its
  fifty-eighth);
- a cut right across a side of what stands on a face (a post, a rib, a
  block on a block), square to the way it stands, and through it: what is
  beyond it, out to its far end, is held by nothing where nothing stands
  on it but on its far end, and the part is in two, at its foot too; at
  its far end it takes that end away, leaving it only shorter, and is
  asked about, as at a body's end. Up its height, a slit, each side still
  stands on its foot (its fifty-fifth part);
- a body that doesn't meet the face it stands on;
- copies of a cut or a standing feature that overlap or land on each other,
  or, round, just touch (the material between them nothing along a line:
  V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-fourth part)
  (copies of a body may overlap: they join, but round ones just touching,
  their outlines tangent, meet along a line where the part meets itself,
  and are asked about: V2-stage4b-0c.md 3.5, revision 28, step 4's
  fifty-seventh part; one all within its others, none of which holds it
  alone, is lost in them, and asked about: its fifty-eighth part, and one
  on another at the same place: its sixtieth; holes
  round a side may meet at its axis, as
  cross-drilled holes do, and holes on a ball's surface at its centre, but
  not at their mouths);
- a cut that runs off its face, or a blind one deeper than the material
  under it;
- something standing wholly over a cut's mouth, or a cut that takes away all
  that something stands on: nothing would hold it up.
