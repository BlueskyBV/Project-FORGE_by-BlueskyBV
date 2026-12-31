# shell

Status: **draft, for your approval.**

Hollows a body, leaving walls: a change to another item.

## The shape

The body (`of`) is hollowed out, leaving each of its faces as a wall made
inward from it. The body is first made with the roundings and chamfers of
its own edges that border no open face ([frame.md](frame.md)), and the walls
follow them; the edges of the open faces' rims are rounded after.

The **hollow** is every point of the body that is at least its wall's
thickness from each of the body's closed faces:

- each face's wall is `thickness` thick, a rounding's or a chamfer's face
  included;
- the **floor**, the wall opposite an open face, is `floor` thick when the
  shell gives one;
- a face left `open` has no wall: it is not one of the closed faces, so the
  hollow runs out through it.

So, by kind:

- **block:** the hollow is a box, each of its six sides in from the block's
  side by that wall's thickness. An open box with its `+z` open is a tray,
  its `-z` wall the floor. Where the block's edges are rounded, the hollow's
  corners are rounded by the rounding's radius less the wall's thickness, and
  are sharp where that is nothing or less; where they are chamfered, the
  hollow's corners are bevelled to keep the wall's thickness. (So it is with
  one thickness all round. Where the floor is thicker or thinner than the
  walls, a rounded floor edge's corner is what the distances above leave:
  the floor ends where the rounding meets it. Forge doesn't make that yet,
  and says so before anything is built.)
- **cylinder:** the hollow is a cylinder `thickness` in from the side, its
  ends in from the +end and -end by their walls' thickness (none where
  open; `floor` opposite an open end).
- **cone**: the hollow is a cone of its own, its side
  `thickness` in from the cone's square to it, so its radius at a height
  is the cone's there less `thickness` times the side's slant over the
  cone's length; its ends in from the +end and -end by their walls'
  thickness (none where open; `floor` opposite an open end). A cup wider
  at its rim is a cone open at its +end with a floor; a funnel, open at
  both. Its ends take what an end takes, the wall under them; its side
  takes what a cone's side takes where all of it is over the hollow, its
  wall the material under it, a cut right through going into the hollow
  ([place.md](place.md), "On a cone's side"; revision 28, step 4); an
  open end's rim takes what a face takes ("The rim"); its inside takes
  nothing yet, and its edges aren't rounded or bevelled yet. Its side wall is measured square to its side
  (wall.py). A cone that comes to a point (a party hat) has a hollow that
  does too, below it by `thickness` times the side's slant over the base's
  radius; only its -end can be left open, and it has no `floor` (nothing is
  opposite that end but the point).
- **sphere**, whole: the hollow is a ball `thickness` smaller in radius,
  with the same centre, sealed.
- **sphere**, dome: the hollow is every point within `thickness` less than
  the dome's radius of its flat face's centre, and more than its floor above
  the flat face. The floor, its flat face's wall, is `floor` thick
  (`thickness` when no floor is given), or none when the flat face is left
  open.
- A hollowed sphere's curved surface takes what a ball's surface takes
  where all of it is over the hollow, its wall the material under it
  ([place.md](place.md), "On a ball's surface"; revision 28, step 4).

A cut right through a closed wall comes out into the hollow all across its
mouth; one whose mouth runs past the hollow's edge, where more than the
wall is under it, is asked about ([frame.md](frame.md)). Something round
standing in the hollow just touching a wall (a boss in a corner) would meet
it along a line, where the part meets itself: asked about too.

The shell hollows its body alone, never what stands on it. A block turned
in its face (place.md, "Turned in the face") is hollowed as it stands
unturned, its walls, floor and inside faces then turned with it. A block
leaning on its face (place.md, "Leaning on the face") is hollowed as it
stands upright, its floor raised by as much as the face it leans on rises
under the hollow's far side along its lean (its half size along its lean
less its wall there, times tan(`tilt`)), then leaned with it: so its floor
is `floor` thick (or `thickness`) where it is thinnest, measured along its
axis, and thicker back against its lean; its walls, its far face's wall and
its inside faces are leaned with it, and the material under its inside
floor is its own, back along its axis to the face it leans on. A leaning
cylinder is hollowed so too, its floor (its near end) raised by its inner
radius times tan(`tilt`), its inside floor, far end and side leaned with it
(V2-stage4b-0c.md 3.5, revision 26). Left open at its foot, a leaning
body's hollow runs right down to the face it leans on. A block turned and leaning isn't
hollowed yet. A block, a cylinder or a cone standing round a round side,
on a ball's or a dome's surface or on a cone's side (place.md) is hollowed
as it stands on a flat face, its floor its wall above the plane touching
what it stands on at its point: what it stands on is under that plane all
round, and its foot, carried below, is solid (V2-stage4b-0c.md 3.5,
revision 28, step 4's thirty-sixth part). It has no foot there to leave
open; its far face, closed, takes things over its wall; its inside and
an open end's rim take things as on a flat face, placed on as it stands
upright and moved with it, but nothing right through its floor: its foot,
carried below it, is solid (revision 28, step 4's forty-sixth part). A
ball or a dome standing so isn't hollowed yet: its hollow would reach
below that plane. Tubes are hollow already, and other kinds can't be
hollowed, for now.

## Fields

### `of`

The body to hollow: a block, a cylinder, a cone or a sphere.

### `thickness`

The thickness of its walls.

### `open`

The faces left open, with no wall; none for a sealed hollow. A block may
leave open any of its six faces, a cylinder or a cone its ends, a dome its
flat face; a whole ball none.

### `floor`

A different thickness for the floor, the wall opposite an open face; for a
dome, its flat face's wall. A block or cylinder with no open face opposite
a wall has no floor.

## Faces

None of its own: the body it hollows gains its inner faces (see the body's
page).

## The rim

A face the shell leaves open is the hollow's mouth, and keeps its rim: the
face less the mouth.

- A cylinder's or a cone's open end, or a dome's flat face, keeps a ring,
  its outer radius the end's and its inner the hollow's there (`thickness`
  less; a cone's side wall is `thickness` square to its slope, so a little
  more across its end).
- A block's open face keeps a frame, its outer edges the face's and its
  inner ones as far in as each wall is thick there (`thickness`, or `floor`
  opposite an open face), its mouth's corners as the hollow has them (round
  or bevelled, where the hollow follows an edge rounded before it). Where a
  wall beside it is open too, the mouth runs out there, and what is left is
  the ends of the walls that stand: a U, an L, or two strips. With one wall
  left, its end is a rectangle of its own.

Under the rim is the wall, all the way down, sloping or curving as the
body's side and its hollow do (and, standing on a face, what is under it
there, as under that face before it was hollowed); under a leaning body's
rim, its wall back along its axis to the face it leans on. It takes what a
face takes: a hole into the wall, or right through it and out of its other
end or its side, a circle or a row of them, a boss. A pocket may go into
the wall alone, or cover all of the mouth (a rebate for a lid:
[pocket.md](pocket.md), "Over a hole"); a cut that reaches partway into
the mouth, or lies wholly in it, is asked about. Positions on a rim are the
face's, from its centre and its outer edges; on a lone wall's end, that
rectangle's. A turned, leaning or standing body's rim is as it stands
upright, moved with it; the sides of a leaning one take nothing in the band
along their foot, open or not.

## Edges

None.

## Checked as

Exact.
