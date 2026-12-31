# fillet

Status: **draft, for your approval.**

Rounds edges: a change to another item.

## The shape

Each edge of the edge set ([edges.md](edges.md)) is replaced by a round
of `radius`: the surface a ball of that radius sweeps as it rolls along
the edge touching both faces. The round meets both faces tangentially,
`radius` back from where the edge was (for faces at right angles; further
back for faces at a narrower angle).

- On an outside edge it takes away the material between the round and the
  edge.
- On an inside edge (a `joint`, a pocket's floor) it fills the corner
  between the round and the edge.
- Where rounded edges meet at a corner, the rounds run into each other
  smoothly. Where all three edges of a corner of flat faces are rounded by
  one `fillet`, the ball rests in it, against all three faces: its own
  surface is the corner's.

## Fields

### `edges`

Which edges: the item (`of`), its edge set (`which`), and for a `joint`
the item it meets (`where_meets`). Or a rule (`every`, and what narrows it):
every edge of the part so far that meets it. See [edges.md](edges.md) and the
item's own page.

### `radius`

The radius of the round.

## Faces

None.

## Edges

None.

## Checked as

Bounded. Along an edge between two flat faces, or a flat face and a
cylinder (square to it, or leaning on it), the round's surface is known
exactly, and so is the ball in a
corner of three flat faces whose edges one fillet rounds. Where rounds meet
at a corner otherwise, or run out into a face, the made surface must lie
between an inner and an outer limit (an outside round lies between its
chamfer and the sharp corner), and the exact model's radius is measured.
