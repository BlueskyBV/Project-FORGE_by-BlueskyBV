# thread

Status: **draft, for your approval.**

An outside thread on a round rod or boss: a change to another item.

## The shape

The rod's round side is cut, over the threaded length, into an ISO metric
thread (ISO 68-1, 60 degrees):

- its major (outside) diameter is the rod's diameter, which should be the
  designation's nominal size (an M8 thread on an 8 mm rod);
- its pitch is the designation's: the coarse pitch from the table for a
  plain size (M8 is 1.25 mm), or the pitch it names (M8x1);
- the thread's depth, from the major diameter to the minor, is the basic
  profile's: 5/8 of the height of the sharp 60 degree triangle
  (0.541 × pitch);
- it winds right-handed or left-handed, as `hand` says;
- it runs `length` from the free end (the +end of a rod or boss), or along
  the whole length when no length is given (on a rod standing round a side,
  on a ball or on a cone, its foot carried into it, to a hair short of its
  foot: where it ends is the build's);
- an end it reaches that is chamfered or rounded is so before the thread is
  cut (the rounding listed before the thread: made in the spec's order,
  frame.md); listed after it, it would bevel the thread's own end, which
  isn't made, and the spec is sent back to be put in order; so too the rim
  of what is cut into the rod's side where it is threaded (a hole across
  it), rounded or bevelled;
- on a rod leaning on its face (place.md, "Leaning on the face"), along its
  lean, and clear of its foot: where its side meets the face's plane, up to
  its radius times the tangent of its lean from its point, is no thread's;
  a thread reaching there (all of it, where no length is given) is a CAN'T;
- what is cut into the rod over the threaded stretch (a hole across it, a
  pocket in its side, letters in its end) is cut into the thread too: the
  thread is held to its profile where nothing else is;
- what else's material is where the groove is cut (a boss standing round
  the rod's side, the wall of a bore a peg's foot is carried into) would be
  cut into too: you are asked whether the thread stops short of it, or the
  two stand apart (V2-stage4b-0c.md 3.5, revision 28, step 4's sixty-sixth
  part).
- a groove no wall is left under isn't cut: on a rod hollowed thinner than
  the thread is deep, or with a cut along it (a hole in its end) leaving
  less than that under its side, you are asked for a thicker wall or a
  finer pitch; nor one that runs down into the rounding or the bevel of the
  joint of the rod's own foot, which fills the corner out past its side:
  you are asked to stop it short (its seventy-eighth part).

## Fields

### `of`

The cylinder or boss to thread.

### `designation`

The thread, such as M8, or M8x1 for a fine pitch.

### `length`

The threaded length, from the free end. None: the whole length.

### `hand`

- `right`: right-handed, tightened clockwise.
- `left`: left-handed.

## Faces

None.

## Edges

None.

## Checked as

Bounded: the threaded surface lies between the minor and major cylinders
over the threaded length (where the thread starts round the axis is left
to the build). Then exact: the built thread is held to the basic profile,
wound at its pitch and hand, at the turn it starts at; its pitch, hand,
length and diameters are measured. Its points on what other items make
there (a hole's wall across it) are not the thread's, and are left out; a
rounding or a bevel of its end all within the thread's zone (no bigger than
the thread is deep) is held by face accounting, not measured.
