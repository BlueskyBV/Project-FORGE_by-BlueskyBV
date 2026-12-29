"""A rounding tried first where it can't hold the build up, nor end it (V2-stage4b-0c.md 3.5, revision 28, step 4's
fifty-seventh and seventy-eighth parts).

OpenCascade's fillet can end the process it is called in: rounding the rim
of a pocket right through a ball, crossed by a slot, it read memory that
wasn't its own, and the whole build died with it. So every rounding is
tried in a worker process first (:data:`FIRST` seconds at the most) and
made here only once it has ended there: one the worker died on is one
OpenCascade can't make, and the item's other ways are tried.

Where OpenCascade holds a fillet or a chamfer only loosely, it is made again
with its surfaces and curves approximated closer (``make._CLOSER``). That
retry may run without end: the bevel of a rod's joint over a rod's end's
rim, made so, never finished, and nothing in this process can stop
OpenCascade once it is called. So the retry is tried first in a worker
process: the shape sent as OpenCascade's own bytes, its edges named by
their middles. Where the worker answers within the bound (:func:`bound`),
the retry is made here only where it will be kept (made, and closer than
the first): the same input, so it ends as it did there. Where the worker
doesn't answer in time, it is stopped and the retry left out, as one not
made. Where no worker can be had, the retry is made here, as before.

A boolean OpenCascade warned of or couldn't do is tried again on its solids
remade (``make.REMADE``), and there too it has died: a rod standing in a
tube's bore on a block, joined to them on copies it was free to change (a
fuzz's: V2-stage4b-0c.md 3.5, revision 28, step 4's eighty-third part). So
each such try is made in the worker first (:func:`survived`), and here only
where it came to something there.

The worker is one process for the whole run, started when first wanted,
reading requests on its standard input and answering on its standard
output, each a length and a pickle (between this process and its own
child alone).
"""

from __future__ import annotations

import math
import pickle
import queue
import struct
import subprocess
import sys
import threading
from collections.abc import Sequence
from dataclasses import dataclass
from typing import IO, Any

#: The least time a retry is given (s), however quick the first rounding was.
FLOOR = 60.0
#: The most time a rounding's first try is given (s).
FIRST = 600.0
#: How many times the first rounding's own time a retry is given, where that is more.
TIMES = 100.0
#: What the worker's process ending before it answers is read as.
_GONE = "gone"
#: How near (mm) an edge's middle in the worker must be to the one asked for.
_NEAR = 1e-7


def bound(first: float) -> float:
    """The time a retry is given, the first rounding having taken ``first`` seconds."""
    return max(FLOOR, TIMES * first)


@dataclass(frozen=True)
class Tried:
    """A rounding tried in the worker: whether it ended within its bound, and if so whether OpenCascade made it and how
    loosely it holds what it made; if not, whether the worker ``died`` on it."""

    finished: bool
    done: bool = False
    tolerance: float = math.inf
    died: bool = False


class _Worker:
    def __init__(self) -> None:
        # The worker finds Forge where this process does: its own path given it, not read from the environment.
        code = ("import sys; sys.path[:0] = sys.argv[1:]; from forge_occ.bounded import serve; serve()")
        self.process = subprocess.Popen(
            [sys.executable, "-c", code, *[p for p in sys.path if p]],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
        )  # fmt: skip
        self.answers: queue.Queue[Any] = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self) -> None:
        stream = self.process.stdout
        assert stream is not None
        while True:
            found = _receive(stream)
            self.answers.put(found)
            if found is None:
                return

    def ask(self, request: Any, limit: float) -> Any:
        """The worker's answer to ``request``; None where it gave none within ``limit`` seconds (it is stopped),
        :data:`_GONE` where it ended without one."""
        stream = self.process.stdin
        assert stream is not None
        _send(stream, request)
        try:
            found = self.answers.get(timeout=limit)
        except queue.Empty:
            return None
        return _GONE if found is None else found

    def stop(self) -> None:
        self.process.kill()
        self.process.wait()


_worker: _Worker | None = None
_lock = threading.Lock()


def tried(shape: Any, chosen: Sequence[Any], sizes: Sequence[float], bevel: bool,
          params: tuple[float, float, float, float, float, float] | None, limit: float) -> Tried | None:  # fmt: skip
    """A rounding with ``params`` (None: OpenCascade's own) tried in the worker, cut off after ``limit`` seconds; None where it
    couldn't be tried there (no worker, or its edges not found on the shape it read)."""
    global _worker
    from .occt import to_bytes

    request = (to_bytes(shape), [_middle(e) for e in chosen], list(sizes), bevel, params)
    with _lock:
        try:
            if _worker is None or _worker.process.poll() is not None:
                _worker = _Worker()
            answer = _worker.ask(request, limit)
        except OSError:
            _worker = None
            return None
        if answer is None or answer == _GONE:  # no answer in time, or the worker gone: made afresh when next wanted
            _worker.stop()
            _worker = None
            return Tried(False, died=answer == _GONE)
    if answer == "unmatched":
        return None
    done, tolerance = answer
    return Tried(True, bool(done), float(tolerance))


def survived(kind: str, arguments: Sequence[Any], tools: Sequence[Any], also_allowed: frozenset[str],
             parts: int) -> str | None:  # fmt: skip
    """Why a boolean on its solids remade (``make._on_remade``) isn't to be made here, tried in the worker first: what
    refused it there, or that it died of it, or ran past :data:`FIRST`; None where it was made there, or couldn't be
    tried."""
    global _worker
    from .make import compound
    from .occt import to_bytes

    request = ("boolean", to_bytes(compound([*arguments, *tools])), len(arguments), kind, sorted(also_allowed), parts)
    with _lock:
        try:
            if _worker is None or _worker.process.poll() is not None:
                _worker = _Worker()
            answer = _worker.ask(request, FIRST)
        except OSError:
            _worker = None
            return None
        if answer is None or answer == _GONE:
            _worker.stop()
            _worker = None
            return "OpenCascade died making it so" if answer == _GONE else f"OpenCascade ran past {FIRST:g} s making it so"
    return None if answer is True else str(answer)


def _again_boolean(request: Any) -> Any:
    """The worker's try of a boolean on its solids remade: True where it was made, or why it wasn't."""
    from OCP.TopoDS import TopoDS_Iterator

    from .make import _on_remade
    from .occt import from_bytes

    _, data, count, kind, also_allowed, parts = request
    whole = from_bytes(data)  # kept: the iterator only points into it
    shapes, each = [], TopoDS_Iterator(whole)
    while each.More():
        shapes.append(each.Value())
        each.Next()
    try:
        _on_remade(kind, shapes[:count], shapes[count:], frozenset(also_allowed), parts)
    except Exception as error:  # refused, or OpenCascade's own failure
        return str(getattr(error, "message", error)) or type(error).__name__
    return True


def _middle(edge: Any) -> tuple[float, float, float]:
    from OCP.BRepAdaptor import BRepAdaptor_Curve

    curve = BRepAdaptor_Curve(edge)
    p = curve.Value((curve.FirstParameter() + curve.LastParameter()) / 2)
    return (p.X(), p.Y(), p.Z())


def serve() -> None:
    """The worker: each request answered in turn, until its input ends. Its answers go out on what was its standard
    output, OpenCascade's own messages (which it writes there) sent nowhere."""
    import os

    sink = os.fdopen(os.dup(1), "wb")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - the worker's for its whole life

    from forge_numeric import scalar as fs

    from .make import _rounder
    from .occt import edges, from_bytes, loosest_tolerance

    source = sys.stdin.buffer
    while True:
        request = _receive(source)
        if request is None:
            return
        if request[0] == "boolean":
            _send(sink, _again_boolean(request))
            continue
        data, middles, sizes, bevel, params = request
        shape = from_bytes(data)
        found = [(e, _middle(e)) for e in edges(shape)]
        chosen = []
        for want in middles:
            near = [e for e, m in found if fs.dist(m, want) <= _NEAR]
            if len(near) != 1:
                break
            chosen.append(near[0])
        if len(chosen) != len(middles):
            _send(sink, "unmatched")
            continue
        try:
            maker = _rounder(shape, chosen, sizes, bevel, params)
            done = bool(maker.IsDone())
            answer = (done, loosest_tolerance(maker.Shape()) if done else math.inf)
        except Exception:  # OpenCascade's own failure: not made
            answer = (False, math.inf)
        _send(sink, answer)


def _send(stream: IO[bytes], message: Any) -> None:
    data = pickle.dumps(message)
    stream.write(struct.pack("<Q", len(data)) + data)
    stream.flush()


def _receive(stream: IO[bytes]) -> Any:
    head = stream.read(8)
    if len(head) < 8:
        return None
    (size,) = struct.unpack("<Q", head)
    data = stream.read(size)
    if len(data) < size:
        return None
    return pickle.loads(data)  # its own parent's, or its own child's
