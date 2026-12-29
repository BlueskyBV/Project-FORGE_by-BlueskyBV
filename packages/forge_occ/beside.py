"""The second kernel asked in a process of its own, beside the rest of a build (V2-stage4b-0d1.md, 5).

Holding the two kernels' parts together (:func:`~forge_occ.agreement.agree`)
is as long as writing and judging a part's three files, and neither waits
for the other. So ``forge build``, alone on a machine of two cores or more,
has it done in a process of its own while it does the files. The process is
started with the build, and is ready (its libraries read, which takes it
some seconds) by the time there is a part to ask it of.

The process makes the exact part again from the same document, as the build
made it (a part's steps are deterministic: V2-stage3.md), and gives back
what it found with a digest of the part it held. Only the same part's
answer counts: where the digest is another's, or the process gave no
answer (an error of its own among them), there is none here, and the
caller asks in its own process.
"""

from __future__ import annotations

import contextlib
import hashlib
import subprocess
import sys
import threading
from typing import Any

from OCP.collections import (
    IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher as IndexedMap,
)
from OCP.TopExp import TopExp

from .bounded import _receive, _send

__all__ = ["SecondKernel"]


def _digest(shape: Any) -> str:
    """The exact part's own: of a copy, its faces', edges' and vertices' marks that OpenCascade's checker went over them
    cleared (writing a STEP file clears them on the part)."""
    from .occt import copy, to_bytes

    held = copy(shape)
    every = IndexedMap()
    TopExp.MapShapes_s(held, every)
    for k in range(1, every.Extent() + 1):
        every.FindKey(k).Checked(False)
    return hashlib.sha256(to_bytes(held)).hexdigest()


class SecondKernel:
    """The process: asked once (:meth:`ask`), and its answer waited for (:meth:`answer`)."""

    def __init__(self) -> None:
        # It finds Forge where this process does: its own path given it, not read from the environment.
        code = "import sys; sys.path[:0] = sys.argv[1:]; from forge_occ.beside import serve; serve()"
        self._found: Any = None
        self._mine: str | None = None
        self._process: subprocess.Popen[bytes] | None = None
        try:
            self._process = subprocess.Popen(
                [sys.executable, "-c", code, *[p for p in sys.path if p]],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            )  # fmt: skip
        except OSError:
            return
        self._reader = threading.Thread(target=self._read, daemon=True)
        self._reader.start()

    def ask(self, document: Any, component: str, shape: Any | None, threads: int = 1) -> None:
        """The two kernels' parts of the document held together, from now on, by so many threads; ``shape``: the exact
        part as this process made it, None where it hasn't."""
        if self._process is None:
            return
        self._mine = None if shape is None else _digest(shape)
        assert self._process.stdin is not None
        try:
            _send(self._process.stdin, (document.to_json(), component, threads))
        except OSError:  # gone
            self.stop()

    def _read(self) -> None:
        process = self._process
        assert process is not None and process.stdout is not None
        self._found = _receive(process.stdout)

    def answer(self) -> Any:
        """The :class:`~.agreement.AgreementReport`; None where it gave none, or another part's."""
        if self._process is None:
            return None
        self._reader.join()  # it reads one answer, or that there is none
        self.stop()
        if self._found is None:
            return None
        digest, found = self._found
        return found if self._mine is None or digest == self._mine else None

    def stop(self) -> None:
        """The process ended, its answer no longer wanted."""
        process, self._process = self._process, None
        if process is None:
            return
        process.kill()
        process.wait()
        self._reader.join()
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                with contextlib.suppress(OSError):
                    stream.close()


def serve() -> None:
    """The process: one question answered on what was its standard output, OpenCascade's own messages sent nowhere."""
    import os

    sink = os.fdopen(os.dup(1), "wb")
    nowhere = os.open(os.devnull, os.O_WRONLY)
    os.dup2(nowhere, 1)
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115 - the process's for its whole life

    from forge_checks import compiled
    from forge_ir.v2 import DocumentV2

    from .agreement import agree
    from .backend import OccBackend

    OccBackend()
    asked = _receive(sys.stdin.buffer)
    if asked is None:
        return
    text, component, threads = asked
    compiled.threads(threads)
    document = DocumentV2.from_json(text)
    exact = OccBackend().build(document, component)
    _send(sink, (_digest(exact.shape), agree(document, component, exact=exact)))
