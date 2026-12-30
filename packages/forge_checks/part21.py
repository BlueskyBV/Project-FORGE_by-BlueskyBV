"""Reading STEP's text (ISO 10303-21, "Part 21"): a file's instances, each parsed when it is asked for.

A STEP file is a header, then a list of instances, ``#12 = CIRCLE('',#13,5.);``:
a number, what it is, and its values: other instances by their numbers,
numbers, strings, ``.T.``, lists, ``$`` for one left out and ``*`` for one
derived. An instance of several types at once is written with each one's own
values between brackets.

What is read is what the file says. A file that can't be read for sure is
refused with its reason (:class:`StepTextError`), never guessed at: an
instance given twice, one named and not there, a value of another kind than
its place asks, more brackets in brackets than :data:`DEEPEST`, text after
the end. Nothing here knows what any instance means
(:mod:`~forge_checks.stepfile` does).

>>> text = "ISO-10303-21;HEADER;FILE_DESCRIPTION((''),'2;1');FILE_NAME('','',(''),(''),'','','');" \\
...        "FILE_SCHEMA(('X'));ENDSEC;DATA;#1=CARTESIAN_POINT('it''s',(0.,-1.5E1,2));ENDSEC;END-ISO-10303-21;"
>>> file = read(text.encode())
>>> file[1].name, file[1].args[0], file.numbers(file[1].args[1], 3)
('CARTESIAN_POINT', "it's", (0.0, -15.0, 2.0))
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

__all__ = ["DEEPEST", "MOST_TEXT", "Derived", "Enum", "Instance", "Ref", "StepText", "StepTextError", "StepUnreadError",
           "Typed", "about", "read"]  # fmt: skip

#: The longest file read: far beyond any part Forge makes.
MOST_TEXT = 1 << 30
#: The most brackets in brackets a value may have.
DEEPEST = 16

_STRING = r"'(?:[^']|'')*'"
#: Comments and strings, for a comment is looked for only outside a string.
_COMMENT = re.compile(rf"({_STRING})|/\*.*?\*/", re.DOTALL)
#: One statement: up to its semicolon, strings passed over whole.
_STATEMENT = re.compile(rf"\s*((?:[^;']|{_STRING})*);", re.DOTALL)
_ASSIGNED = re.compile(r"#([0-9]{1,18})\s*=\s*(.*)", re.DOTALL)
_TOKEN = re.compile(
    rf"\s*(?:(?P<ref>#[0-9]{{1,18}})|(?P<number>[+-]?[0-9]+(?:\.[0-9]*(?:[eE][+-]?[0-9]+)?)?)|(?P<string>{_STRING})"
    r"|\.(?P<enum>[A-Z][A-Z0-9_]*)\.|(?P<name>!?[A-Z][A-Z0-9_]*)|(?P<mark>[(),$*])|(?P<end>$))",
    re.DOTALL,
)


class StepTextError(ValueError):
    """A STEP file that can't be read for sure, and why."""


class StepUnreadError(StepTextError):
    """A STEP file that writes something Forge's reader doesn't read: nothing said against the file."""


def about(number: int, error: Exception) -> StepTextError:
    """An error said of the instance it is about: one that says so already as it is."""
    if isinstance(error, StepTextError) and str(error).startswith("#"):
        return error
    kind = type(error) if isinstance(error, StepTextError) else StepTextError
    return kind(f"#{number}: {error}")


@dataclass(frozen=True)
class Ref:
    """Another instance, by its number."""

    number: int


@dataclass(frozen=True)
class Enum:
    """A value written between points: ``.T.``, ``.MILLI.``."""

    name: str


@dataclass(frozen=True)
class Typed:
    """A value written with its type: ``LENGTH_MEASURE(1.E-07)``."""

    name: str
    args: tuple[Any, ...]


@dataclass(frozen=True)
class Derived:
    """``*``: a value the instance's other values give."""


@dataclass(frozen=True)
class Instance:
    """One instance: its types, each with its own values (one type, but where it is of several at once)."""

    number: int
    types: Mapping[str, tuple[Any, ...]]

    @property
    def name(self) -> str:
        """Its one type; of an instance of several, theirs joined."""
        return " ".join(self.types)

    @property
    def args(self) -> tuple[Any, ...]:
        """Its values, of its one type."""
        if len(self.types) != 1:
            raise StepTextError(f"#{self.number} is of several types: {self.name}")
        return next(iter(self.types.values()))


class StepText:
    """A file's instances by their numbers; its schema's name."""

    def __init__(self, schema: str, written: dict[int, str]) -> None:
        self.schema = schema
        self._written = written
        self._parsed: dict[int, Instance] = {}

    def __len__(self) -> int:
        return len(self._written)

    def __getitem__(self, number: int) -> Instance:
        if number not in self._parsed:
            if number not in self._written:
                raise StepTextError(f"#{number} is named and isn't in the file")
            self._parsed[number] = _instance(number, self._written[number])
        return self._parsed[number]

    def of(self, name: str) -> Iterator[Instance]:
        """Every instance with a type of this name, in the file's order."""
        for number, text in self._written.items():
            if name in text and name in self[number].types:
                yield self[number]

    # --- a value of the kind its place asks --------------------------------------------
    def at(self, value: Any, *names: str) -> Instance:
        """The instance a value names: of one of these types, where any are given."""
        if not isinstance(value, Ref):
            raise StepTextError(f"an instance is named by its number, not {value!r}")
        found = self[value.number]
        if names and not found.types.keys() & set(names):
            raise StepTextError(f"#{value.number} is a {found.name}, where a {' or a '.join(names)} is asked")
        return found

    def number(self, value: Any) -> float:
        """A number, finite."""
        if isinstance(value, Typed) and len(value.args) == 1:
            value = value.args[0]
        if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
            raise StepTextError(f"a number is asked, not {value!r}")
        return float(value)

    def numbers(self, value: Any, count: int | None = None) -> tuple[float, ...]:
        """A list of numbers, as many as ``count`` where it is given."""
        found = tuple(self.number(v) for v in self.many(value))
        if count is not None and len(found) != count:
            raise StepTextError(f"{count} numbers are asked, not {len(found)}")
        return found

    def many(self, value: Any) -> tuple[Any, ...]:
        """A list."""
        if not isinstance(value, tuple):
            raise StepTextError(f"a list is asked, not {value!r}")
        return value

    def yes(self, value: Any) -> bool:
        """``.T.`` or ``.F.``."""
        if value not in (Enum("T"), Enum("F")):
            raise StepTextError(f".T. or .F. is asked, not {value!r}")
        return bool(value == Enum("T"))


def read(data: bytes) -> StepText:
    """The file's instances (see the module's docstring)."""
    if len(data) > MOST_TEXT:
        raise StepTextError(f"the file is longer than {MOST_TEXT} bytes")
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError as error:
        raise StepTextError(f"a STEP file is ASCII: byte {error.start} isn't") from None
    if "/*" in text:
        text = _COMMENT.sub(lambda m: m.group(1) or " ", text)
    statements = _statements(text)
    if next(statements, None) != "ISO-10303-21" or next(statements, None) != "HEADER":
        raise StepTextError("it doesn't begin as a STEP file does")
    schema = None
    for said in statements:
        if said == "ENDSEC":
            break
        header = _instance(0, said)
        if "FILE_SCHEMA" in header.types:
            named = header.args[0] if header.args else None
            if not (isinstance(named, tuple) and len(named) == 1 and isinstance(named[0], str)) or schema is not None:
                raise StepTextError("its header names one schema")
            schema = named[0].split(" ")[0]
    if schema is None:
        raise StepTextError("its header names no schema")
    if next(statements, None) != "DATA":
        raise StepTextError("its header isn't followed by its data")
    written: dict[int, str] = {}
    for said in statements:
        if said == "ENDSEC":
            break
        found = _ASSIGNED.fullmatch(said)
        if found is None:
            raise StepTextError(f"not an instance: {said[:60]!r}")
        number = int(found.group(1))
        if number in written:
            raise StepTextError(f"#{number} is given twice")
        written[number] = found.group(2)
    else:
        raise StepTextError("its data has no end")
    if next(statements, None) != "END-ISO-10303-21" or next(statements, None) is not None:
        raise StepTextError("it doesn't end as a STEP file does")
    return StepText(schema, written)


def _statements(text: str) -> Iterator[str]:
    """What the file says, a statement at a time."""
    at = 0
    while True:
        found = _STATEMENT.match(text, at)
        if found is None:
            if text[at:].strip():
                raise StepTextError(f"text after its last statement: {text[at:].strip()[:60]!r}")
            return
        yield found.group(1).rstrip()
        at = found.end()


def _instance(number: int, text: str) -> Instance:
    """One instance from what is written of it: ``NAME(...)``, or ``( NAME(...) NAME(...) )``."""
    tokens = _tokens(number, text)
    kind, value = next(tokens)
    types: dict[str, tuple[Any, ...]] = {}

    def one(name: str) -> None:
        if next(tokens) != ("mark", "("):
            raise StepTextError(f"#{number}: {name}'s values are between brackets")
        if name in types:
            raise StepTextError(f"#{number} is a {name} twice")
        types[name] = _list(number, tokens, 1)

    if kind == "name":
        one(value)
    elif (kind, value) == ("mark", "("):
        while (held := next(tokens)) != ("mark", ")"):
            if held[0] != "name":
                raise StepTextError(f"#{number}: a type's name is asked, not {held[1]!r}")
            one(held[1])
    else:
        raise StepTextError(f"#{number}: a type's name is asked, not {value!r}")
    if next(tokens)[0] != "end" or not types:
        raise StepTextError(f"#{number}: more is written after its values")
    return Instance(number, types)


def _tokens(number: int, text: str) -> Iterator[tuple[str, str]]:
    at = 0
    while True:
        found = _TOKEN.match(text, at)
        if found is None:
            raise StepTextError(f"#{number}: can't read {text[at : at + 40]!r}")
        kind = str(found.lastgroup)
        yield kind, found.group(kind)
        if kind == "end":
            return
        at = found.end()


def _list(number: int, tokens: Iterator[tuple[str, str]], deep: int) -> tuple[Any, ...]:
    """The values up to the bracket that ends them, commas between them."""
    if deep > DEEPEST:
        raise StepTextError(f"#{number}: more than {DEEPEST} brackets in brackets")
    values: list[Any] = []
    for kind, text in tokens:
        if (kind, text) == ("mark", ")") and not values:
            return ()
        if (kind, text) == ("mark", "("):
            values.append(_list(number, tokens, deep + 1))
        elif kind == "ref":
            values.append(Ref(int(text[1:])))
        elif kind == "number":
            values.append(float(text) if "." in text else int(text))
        elif kind == "string":
            values.append(text[1:-1].replace("''", "'"))
        elif kind == "enum":
            values.append(Enum(text))
        elif kind == "name":
            if next(tokens) != ("mark", "("):
                raise StepTextError(f"#{number}: {text}'s value is between brackets")
            values.append(Typed(text, _list(number, tokens, deep + 1)))
        elif text == "$":
            values.append(None)
        elif text == "*":
            values.append(Derived())
        else:
            raise StepTextError(f"#{number}: a value is asked, not {text!r}")
        after = next(tokens)
        if after == ("mark", ")"):
            return tuple(values)
        if after[0] == "end":
            break
        if after != ("mark", ","):
            raise StepTextError(f"#{number}: a comma is asked between values, not {after[1]!r}")
    raise StepTextError(f"#{number}: its values have no end")
