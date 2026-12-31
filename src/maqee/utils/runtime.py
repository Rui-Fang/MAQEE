from __future__ import annotations

import sys
from contextlib import contextmanager
from collections.abc import Iterator, Sequence


@contextmanager
def patched_argv(argv: Sequence[str]) -> Iterator[None]:
    previous = sys.argv[:]
    sys.argv = list(argv)
    try:
        yield
    finally:
        sys.argv = previous
