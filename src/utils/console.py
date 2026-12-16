from __future__ import annotations

from pathlib import Path
from typing import Any, Callable


def get_script_printer(source: str | Path) -> Callable[..., None]:
    """Return a print function that always prefixes output with `[<script>]`."""
    label = source.name if isinstance(source, Path) else str(source)

    def _print(*args: Any, **kwargs: Any) -> None:
        if not args:
            print(f"[{label}]", **kwargs)
            return
        print(f"[{label}]", *args, **kwargs)

    return _print
