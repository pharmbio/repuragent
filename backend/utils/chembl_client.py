"""Lazy handles on ``chembl_webresource_client``'s two network-built clients.

``from chembl_webresource_client.new_client import new_client`` is not a plain
import: the module downloads the API's SPORE schema from the EBI server while it
is being imported (``chembl_webresource_client.utils`` does the same for
``utils``). When ChEMBL is slow or down, that import raises — and because it sat
at the top of modules the graph imports, it took the whole app down at startup.

Import from here instead::

    from backend.utils.chembl_client import new_client, utils, chembl_resource

Nothing touches the network until a client is first *used*. A failure then
raises :class:`ChEMBLUnavailableError` inside the tool call that needed it, so
one tool fails (and the agent is told why) instead of the app failing to start.
Success is cached for the life of the process; a failure is remembered for
``RETRY_COOLDOWN_SECONDS`` so a loop over 200 compounds does not wait out 200
timeouts against a server that is already known to be down.
"""

from __future__ import annotations

import importlib
import threading
import time
from typing import Any, Callable

RETRY_COOLDOWN_SECONDS = 60.0


class ChEMBLUnavailableError(RuntimeError):
    """The ChEMBL web service could not be reached to build its client."""


class _LazyClient:
    """Proxy that builds the real object on first use and forwards to it."""

    def __init__(self, label: str, loader: Callable[[], Any]) -> None:
        object.__setattr__(self, "_label", label)
        object.__setattr__(self, "_loader", loader)
        object.__setattr__(self, "_target", None)
        object.__setattr__(self, "_failed_at", 0.0)
        object.__setattr__(self, "_last_error", None)
        object.__setattr__(self, "_lock", threading.Lock())

    def _resolve(self) -> Any:
        target = self._target
        if target is not None:
            return target
        with self._lock:
            if self._target is not None:
                return self._target
            if self._last_error is not None and time.monotonic() - self._failed_at < RETRY_COOLDOWN_SECONDS:
                raise self._last_error
            try:
                target = self._loader()
            except ChEMBLUnavailableError as exc:  # a resource alias whose root client failed
                object.__setattr__(self, "_last_error", exc)
                object.__setattr__(self, "_failed_at", time.monotonic())
                raise
            except Exception as exc:  # network errors, HTTP errors, bad JSON
                error = ChEMBLUnavailableError(
                    f"ChEMBL web service is unavailable ({self._label}): {exc}. "
                    "Try again later."
                )
                error.__cause__ = exc
                object.__setattr__(self, "_last_error", error)
                object.__setattr__(self, "_failed_at", time.monotonic())
                raise error from exc
            object.__setattr__(self, "_target", target)
            object.__setattr__(self, "_last_error", None)
            return target

    def __getattr__(self, name: str) -> Any:
        return getattr(self._resolve(), name)

    def __iter__(self):
        return iter(self._resolve())

    def __len__(self) -> int:
        return len(self._resolve())

    def __getitem__(self, key: Any) -> Any:
        return self._resolve()[key]

    def __repr__(self) -> str:
        state = "loaded" if self._target is not None else "not loaded"
        return f"<lazy ChEMBL {self._label} ({state})>"


def _load_new_client() -> Any:
    # A failed import is removed from sys.modules, so the next attempt re-runs it.
    return importlib.import_module("chembl_webresource_client.new_client").new_client


def _load_utils() -> Any:
    return importlib.import_module("chembl_webresource_client.utils").utils


new_client = _LazyClient("new_client", _load_new_client)
utils = _LazyClient("utils", _load_utils)


def chembl_resource(name: str) -> _LazyClient:
    """A lazy ``new_client.<name>`` (``molecule``, ``target``, ...) for module-level aliases."""
    return _LazyClient(f"new_client.{name}", lambda: getattr(new_client._resolve(), name))


__all__ = ["ChEMBLUnavailableError", "chembl_resource", "new_client", "utils"]
