'''What stands in for sign-in on a local, single-user app.

There are no accounts here, so nothing identifies *who* is asking. Two things still
matter, and this module is both of them:

* **Which conversation a URL names.** A thread id becomes a folder name under
  `DATA_ROOT` and `RESULTS_ROOT`, so `known_thread` refuses anything that is not a
  plain identifier (no `/`, `.`, `:`) *and* has no row in `conversations`. The row
  is what grants access; the pattern is what keeps a crafted id out of a path join
  before the database is even asked.
* **Who may reach the server at all.** With no sign-in, anyone who can open the
  page can read every conversation and file. The server therefore binds to
  `127.0.0.1` by default, and `LocalOnlyMiddleware` refuses a request whose `Host`
  is not one this server answers to (a DNS-rebinding page arrives with its own
  hostname) and a state-changing request whose `Origin` is another site (a page on
  the internet posting to `localhost:7860`).
'''

from __future__ import annotations

import re
from typing import Iterable, Set
from urllib.parse import urlsplit

from fastapi import HTTPException
from starlette.types import ASGIApp, Receive, Scope, Send

from app.config import ALLOWED_HOSTS
from app.conversation_store import thread_exists

_THREAD_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_SAFE_METHODS = {"GET", "HEAD", "OPTIONS"}


async def known_thread(thread_id: str) -> str:
    '''The thread id from the URL, once it names a conversation this app holds.

    Parameters:
    ---------
    thread_id (str): the conversation id from the request path.

    Returns:
    ----------
    thread_id (str): the same id, or a 404 when it is malformed or has no row.
    '''

    if not _THREAD_ID.match(thread_id or "") or not await thread_exists(thread_id):
        raise HTTPException(status_code=404, detail="Conversation not found.")
    return thread_id


def _hostname(value: str) -> str:
    '''The host part of a `Host` header or an origin, lower-cased, without the port.'''

    text = (value or "").strip().lower()
    if "://" in text:
        text = urlsplit(text).netloc
    if text.startswith("["):  # IPv6 literal, e.g. [::1]:7860
        return text[1 : text.find("]")] if "]" in text else text
    return text.rsplit(":", 1)[0] if text.count(":") == 1 else text


class LocalOnlyMiddleware:
    '''Refuse requests that cannot have come from this machine's own browser tab.

    Parameters:
    ---------
    app (ASGIApp): the application to protect.
    allowed_hosts (iterable): host names the server answers to; `*` disables the check.
    '''

    def __init__(self, app: ASGIApp, allowed_hosts: Iterable[str] = ALLOWED_HOSTS) -> None:
        self.app = app
        self.allowed: Set[str] = {_hostname(host) for host in allowed_hosts if host}
        self.open = "*" in self.allowed

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        # The app serves no websockets; only HTTP needs (or can be sent) this check's refusal.
        if scope["type"] != "http" or self.open:
            await self.app(scope, receive, send)
            return
        headers = {key.decode("latin-1").lower(): value.decode("latin-1") for key, value in scope.get("headers", [])}
        host = _hostname(headers.get("host", ""))
        if host not in self.allowed:
            await self._refuse(send, "This server only answers to its own address. Set ALLOWED_HOSTS to serve another.")
            return
        origin = headers.get("origin")
        if scope.get("method", "GET") not in _SAFE_METHODS and origin and origin != "null":
            if _hostname(origin) not in self.allowed:
                await self._refuse(send, "Cross-site request refused.")
                return
        await self.app(scope, receive, send)

    @staticmethod
    async def _refuse(send: Send, message: str) -> None:
        body = ('{"detail": "' + message.replace('"', "'") + '"}').encode("utf-8")
        await send(
            {
                "type": "http.response.start",
                "status": 403,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            }
        )
        await send({"type": "http.response.body", "body": body})


__all__ = ["LocalOnlyMiddleware", "known_thread"]
