'''The JSON and event-stream API the browser talks to.

There is no sign-in on a local install, so nothing here asks who is calling. What is
checked is *what* a request names: every route that takes a conversation goes through
`known_thread`, so a thread id taken from a URL is matched against the database before
anything is read or written, and files are addressed by an opaque key that only
resolves inside that conversation's folders. `LocalOnlyMiddleware` (`app/web/guard.py`)
decides who may reach these routes at all.
'''

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any, AsyncIterator, Dict, List, Optional

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from app.config import (
    APP_DESCRIPTION,
    APP_TITLE,
    DEFAULT_CONVERSATION_TITLE,
    DOCS_URL,
    GITHUB_URL,
    MAX_UPLOAD_MB,
    logger,
)
from app.conversation_store import create_thread, delete_thread, ensure_blank_thread, load_threads
from app.files import delete_thread_data, hash_file, list_upload_files, sanitize_filename
from app.web import payloads
from app.web.guard import known_thread
from app.web.runs import APPROVE_TEXT, RUNS, RunRefused
from backend.utils.storage_paths import thread_data_root

API = APIRouter(prefix="/api")

# Served inline; everything else is an attachment. An agent can write an .html or .svg
# file, and rendering one on this origin would run its script against this API, which
# answers anything sent from the page. A PDF is safe to show: the browser's PDF viewer
# runs any script a PDF carries in its own sandbox, never with this page's origin.
INLINE_TYPES = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf"}


class Message(BaseModel):
    text: str = Field(max_length=20000)
    learn: bool = True


# --- Site ---------------------------------------------------------------------


@API.get("/config")
async def site_config() -> Dict[str, Any]:
    return {
        "title": APP_TITLE,
        "description": APP_DESCRIPTION,
        "github_url": GITHUB_URL,
        "docs_url": DOCS_URL,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


# --- Conversations ------------------------------------------------------------


def _thread_row(meta) -> Dict[str, Any]:
    return {
        "id": meta.thread_id,
        "title": meta.title,
        "created_at": meta.created_at,
        "updated_at": meta.updated_at,
        "running": RUNS.active(meta.thread_id) is not None,
    }


@API.get("/threads")
async def list_threads() -> List[Dict[str, Any]]:
    return [_thread_row(meta) for meta in await load_threads()]


@API.post("/threads")
async def new_thread() -> Dict[str, Any]:
    return _thread_row(await create_thread(DEFAULT_CONVERSATION_TITLE))


@API.post("/threads/blank")
async def blank_thread() -> Dict[str, Any]:
    '''An empty conversation to land in, reused rather than created when one exists.

    Opening the workspace calls this, so a first visit has somewhere to type and a
    tenth visit does not leave ten empty conversations behind.
    '''

    return _thread_row(await ensure_blank_thread())


@API.get("/threads/{thread_id}")
async def get_thread(thread_id: str = Depends(known_thread)) -> Dict[str, Any]:
    return await RUNS.snapshot(thread_id)


@API.delete("/threads/{thread_id}")
async def remove_thread(thread_id: str = Depends(known_thread)) -> Dict[str, bool]:
    if RUNS.active(thread_id) is not None:
        raise HTTPException(status_code=409, detail="Stop the run before deleting this conversation.")
    await delete_thread(thread_id)
    delete_thread_data(thread_id)
    return {"ok": True}


# --- Runs ---------------------------------------------------------------------


async def _start(thread_id: str, text: str, learn: bool) -> Dict[str, bool]:
    try:
        await RUNS.start(thread_id, text, learn=learn)
    except RunRefused as exc:
        raise HTTPException(status_code=exc.status, detail=str(exc)) from exc
    return {"running": True}


@API.post("/threads/{thread_id}/messages", status_code=202)
async def send_message(body: Message, thread_id: str = Depends(known_thread)) -> Dict[str, bool]:
    return await _start(thread_id, body.text, body.learn)


@API.post("/threads/{thread_id}/approve", status_code=202)
async def approve_plan(thread_id: str = Depends(known_thread)) -> Dict[str, bool]:
    state = await RUNS.load_state(thread_id)
    if state.pending_approval is None:
        raise HTTPException(status_code=409, detail="There is no plan waiting for approval.")
    return await _start(thread_id, APPROVE_TEXT, True)


@API.post("/threads/{thread_id}/stop")
async def stop_run(thread_id: str = Depends(known_thread)) -> Dict[str, bool]:
    return {"stopping": RUNS.stop(thread_id)}


@API.get("/threads/{thread_id}/events")
async def run_events(request: Request, thread_id: str = Depends(known_thread)) -> StreamingResponse:
    events = RUNS.events(thread_id)

    async def stream() -> AsyncIterator[str]:
        pending: Optional[asyncio.Future] = None
        try:
            while True:
                if pending is None:
                    pending = asyncio.ensure_future(events.__anext__())
                finished, _ = await asyncio.wait({pending}, timeout=15)
                if not finished:
                    # Proxies close an idle connection; a comment line keeps it open.
                    yield ": keep-alive\n\n"
                    continue
                try:
                    event = pending.result()
                except StopAsyncIteration:
                    return
                pending = None
                yield f"data: {json.dumps(event, default=str)}\n\n"
                if event.get("type") == "done":
                    return
        finally:
            # A client that went away cancels this task. The pending `__anext__` has to be
            # finished before the generator is closed: closing one that is still running
            # raises "asynchronous generator is already running". Shielded, because this
            # block itself runs under that cancellation.
            async def _release() -> None:
                if pending is not None:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                try:
                    await events.aclose()
                except RuntimeError:
                    pass

            await asyncio.shield(asyncio.ensure_future(_release()))

    return StreamingResponse(
        stream(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@API.post("/threads/{thread_id}/learn")
async def learn_from_thread(thread_id: str = Depends(known_thread)) -> Dict[str, str]:
    '''Record how this conversation was planned, as precedent for future planning.

    Deliberately manual. Extraction reads the whole conversation and calls a model, and
    only the user knows whether a run went well enough to be worth learning from. It runs
    in a worker thread: the extractor drives its own event loop over a fresh SQLite
    connection, which cannot be done on the server's loop.
    '''

    def extract() -> str:
        from core.agents.context import clear_episodic_cache
        from persistence.memory.episodic_memory.episodic_learning import get_orchestrator

        result = get_orchestrator().extract_current_conversation(thread_id)
        # The planner's examples are cached per request text; a new episode must be
        # visible to the next plan.
        clear_episodic_cache()
        if result.get("success") and result.get("episodes_extracted"):
            return result.get("message") or "Saved. Future plans will use this as precedent."
        return result.get("message") or "Nothing worth recording from this conversation yet."

    try:
        return {"message": await asyncio.to_thread(extract)}
    except Exception as exc:  # noqa: BLE001
        logger.warning("Episode extraction failed: %s", exc)
        raise HTTPException(status_code=500, detail=f"Could not extract: {exc}") from exc


# --- Files --------------------------------------------------------------------


@API.get("/threads/{thread_id}/files")
async def files(thread_id: str = Depends(known_thread)) -> List[Dict[str, Any]]:
    return payloads.list_files(thread_id)


@API.post("/threads/{thread_id}/uploads")
async def upload(
    thread_id: str = Depends(known_thread),
    uploads: List[UploadFile] = File(...),
) -> Dict[str, Any]:
    limit = MAX_UPLOAD_MB * 1024 * 1024
    existing = {hash_file(path) for path in list_upload_files(thread_id)}
    root = thread_data_root(thread_id, create=True)
    saved: List[str] = []
    skipped: List[str] = []

    for item in uploads:
        original = Path(item.filename or "file").name
        stem, extension = Path(original).stem, Path(original).suffix
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = root / f"{sanitize_filename(stem)}_{stamp}{extension}"
        size = 0
        digest = hashlib.md5()
        try:
            with open(destination, "wb") as handle:
                while chunk := await item.read(1024 * 1024):
                    size += len(chunk)
                    if size > limit:
                        raise HTTPException(
                            status_code=413,
                            detail=f"{original} is larger than the {MAX_UPLOAD_MB} MB limit.",
                        )
                    digest.update(chunk)
                    handle.write(chunk)
        except HTTPException:
            destination.unlink(missing_ok=True)
            raise
        if digest.hexdigest() in existing:
            # The same file twice would give the agents two paths to one set of data
            # and no way to know they match.
            destination.unlink(missing_ok=True)
            skipped.append(original)
            continue
        existing.add(digest.hexdigest())
        saved.append(original)

    return {"saved": saved, "skipped": skipped, "files": payloads.list_files(thread_id)}


@API.delete("/threads/{thread_id}/uploads")
async def clear_uploads(thread_id: str = Depends(known_thread)) -> List[Dict[str, Any]]:
    for path in list_upload_files(thread_id):
        path.unlink(missing_ok=True)
    shutil.rmtree(thread_data_root(thread_id, create=False), ignore_errors=True)
    return payloads.list_files(thread_id)


@API.delete("/threads/{thread_id}/uploads/file")
async def remove_upload(key: str, thread_id: str = Depends(known_thread)) -> List[Dict[str, Any]]:
    # Only uploads can be removed here; what the agents wrote is the run's record.
    if not key.startswith(f"{payloads.DATA_LABEL}:"):
        raise HTTPException(status_code=403, detail="Only uploaded files can be removed.")
    path = payloads.resolve_file(thread_id, key)
    if path is None:
        raise HTTPException(status_code=404, detail="File not found.")
    path.unlink(missing_ok=True)
    return payloads.list_files(thread_id)


def _resolve(thread_id: str, key: str) -> Path:
    path = payloads.resolve_file(thread_id, key)
    if path is None:
        raise HTTPException(status_code=404, detail="File not found.")
    return path


@API.get("/threads/{thread_id}/file")
async def download(key: str, inline: bool = False, thread_id: str = Depends(known_thread)) -> FileResponse:
    path = _resolve(thread_id, key)
    disposition = "inline" if inline and path.suffix.lower() in INLINE_TYPES else "attachment"
    return FileResponse(
        path,
        filename=path.name,
        content_disposition_type=disposition,
        headers={"X-Content-Type-Options": "nosniff"},
    )


@API.get("/threads/{thread_id}/preview")
async def preview(key: str, thread_id: str = Depends(known_thread)) -> Dict[str, Any]:
    path = _resolve(thread_id, key)
    kind = next((row["kind"] for row in payloads.list_files(thread_id) if row["key"] == key), "binary")
    return await asyncio.to_thread(payloads.preview_payload, path, kind)


__all__ = ["API"]
