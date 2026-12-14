'''State to JSON: what the browser is sent.

The transcript is still built by `app/ui/chat_timeline.py`, which keeps a list of
messages and the agent blocks behind them. The browser gets those blocks as they are:
metadata for the header, and `html` for the body, already escaped and rendered
server-side. Re-deriving that markup in JavaScript would mean two renderers to keep in
step, one of which has no tests.
'''

from __future__ import annotations

import csv
import hashlib
import json
import mimetypes
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from app.files import list_upload_files
from app.config import DATA_ROOT, RESULTS_ROOT, logger
from app.state import UIState
from app.ui.chat_timeline import AGENT_TITLES, PLAN_NODES, REPORT_NODES
from backend.utils import plan_store
from backend.utils.output_paths import conversation_output_root, list_task_files
from backend.utils.storage_paths import thread_data_root

DATA_LABEL = "data"
RESULTS_LABEL = "results"
_BASES = {DATA_LABEL: DATA_ROOT, RESULTS_LABEL: RESULTS_ROOT}

PREVIEW_IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".gif", ".svg", ".webp"}
PREVIEW_TABLE_EXTENSIONS = {".csv", ".tsv", ".xlsx"}
PREVIEW_TEXT_EXTENSIONS = {".txt", ".md", ".json", ".log", ".py", ".yaml", ".yml", ".html"}
PREVIEW_PDF_EXTENSIONS = {".pdf"}
PREVIEW_DOCUMENT_EXTENSIONS = {".docx"}

PREVIEW_ROWS = 100
PREVIEW_TEXT_CHARS = 20000

_STATUS_NAMES = {
    plan_store.PENDING: "pending",
    plan_store.IN_PROGRESS: "active",
    plan_store.COMPLETED: "done",
    plan_store.BLOCKED: "blocked",
    plan_store.SKIPPED: "skipped",
}


# --- Transcript ---------------------------------------------------------------


def _variant(agent_name: str) -> str:
    if agent_name in REPORT_NODES:
        return "report"
    if agent_name in PLAN_NODES:
        return "plan"
    if agent_name in ("error", "notice"):
        return agent_name
    return "activity"


def entry_payload(state: UIState, index: int) -> Dict[str, Any]:
    '''One transcript entry as the browser renders it.

    Parameters:
    ---------
    state (UIState): the state holding the timeline.
    index (int): the entry's position in `state.messages`.

    Returns:
    ----------
    entry (dict): a user message (`kind: user`) or an agent block (`kind: block`) with its header fields and body HTML.
    '''

    message = state.messages[index]
    if message.role == "user":
        return {"i": index, "kind": "user", "text": str(message.content or "")}

    metadata = message.metadata if isinstance(message.metadata, dict) else {}
    block = state.agent_blocks.get(metadata.get("id") or "") or {}
    items = block.get("items") or []
    calls = [item for item in items if item.get("type") == "tool_call"]
    agent = str(block.get("agent_name") or "assistant")
    return {
        "i": index,
        "kind": "block",
        "id": metadata.get("id"),
        "agent": agent,
        "variant": _variant(agent),
        "title": metadata.get("title") or AGENT_TITLES.get(agent, agent),
        "status": metadata.get("status") or "done",
        "duration": metadata.get("duration"),
        "tool_count": len(calls),
        "last_tool": calls[-1].get("label") if calls else None,
        "failed_tools": sum(1 for call in calls if call.get("status") == "error"),
        "html": str(message.content or ""),
    }


def entries_payload(state: UIState) -> List[Dict[str, Any]]:
    return [entry_payload(state, index) for index in range(len(state.messages))]


def entry_hash(entry: Dict[str, Any]) -> str:
    return hashlib.blake2b(
        json.dumps(entry, sort_keys=True, default=str).encode("utf-8"), digest_size=8
    ).hexdigest()


# --- Plan ---------------------------------------------------------------------


def plan_payload(thread_id: Optional[str]) -> Optional[Dict[str, Any]]:
    '''The active run's plan, read from `plan.md`, or None when there is none.

    Parameters:
    ---------
    thread_id (str): the conversation.

    Returns:
    ----------
    plan (dict): goal, progress, approval conditions and one row per step. Read from the file, so it cannot disagree with what actually happened.
    '''

    if not thread_id:
        return None
    try:
        document = plan_store.load_document(conversation_id=thread_id)
    except OSError as exc:
        logger.warning("Could not read the plan file: %s", exc)
        return None

    run = document.active
    if run is None or not run.steps:
        return None

    done, total = run.progress()
    return {
        "goal": run.goal or "",
        "done": done,
        "total": total,
        "constraints": list(run.constraints or []),
        "outcome": getattr(run, "outcome", "") or "",
        "steps": [
            {
                "number": step.number,
                "title": step.title,
                "agent": AGENT_TITLES.get(step.agent, step.agent.replace("_", " ").title())
                if step.agent
                else "",
                "status": _STATUS_NAMES.get(step.status, "pending"),
                "note": step.note or "",
            }
            for step in run.steps
        ],
    }


# --- Files --------------------------------------------------------------------


def _label_for(path: Path) -> Optional[tuple[str, str]]:
    for label, base in _BASES.items():
        try:
            return label, path.resolve().relative_to(base).as_posix()
        except ValueError:
            continue
    return None


def file_kind(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in PREVIEW_IMAGE_EXTENSIONS:
        return "image"
    if suffix in PREVIEW_TABLE_EXTENSIONS:
        return "table"
    if suffix in PREVIEW_TEXT_EXTENSIONS:
        return "text"
    if suffix in PREVIEW_PDF_EXTENSIONS:
        return "pdf"
    if suffix in PREVIEW_DOCUMENT_EXTENSIONS:
        return "document"
    return "binary"


def _table_preview(path: Path) -> Dict[str, Any]:
    # The header, PREVIEW_ROWS rows to show, and one more: that last row is never shown,
    # it is how we know the file goes on. Reading exactly header + PREVIEW_ROWS made
    # `truncated` always False, so a 26 000-row table looked like a 100-row one.
    wanted = PREVIEW_ROWS + 2
    suffix = path.suffix.lower()
    rows: List[List[str]] = []
    if suffix == ".xlsx":
        from openpyxl import load_workbook

        workbook = load_workbook(path, read_only=True, data_only=True)
        sheet = workbook.worksheets[0]
        for row in sheet.iter_rows(values_only=True):
            cells = ["" if cell is None else str(cell) for cell in row]
            # Formatting can extend a sheet with empty rows that would count as more data.
            if any(cells):
                rows.append(cells)
                if len(rows) >= wanted:
                    break
        workbook.close()
        note = f"Sheet “{sheet.title}”"
    else:
        delimiter = "\t" if suffix == ".tsv" else ","
        with open(path, newline="", encoding="utf-8", errors="replace") as handle:
            for row in csv.reader(handle, delimiter=delimiter):
                if any(cell.strip() for cell in row):
                    rows.append(row)
                    if len(rows) >= wanted:
                        break
        note = ""
    header, body = (rows[0], rows[1:]) if rows else ([], [])
    return {
        "type": "table",
        "columns": header,
        "rows": body[:PREVIEW_ROWS],
        "truncated": len(body) > PREVIEW_ROWS,
        "note": note,
    }


def _heading_level(style_name: str) -> int:
    # "Title" and "Heading 1" read as the top level; anything below Heading 2 is one level.
    if style_name == "Title":
        return 1
    if style_name.startswith("Heading "):
        number = style_name.removeprefix("Heading ").strip()
        if number.isdigit():
            return min(int(number), 3)
    return 0


def _document_preview(path: Path) -> Dict[str, Any]:
    '''A .docx as blocks of text, in the order they appear in the document.

    Only the structure that reads without the original layout is kept: headings, paragraphs,
    list items and tables. The text is bounded by PREVIEW_TEXT_CHARS and each table by
    PREVIEW_ROWS, as the other previews are.

    Parameters:
    ---------
    path (Path): the .docx file.

    Returns:
    ----------
    preview (dict): `type` is `document`, with `blocks` (each a `heading`, `paragraph`, `list`
    or `table`), `truncated`, and a `note` when the document holds pictures that are not shown.
    '''

    from docx import Document
    from docx.table import Table

    document = Document(str(path))
    blocks: List[Dict[str, Any]] = []
    budget = PREVIEW_TEXT_CHARS
    truncated = False

    for item in document.iter_inner_content():
        if budget <= 0:
            truncated = True
            break
        if isinstance(item, Table):
            rows: List[List[str]] = []
            for row in item.rows:
                if len(rows) > PREVIEW_ROWS:
                    break
                # A merged cell is returned once per grid column it spans; show it once.
                cells, previous = [], None
                for cell in row.cells:
                    if cell._tc is not previous:
                        cells.append(cell.text.strip())
                    previous = cell._tc
                rows.append(cells)
                budget -= sum(len(cell) for cell in cells)
            if rows:
                truncated = truncated or len(rows) > PREVIEW_ROWS
                blocks.append({"kind": "table", "rows": rows[:PREVIEW_ROWS]})
            continue

        text = item.text.strip()
        if not text:
            continue
        if len(text) > budget:
            text, truncated = text[:budget], True
        budget -= len(text)
        style_name = item.style.name if item.style is not None else ""
        level = _heading_level(style_name)
        properties = item._p.pPr
        if level:
            blocks.append({"kind": "heading", "level": level, "text": text})
        elif style_name.startswith("List") or (properties is not None and properties.numPr is not None):
            if blocks and blocks[-1]["kind"] == "list":
                blocks[-1]["items"].append(text)
            else:
                blocks.append({"kind": "list", "items": [text]})
        else:
            blocks.append({"kind": "paragraph", "text": text})

    pictures = len(document.inline_shapes)
    note = f"{pictures} picture{'s' if pictures != 1 else ''} not shown in the preview." if pictures else ""
    return {"type": "document", "blocks": blocks, "truncated": truncated or budget < 0, "note": note}


def preview_payload(path: Path, kind: str) -> Dict[str, Any]:
    '''What the Files tab shows for one file: a table, text, or a marker that it is an image.

    Shared by the workspace and the case studies, so both previews read a file the same way.
    Blocking: callers on the event loop run it in a thread.

    Parameters:
    ---------
    path (Path): the file, already resolved and checked against its scope by the caller.
    kind (str): `image`, `table`, `text`, `pdf`, `document` or `binary`, from `file_kind`.

    Returns:
    ----------
    preview (dict): `type` is `table` (columns, rows), `text`, `document` (blocks), `image` or
    `pdf` (both shown from the file itself), or `none` with a message.
    '''

    if kind == "table":
        try:
            return _table_preview(path)
        except Exception as exc:  # noqa: BLE001 - a damaged file should not be a server error
            return {"type": "none", "message": f"Could not read this table: {exc}"}
    if kind == "text":
        with open(path, encoding="utf-8", errors="replace") as handle:
            text = handle.read(PREVIEW_TEXT_CHARS + 1)
        return {"type": "text", "text": text[:PREVIEW_TEXT_CHARS], "truncated": len(text) > PREVIEW_TEXT_CHARS}
    if kind == "document":
        try:
            return _document_preview(path)
        except Exception as exc:  # noqa: BLE001 - a damaged file should not be a server error
            return {"type": "none", "message": f"Could not read this document: {exc}"}
    if kind in ("image", "pdf"):
        return {"type": kind}
    return {"type": "none", "message": "No preview for this file type. Download it to open it."}


def _conversation_roots(thread_id: str) -> List[Path]:
    '''The two folders a conversation's files may live in, fully resolved.

    The file list used to be checked against the global upload and results roots, so a link
    created inside one conversation that led into another's folder was listed, and served, as if
    it were its own.

    Parameters:
    ---------
    thread_id (str): the conversation.

    Returns:
    ----------
    roots (list): the conversation's upload and output folders, resolved.
    '''

    roots = [
        thread_data_root(thread_id, create=False).resolve(),
        conversation_output_root(thread_id).resolve(),
    ]
    return roots


def list_files(thread_id: str) -> List[Dict[str, Any]]:
    '''Every file the conversation owns, uploads and outputs, newest first.

    Parameters:
    ---------
    thread_id (str): the conversation.

    Returns:
    ----------
    files (list): `key` (opaque, resolved by `resolve_file`), name, role, size, kind and modified time.
    '''

    rows: List[Dict[str, Any]] = []
    seen: set[Path] = set()
    own_roots = _conversation_roots(thread_id)
    sources = [("upload", path) for path in list_upload_files(thread_id)]
    sources += [("output", path) for path in list_task_files(thread_id)]
    for role, path in sources:
        try:
            if not path.is_file():
                continue
            resolved = path.resolve()
            stat = path.stat()
        except OSError:
            # The agent may replace or delete a file between listing and stat.
            continue
        if resolved in seen:
            continue
        # Only what truly lies in this conversation's folders; a link leading elsewhere is not a file of its own
        if not any(resolved.is_relative_to(root) for root in own_roots) or stat.st_nlink > 1:
            continue
        located = _label_for(resolved)
        if located is None:
            continue
        seen.add(resolved)
        rows.append(
            {
                "key": f"{located[0]}:{located[1]}",
                "name": path.name,
                "folder": str(Path(located[1]).parent.name) if len(Path(located[1]).parts) > 1 else "",
                "role": role,
                "size": stat.st_size,
                "kind": file_kind(path),
                "modified": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
                "mime": mimetypes.guess_type(path.name)[0] or "application/octet-stream",
            }
        )
    rows.sort(key=lambda row: row["modified"], reverse=True)
    return rows


def resolve_file(thread_id: str, key: str) -> Optional[Path]:
    '''Turn a file key back into a path, or None when it is not this conversation's.

    Parameters:
    ---------
    thread_id (str): the conversation.
    key (str): a `key` from `list_files`.

    Returns:
    ----------
    path (Path): the file, only when it sits inside this conversation's upload or output directories.
    '''

    label, _, relative = (key or "").partition(":")
    base = _BASES.get(label)
    if base is None or not relative:
        return None
    candidate = (base / relative).resolve()
    try:
        candidate.relative_to(base)
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    if not any(candidate.is_relative_to(root) for root in _conversation_roots(thread_id)):
        return None
    for row in list_files(thread_id):
        if row["key"] == key:
            return candidate
    return None


__all__ = [
    "entries_payload",
    "entry_hash",
    "entry_payload",
    "file_kind",
    "list_files",
    "preview_payload",
    "plan_payload",
    "resolve_file",
]
