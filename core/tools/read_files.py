'''Reading a text file without pulling a whole dataset into the transcript.

Repurposing runs produce large tables — every candidate drug, every protein,
every ADMET endpoint. Handing one of those to the model verbatim wastes the
context it needs for reasoning and is replayed on every later call in the run.

So a large file comes back as a **preview envelope** — its size, shape, apparent
type, head and tail, plus the two ways to get the rest — and the agent chooses an
access method deliberately: derive the answer with code in `python_executor` when
it depends on the file as a whole, or read one exact region with `offset`/`limit`
when a specific passage is what matters. An explicitly requested line range is
always returned verbatim, never previewed.

Spreadsheets and Parquet tables are binary, but they are records like any CSV, so
they are rendered as CSV text — one block per sheet — and then go through the same
preview and line-range logic. The planning agent has `read_files` but no
`python_executor`, so before this an uploaded workbook was a dead end for it.
'''

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from langchain_core.tools import tool

from app.config import (
    READ_FILES_PREVIEW_HEAD_LINES,
    READ_FILES_PREVIEW_TAIL_LINES,
    READ_FILES_PREVIEW_THRESHOLD_CHARS,
)
from backend.utils.scope_policy import build_policy

# Formats whose content is record-structured or machine-generated. Reading one end
# to end is almost never how the answer comes out of it.
_STRUCTURED_KINDS = {
    ".csv": "CSV (delimited records)",
    ".tsv": "TSV (delimited records)",
    ".json": "JSON",
    ".jsonl": "JSON Lines (one record per line)",
    ".ndjson": "JSON Lines (one record per line)",
    ".xml": "XML",
    ".html": "HTML",
    ".htm": "HTML",
    ".yaml": "YAML",
    ".yml": "YAML",
    ".log": "log file",
    ".sdf": "SDF (chemical records)",
    ".smi": "SMILES list",
    ".mol": "MOL (chemical structure)",
    ".pdb": "PDB (structure)",
    ".fasta": "FASTA sequences",
    ".parquet": "Parquet (binary, columnar)",
    ".pkl": "pickled Python object (binary)",
    ".xlsx": "Excel workbook (binary)",
    ".xlsm": "Excel workbook (binary)",
    ".xls": "Excel workbook (binary, legacy)",
    ".ods": "OpenDocument spreadsheet (binary)",
}

# Binary tables `read_files` renders as CSV text rather than refusing.
_WORKBOOK_SUFFIXES = {".xlsx", ".xlsm", ".xls", ".ods"}
_TABULAR_SUFFIXES = _WORKBOOK_SUFFIXES | {".parquet"}


def _resolve(file_path):
    '''Find a file this conversation may read.

    An absolute path must lie inside the conversation's uploads, outputs or read-only folders. A
    bare name or relative path is looked for in the uploads, then the outputs, then the read-only
    folders; it is never looked for in the repository, which holds `.env`.

    Parameters:
    ---------
    file_path (str): absolute, or relative to this conversation's uploads, outputs or read-only folders.

    Returns:
    ----------
    path (Path): the resolved absolute path, or a `ScopeViolation` when it is outside the scope.
    '''

    policy = build_policy()
    candidate = Path(file_path)
    if candidate.is_absolute():
        resolved = policy.require(candidate, 'read', event='read_files')
        if not os.path.exists(resolved):
            raise FileNotFoundError(file_path)
    else:
        found = policy.find_input(file_path)
        if found is None:
            raise FileNotFoundError(file_path)
        resolved = found
    return Path(resolved)


def _table_as_text(path: Path) -> str:
    '''Render a workbook or Parquet table as CSV text.

    Every sheet of a workbook is kept, each (even a lone one) under a
    `--- sheet: <name> (R rows × C columns) ---` line, so an `offset`/`limit` read can land in
    any of them. Cells are read as stored values, never as formulas.

    Parameters:
    ---------
    path (Path): the resolved file, with a suffix in `_TABULAR_SUFFIXES`.

    Returns:
    ----------
    text (str): the table(s) as CSV text.
    '''

    import pandas as pd

    if path.suffix.lower() == ".parquet":
        sheets = {"": pd.read_parquet(path)}
    else:
        sheets = pd.read_excel(path, sheet_name=None)

    blocks = []
    for name, frame in sheets.items():
        body = frame.to_csv(index=False).rstrip("\n")
        if name:  # a workbook sheet; a Parquet table has no name
            rows, columns = frame.shape
            body = f"--- sheet: {name} ({rows:,} rows × {columns:,} columns) ---\n{body}"
        blocks.append(body)
    return "\n\n".join(blocks) + "\n"


def _describe_kind(path: Path) -> str:
    return _STRUCTURED_KINDS.get(path.suffix.lower(), "")


def _slice_lines(text: str, offset: int, limit: Optional[int]) -> str:
    '''An explicitly requested line range, 1-indexed and inclusive.

    Parameters:
    ---------
    text (str): the whole file contents.
    offset (int): first line to return, 1-indexed.
    limit (int): how many lines to return, or None for the rest of the file.

    Returns:
    ----------
    excerpt (str): the requested range, returned verbatim rather than as a preview.
    '''

    lines = text.splitlines()
    total = len(lines)
    start = max(1, offset) - 1
    if start >= total:
        return (
            f"[read_files] Requested offset {max(1, offset)} is past the end of the "
            f"file ({total:,} lines)."
        )
    end = total if limit is None else min(total, start + max(1, limit))
    header = f"[read_files] Lines {start + 1:,}-{end:,} of {total:,}." + (
        "" if end >= total else f" Continue with offset={end + 1}."
    )
    return f"{header}\n\n" + "\n".join(lines[start:end])


def _preview(path: Path, display_path: str, text: str) -> str:
    lines = text.splitlines()
    total = len(lines)
    head = lines[:READ_FILES_PREVIEW_HEAD_LINES]
    tail = lines[-READ_FILES_PREVIEW_TAIL_LINES:] if total > len(head) else []
    kind = _describe_kind(path)

    parts = [
        f"[read_files preview] {display_path}",
        f"Size: {len(text):,} characters · {total:,} lines"
        + (f" · looks like {kind}" if kind else ""),
        f"Previewed rather than returned whole because it exceeds "
        f"{READ_FILES_PREVIEW_THRESHOLD_CHARS:,} characters.",
        "",
        "To get what you actually need from it:",
        "- Derive the answer with code in `python_executor` (parse, filter, "
        "aggregate, then report the result or write it to a file). This is the "
        "normal path for record-structured files and for anything feeding a table, "
        "ranking or figure — never pull the records themselves into the conversation.",
        "- Read one region exactly with "
        "`read_files(file_path, offset=<first line>, limit=<line count>)`, which is "
        "returned verbatim and never previewed.",
        "",
        f"--- first {len(head):,} lines ---",
        "\n".join(head),
    ]
    if tail:
        parts += [f"--- last {len(tail):,} lines (of {total:,}) ---", "\n".join(tail)]
    return "\n".join(parts)


@tool
def read_files(file_path: str, offset: int = 0, limit: Optional[int] = None):
    '''Read a UTF-8 text file or a table (.xlsx, .xls, .ods, .parquet), or one line range of it.

    A workbook or Parquet file is returned as CSV text, each sheet under its own
    `--- sheet: <name> ---` line, so previews and `offset`/`limit` work on it as on a CSV.

    Accepts an absolute path inside this conversation's files, or a bare filename,
    which is resolved against this conversation's uploads, then its outputs — so
    `read_files("candidates.csv")` finds the file the workflow just wrote.

    A large file is returned as a preview (size, shape, head and tail) rather than
    in full; pass `offset`/`limit` to read any region exactly, or parse it with
    `python_executor` when the answer depends on the whole file.

    Parameters:
    ---------
    file_path (str): Path or filename to read.
    offset (int): First line to return, 1-indexed. Omit to start at the beginning.
    limit (int): How many lines to return from `offset`. Omit for the rest.

    Returns:
    ----------
    contents (str): the requested range verbatim, or a preview envelope when the file (or its CSV rendering) is larger than `READ_FILES_PREVIEW_THRESHOLD_CHARS`.
    '''

    try:
        resolved = _resolve(file_path)
        if not resolved.is_file():
            return f"Error: {file_path} is not a file."
        if resolved.suffix.lower() in _TABULAR_SUFFIXES:
            try:
                text = _table_as_text(resolved)
            except ImportError:
                raise
            except Exception as exc:  # noqa: BLE001 - a damaged workbook (BadZipFile, ...) is a tool result, not a crash
                return f"Error: {file_path} could not be parsed as a table: {exc}"
        else:
            text = resolved.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"Error: {file_path} does not exist."
    except UnicodeDecodeError:
        # Must precede ValueError, which it subclasses, or this hint is never reached.
        kind = _describe_kind(Path(file_path))
        hint = (
            f" It looks like {kind}; open it in `python_executor` with a library that "
            "understands the format."
            if kind
            else " Read it with `python_executor` if it is a binary format."
        )
        return f"Error: {file_path} is not a UTF-8 text file.{hint}"
    except ImportError as exc:
        # A table format whose reader is not installed here (xlrd for .xls, odfpy for .ods,
        # pyarrow for .parquet).
        return f"Error: {file_path} cannot be read here: {exc}"
    except (PermissionError, ValueError) as exc:
        return f"Error: {exc}"
    except OSError as exc:
        return f"Error reading {file_path}: {exc}"

    if offset or limit is not None:
        return _slice_lines(text, offset, limit)
    if len(text) > READ_FILES_PREVIEW_THRESHOLD_CHARS:
        return _preview(resolved, file_path, text)
    return text


__all__ = ["read_files"]
