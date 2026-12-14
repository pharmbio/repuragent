'''Uploads and the sidebar's file list.

Only the conversation on screen is ever scanned: listing every conversation's
folders put an O(conversations) filesystem crawl on the startup path.
'''

from __future__ import annotations

import hashlib
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

from app.state import FileRecord
from backend.utils.output_paths import list_task_files, remove_task_dir
from backend.utils.storage_paths import thread_data_root


def sanitize_filename(name: str) -> str:
    cleaned = "".join(char for char in name if char.isalnum() or char in (" ", ".", "_", "-")).strip()
    return cleaned or "file"


def hash_file(path: Path) -> str:
    digest = hashlib.md5()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_upload_files(thread_id: str) -> List[Path]:
    root = thread_data_root(thread_id, create=False)
    if not root.exists():
        return []
    files = [path for path in root.rglob("*") if path.is_file()]

    def _mtime(path: Path) -> float:
        try:
            return path.stat().st_mtime
        except OSError:
            return 0.0

    files.sort(key=_mtime, reverse=True)
    return files


def scan_thread_files(thread_id: str) -> List[FileRecord]:
    '''Every file a conversation owns — uploads and outputs — newest first.

    Parameters:
    ---------
    thread_id (str): the conversation to scan.

    Returns:
    ----------
    records (list): every file it owns, uploads and outputs together, newest first.
    '''

    combined: List[Path] = []
    seen: set[Path] = set()
    for path in list_upload_files(thread_id) + list_task_files(thread_id):
        resolved = path.resolve()
        if resolved in seen:
            continue
        seen.add(resolved)
        combined.append(path)

    records: List[FileRecord] = []
    for path in combined:
        try:
            modified_at = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        except OSError:
            # The agent may replace or delete a file between listing and stat.
            continue
        records.append(
            FileRecord(path=str(path), hash=None, name=path.name, uploaded_at=modified_at)
        )
    return records


def delete_thread_data(thread_id: Optional[str]) -> None:
    if not thread_id:
        return
    shutil.rmtree(thread_data_root(thread_id, create=False), ignore_errors=True)
    remove_task_dir(thread_id)


def clear_thread_uploads(thread_id: str) -> None:
    for path in list_upload_files(thread_id):
        path.unlink(missing_ok=True)
    shutil.rmtree(thread_data_root(thread_id, create=False), ignore_errors=True)


__all__ = [
    "clear_thread_uploads",
    "delete_thread_data",
    "hash_file",
    "list_upload_files",
    "sanitize_filename",
    "scan_thread_files",
]
