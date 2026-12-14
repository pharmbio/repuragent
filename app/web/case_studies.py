'''The published case studies: three real runs, shown beside the live workspace.

The transcripts and files are copied from the study's trace archive into
`case_studies/` and served as they are. Nothing here is generated: the catalog below
only says which folder holds what, and the file lists are read from disk, so a
file added to a run's `output/` appears without a code change.
'''

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any, Dict, List

from fastapi import APIRouter, HTTPException
from fastapi.staticfiles import StaticFiles

from app.config import CASE_STUDIES_ROOT
from app.web import case_transcripts, payloads

CASE_FILES_PATH = "/case-files"

CASE_STUDIES: List[Dict[str, Any]] = [
    {
        "id": "aml",
        "title": "Acute myeloid leukemia",
        "kicker": "End-to-end repurposing",
        "summary": (
            "One request (no additional input files): the agent builds the disease knowledge graph, "
            "retrieves candidate drugs, predicts ADMET properties, scores and ranks them, and "
            "returns the top 20 for experimental testing."
        ),
        "runs": [
            {"id": "aml", "label": "Full run", "folder": "case_study_1_AML", "transcript": "case_study_1.html"},
        ],
    },
    {
        "id": "covid19",
        "title": "COVID-19",
        "kicker": "Agent as an assistant to experimentalists",
        "summary": (
            "Asp et al. screened 5275 compounds in 3 assays. Several weeks of manual analysis gave "
            "324 primary hits, 74 validated hits and 5 final candidates.\n"
            "From the raw assay files, RepurAgent ranked every compound and flagged confounders "
            "(e.g. 242 compounds with strong antibody signal but high cytotoxicity) in minutes."
        ),
        "source": {
            "label": "Original study (Asp et al.)",
            "url": "https://www.cell.com/iscience/fulltext/S2589-0042(26)02049-3",
        },
        "runs": [
            {"id": "primary", "label": "1 · Primary screen", "folder": "case_study_2_COVID19/primary_screen", "transcript": "case_study_2_primary.html"},
            {"id": "constrain", "label": "2 · Primary, constrained", "folder": "case_study_2_COVID19/primary_screen_constrain", "transcript": "case_study_2_primary_constrain.html"},
            {"id": "validation", "label": "3 · Validation screen", "folder": "case_study_2_COVID19/validation_screen", "transcript": "case_study_2_validation.html"},
            {"id": "final", "label": "4 · Final selection", "folder": "case_study_2_COVID19/final_selection", "transcript": "case_study_2_final.html"},
        ],
    },
    {
        "id": "msd",
        "title": "Multiple sulfatase deficiency",
        "kicker": "Prioritization with sparse data",
        "summary": (
            "An ultra-rare disease and a 5,159-compound SPECS library. The agent annotated every "
            "compound from ChEMBL, ranked the library for repurposing potential and assigned "
            "High, Medium or Low confidence tiers."
        ),
        "runs": [
            {"id": "msd", "label": "Full run", "folder": "case_study_3_MSD", "transcript": "case_study_3.html"},
        ],
    },
]


def _files(folder: Path, root: Path) -> List[Dict[str, Any]]:
    if not folder.is_dir():
        return []
    rows = []
    for path in sorted(folder.rglob("*")):
        if path.is_file() and not path.name.startswith("."):
            rows.append(
                {
                    "name": path.name,
                    "path": path.relative_to(root).as_posix(),
                    "size": path.stat().st_size,
                    "kind": payloads.file_kind(path),
                }
            )
    return rows


def catalog() -> List[Dict[str, Any]]:
    '''The case studies with their transcripts and file lists, read from disk.

    Returns:
    ----------
    studies (list): each study with its runs; a run lists the transcript URL and its `input` and `output` files.
    '''

    root = CASE_STUDIES_ROOT
    studies: List[Dict[str, Any]] = []
    for study in CASE_STUDIES:
        runs = []
        for run in study["runs"]:
            folder = root / run["folder"]
            transcript = folder / run["transcript"]
            runs.append(
                {
                    "id": run["id"],
                    "label": run["label"],
                    "transcript": f"{CASE_FILES_PATH}/{transcript.relative_to(root).as_posix()}"
                    if transcript.is_file()
                    else None,
                    "inputs": _files(folder / "input", root),
                    "outputs": _files(folder / "output", root),
                }
            )
        studies.append({**{k: v for k, v in study.items() if k != "runs"}, "runs": runs})
    return studies


def _run(study_id: str, run_id: str) -> Dict[str, Any]:
    '''One run of the catalog, or a 404. Ids come from the URL, so they are only ever looked up.'''

    for study in catalog():
        if study["id"] == study_id:
            for run in study["runs"]:
                if run["id"] == run_id:
                    return run
    raise HTTPException(status_code=404, detail="No such case study run.")


def _transcript_path(study_id: str, run_id: str) -> Path:
    for study in CASE_STUDIES:
        if study["id"] == study_id:
            for run in study["runs"]:
                if run["id"] == run_id:
                    return CASE_STUDIES_ROOT / run["folder"] / run["transcript"]
    raise HTTPException(status_code=404, detail="No such case study run.")


ROUTER = APIRouter()


@ROUTER.get("/api/case-studies")
async def list_case_studies() -> List[Dict[str, Any]]:
    return catalog()


@ROUTER.get("/api/case-studies/{study_id}/{run_id}/entries")
async def run_entries(study_id: str, run_id: str) -> Dict[str, Any]:
    '''The run's transcript as workspace entries, for the Summary and Detail trace views.'''

    path = _transcript_path(study_id, run_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="The transcript for this run is not available.")
    return {"entries": await asyncio.to_thread(case_transcripts.read_entries, path)}


@ROUTER.get("/api/case-studies/{study_id}/{run_id}/preview")
async def preview(study_id: str, run_id: str, path: str) -> Dict[str, Any]:
    '''A preview of one of the run's files. Only a path the run lists is opened, never one the caller composes.'''

    run = _run(study_id, run_id)
    listed = {row["path"]: row for row in run["inputs"] + run["outputs"]}
    row = listed.get(path)
    if row is None:
        raise HTTPException(status_code=404, detail="File not found.")
    return await asyncio.to_thread(payloads.preview_payload, CASE_STUDIES_ROOT / row["path"], row["kind"])


def mount_files(application) -> None:
    '''Serve the archive. StaticFiles refuses paths that climb out of the directory.

    Parameters:
    ---------
    application (FastAPI): the app to mount on.
    '''

    if CASE_STUDIES_ROOT.is_dir():
        application.mount(CASE_FILES_PATH, StaticFiles(directory=CASE_STUDIES_ROOT), name="case-files")


__all__ = ["CASE_STUDIES", "ROUTER", "catalog", "mount_files"]
