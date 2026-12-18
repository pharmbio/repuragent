'''Entry point: one FastAPI app serves the API, the pages and their assets.

There is no separate frontend service. The pages are static HTML, CSS and JavaScript in
`app/web/static/`, mounted by the same process that runs the agents, so the whole app is
one `python main.py`, and the only database is the SQLite file under `persistence/`.

There is no sign-in. `/home` is the landing page, and its Workspace link opens the chat;
`LocalOnlyMiddleware` is what keeps the server to this machine instead.
'''

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.responses import FileResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import APP_TITLE, DATABASE_PATH, SERVER_HOST, SERVER_PORT, SUPERVISOR_MODEL, logger
from app.web import case_studies
from app.web.api import API
from app.web.guard import LocalOnlyMiddleware
from backend.db import (
    ConversationRepository,
    close_checkpointer,
    close_connection,
    get_checkpointer,
    import_legacy_conversations,
)
from backend.utils.chat_models import check_llm_connectivity
from backend.utils.retention import retention_worker

STATIC_ROOT = Path(__file__).resolve().parent / "static"

# Page name -> file.
PAGES = {
    "home": "home.html",
    "workspace": "workspace.html",
    "case-study": "case-study.html",
    "documentation": "documentation.html",
}


@asynccontextmanager
async def _lifespan(_: FastAPI):
    '''Open the database, verify the schema, carry old conversations forward, reach the LLM.

    Doing this at startup rather than lazily means an unwritable database directory
    fails on boot with one clear error, instead of surfacing as an empty sidebar later.
    The order matters: the checkpointer creates its own tables, and the legacy import
    reads them to recover conversations that predate the `conversations` table.

    The LLM check is the same idea and deliberately not fatal: the Open LLM service
    being briefly unreachable should not stop the app from serving its pages, which are
    also how you read what earlier runs produced.

    Parameters:
    ---------
    _ (FastAPI): the app, which this hook does not need.

    Returns:
    ----------
    lifespan (async generator): yields once the database is ready and the retention worker started.
    '''

    await ConversationRepository().ensure_schema()
    await get_checkpointer()
    await import_legacy_conversations()
    await check_llm_connectivity(SUPERVISOR_MODEL)
    await retention_worker.start()
    logger.info("%s ready on http://%s:%s (database: %s)", APP_TITLE, SERVER_HOST, SERVER_PORT, DATABASE_PATH)
    try:
        yield
    finally:
        await retention_worker.stop()
        await close_checkpointer()
        await close_connection()


def _page(name: str) -> FileResponse:
    # Pages are small and change with releases; the assets they load are cached.
    return FileResponse(STATIC_ROOT / PAGES[name], headers={"Cache-Control": "no-cache"})


def create_fastapi_app() -> FastAPI:
    application = FastAPI(title=APP_TITLE, lifespan=_lifespan, docs_url=None, redoc_url=None, openapi_url=None)
    application.add_middleware(LocalOnlyMiddleware)
    application.include_router(API)
    application.include_router(case_studies.ROUTER)

    @application.get("/", include_in_schema=False)
    async def root() -> Response:
        return RedirectResponse("/home", status_code=302)

    @application.get("/home", include_in_schema=False)
    async def home_page() -> Response:
        return _page("home")

    @application.get("/login", include_in_schema=False)
    async def login_redirect() -> Response:
        # The web build's sign-in page; a local install has none, so old links land home.
        return RedirectResponse("/home", status_code=301)

    @application.get("/workspace", include_in_schema=False)
    async def workspace_page() -> Response:
        return _page("workspace")

    @application.get("/case-study", include_in_schema=False)
    async def case_study_page() -> Response:
        return _page("case-study")

    @application.get("/documentation", include_in_schema=False)
    async def documentation_page() -> Response:
        return _page("documentation")

    @application.get("/resources", include_in_schema=False)
    async def resources_redirect() -> Response:
        return RedirectResponse("/documentation", status_code=301)

    @application.get("/health", include_in_schema=False)
    async def health() -> dict:
        return {"status": "ok"}

    case_studies.mount_files(application)
    application.mount("/static", StaticFiles(directory=STATIC_ROOT), name="static")
    return application


def launch() -> None:
    uvicorn.run(create_fastapi_app(), host=SERVER_HOST, port=SERVER_PORT, log_level="info")


__all__ = ["create_fastapi_app", "launch"]
