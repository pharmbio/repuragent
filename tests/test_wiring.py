'''The seams between modules.

Splitting a 2 700-line module into twenty leaves gaps that no import can catch: a
page calling a route the server does not have, or a method called on a collaborator
that never had it. Both are runtime errors on a user's first click, and both are
structural enough to check here.

The web build hit exactly this when sign-in moved out of the monolith: the calls
landed on the service before the methods did. This build has no sign-in, so the same
check is pointed at the conversation store's collaborator instead.
'''

from __future__ import annotations

import inspect
import pathlib
import re
from typing import List

def _browser_calls() -> List[str]:
    '''Every API path the page scripts request, with each interpolated value as `{}`.

    The scripts build a URL by concatenation (`"/api/threads/" + encodeURIComponent(id)
    + "/files"`), so a literal is followed through its `+` chain and every
    `encodeURIComponent(...)` becomes one path parameter. The query string is dropped:
    routing does not see it.

    Returns:
    ----------
    paths (list): the distinct request paths, such as `/api/threads/{}/files`.
    '''

    piece = r'(?:\s*\+\s*(?:encodeURIComponent\([^()]*(?:\([^()]*\)[^()]*)*\)|"[^"]*"))'
    chain = re.compile(r'"(/api/[^"]*)"(' + piece + r'*)')
    paths = set()
    for script in pathlib.Path("app/web/static/js").glob("*.js"):
        for head, tail in chain.findall(script.read_text(encoding="utf-8")):
            url = head
            for part in re.findall(piece, tail):
                part = part.strip().lstrip("+").strip()
                url += "{}" if part.startswith("encodeURIComponent") else part.strip('"')
            paths.add(url.split("?", 1)[0])
    return sorted(paths)


def test_every_api_call_the_pages_make_has_a_route() -> None:
    '''A renamed or removed route is a runtime error on a user's first click.

    This replaced the Gradio check that every handler matched its wired inputs: the
    seam between the browser and the server is now a URL, so the URL is what is checked.
    '''

    from app.web.server import create_fastapi_app

    templates = [
        re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", route.path) + "$")
        for route in create_fastapi_app().routes
        if getattr(route, "path", "").startswith("/api/")
    ]
    calls = _browser_calls()
    # A floor, not a count: it catches the parser silently finding nothing.
    assert len(calls) >= 12, calls
    sample = [call.replace("{}", "x") for call in calls]
    missing = [call for call, url in zip(calls, sample) if not any(t.match(url) for t in templates)]
    assert not missing, f"the pages call routes the server does not have: {missing}"


def test_repository_has_the_api_the_stores_call() -> None:
    from backend.db.repository import ConversationRepository

    for name in (
        "ensure_schema",
        "upsert_thread",
        "list_threads",
        "get_thread",
        "update_thread_title",
        "get_thread_timeline",
        "update_thread_timeline",
        "delete_thread",
        "get_blank_thread",
    ):
        assert callable(getattr(ConversationRepository, name, None)), (
            f"ConversationRepository.{name} is missing"
        )


def test_timeline_scoping_takes_a_thread() -> None:
    '''A rendered timeline belongs to one conversation, and is addressed by its id.'''

    from backend.db.repository import ConversationRepository

    for name in ("get_thread_timeline", "update_thread_timeline"):
        parameters = list(inspect.signature(getattr(ConversationRepository, name)).parameters)
        assert parameters[1] == "thread_id", (name, parameters)


def test_no_module_still_points_at_the_old_layout() -> None:
    '''Nothing may import the modules this refactor removed.'''

    stale = (
        "core.supervisor",
        "langgraph_supervisor",
        "backend.utils.kgg_tools",
        "backend.utils.research_tools",
        "backend.utils.prediction_tools",
        "backend.utils.chemical_annotator.tools",
        "persistence.memory.episodic_memory.thread_manager",
        "persistence.memory.episodic_memory.conversation",
        "kgg.kgg_apiutils",
    )
    # The three subsystems this build removes — auth, PostgreSQL, the Librarian —
    # are guarded by `test_imports`, which searches for their *names* rather than
    # their imports and would flag this list if it repeated them.
    offenders: List[str] = []
    for path in list(pathlib.Path("app").rglob("*.py")) + list(
        pathlib.Path("core").rglob("*.py")
    ) + list(pathlib.Path("backend").rglob("*.py")) + list(pathlib.Path("tests").rglob("*.py")):
        text = path.read_text()
        for name in stale:
            if name in text and "test_wiring" not in path.name:
                offenders.append(f"{path}: {name}")
    assert not offenders, "stale imports:\n  " + "\n  ".join(offenders)


def test_config_is_the_only_place_naming_a_model() -> None:
    '''Model ids belong in one file, so a deployment can change them in one place.'''

    offenders: List[str] = []
    for path in list(pathlib.Path("app").rglob("*.py")) + list(pathlib.Path("core").rglob("*.py")):
        if path.name == "config.py":
            continue
        text = path.read_text()
        for marker in ("gpt-5", "gpt-4", "claude-", "o3-", "text-embedding"):
            if marker in text:
                offenders.append(f"{path}: {marker}")
    assert not offenders, "hard-coded model ids:\n  " + "\n  ".join(offenders)


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
