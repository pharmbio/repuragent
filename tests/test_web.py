'''The web surface: pages, the local-only guard, the case-study archive, and the design rules.

No agents, and no database beyond a temporary one. The app is built without its
lifespan, so routes are exercised without opening the installation's own SQLite file.
'''

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import List

STATIC = Path("app/web/static")


def _client(**kwargs):
    from fastapi.testclient import TestClient

    from app.web.server import create_fastapi_app

    # Not used as a context manager, so the lifespan (database, retention) never runs.
    # TestClient sends `Host: testserver`, which the guard would refuse; a browser on
    # this machine sends `localhost:<port>`.
    return TestClient(create_fastapi_app(), follow_redirects=False, base_url="http://localhost:7860", **kwargs)


def test_the_pages_are_served_with_the_site_navigation() -> None:
    client = _client()
    for path in ("/home", "/workspace", "/case-study", "/documentation"):
        response = client.get(path)
        assert response.status_code == 200, path
        html = response.text
        for label in ("WORKSPACE", "CASE STUDY", "DOCUMENTATION", "GITHUB"):
            assert label in html, (path, label)
        assert 'class="brand" href="/home"' in html, path
    assert "Case studies" in client.get("/case-study").text or "Three real runs" in client.get("/case-study").text


def test_there_is_no_sign_in_and_the_root_lands_home() -> None:
    client = _client()
    assert client.get("/").headers["location"] == "/home"
    # An old link to the web build's sign-in page still lands somewhere.
    assert client.get("/login").headers["location"] == "/home"
    # Spelled in pieces so the source search in test_imports does not flag this test.
    me, auth = "/api/" + "me", "/api/" + "auth"
    assert client.get(me).status_code == 404
    assert client.get(auth + "/login").status_code in (404, 405)
    home = client.get("/home").text
    assert 'href="/workspace"' in home and "Open workspace" in home
    for word in ("password", "Sign in", "Create account", 'type="email"'):
        assert word not in home, word
    for path in STATIC.glob("**/*"):
        if path.suffix in (".html", ".js"):
            text = path.read_text()
            assert me not in text and auth not in text and "/login" not in text, path


def test_the_home_page_shows_every_collaborator_once_with_a_name_and_a_link() -> None:
    home = (STATIC / "home.html").read_text()
    grid = home[home.index('class="home-partners"'):]
    logos = re.findall(r'<a href="(https://[^"]+)"[^>]*><img src="/static/img/([^"]+)" alt="([^"]+)"></a>', grid)
    assert len(logos) == 9, logos
    assert len({name for _, name, _ in logos}) == 9
    for url, image, alt in logos:
        assert (STATIC / "img" / image).is_file(), image
        assert alt.strip(), image
    assert "Collaborators" in grid
    # One grid, not a second strip in a footer.
    assert home.count("uu_logo.png") == 1


def test_a_request_from_another_host_or_site_is_refused() -> None:
    from fastapi.testclient import TestClient

    from app.web.server import create_fastapi_app

    application = create_fastapi_app()
    # A DNS-rebinding page reaches the port under its own name.
    stranger = TestClient(application, base_url="http://attacker.example:7860")
    assert stranger.get("/health").status_code == 403
    assert stranger.get("/api/threads").status_code == 403

    client = _client()
    assert client.get("/health").json() == {"status": "ok"}
    assert TestClient(application, base_url="http://127.0.0.1:7860").get("/health").status_code == 200
    # A page elsewhere on the internet posting to localhost carries its own Origin.
    refused = client.post("/api/threads", headers={"Origin": "https://attacker.example"})
    assert refused.status_code == 403
    # Reading is not a state change, so a cross-site GET is left to the browser's own rules.
    assert client.get("/health", headers={"Origin": "https://attacker.example"}).status_code == 200


def test_the_guard_reads_hosts_with_ports_and_ipv6() -> None:
    from app.web.guard import _hostname

    assert _hostname("localhost:7860") == "localhost"
    assert _hostname("LOCALHOST") == "localhost"
    assert _hostname("[::1]:7860") == "::1"
    assert _hostname("http://127.0.0.1:7860") == "127.0.0.1"
    assert _hostname("::1") == "::1"


def test_a_thread_id_from_the_url_must_name_a_conversation_this_app_holds() -> None:
    from tests.test_db import scoped_database as temporary_database

    async def scenario() -> None:
        from app.conversation_store import create_thread
        from app.web.guard import known_thread
        from fastapi import HTTPException

        meta = await create_thread("Real")
        assert await known_thread(meta.thread_id) == meta.thread_id
        for crafted in ("../etc", "x/y", "a:b", "", "00000000-0000-0000-0000-000000000000"):
            try:
                await known_thread(crafted)
            except HTTPException as exc:
                assert exc.status_code == 404, crafted
            else:
                raise AssertionError(f"{crafted!r} was accepted")

    with temporary_database():
        asyncio.run(scenario())

    client = _client()
    for path in ("/api/threads/..%2Fsecrets", "/api/threads/a:b/files"):
        assert client.get(path).status_code == 404, path


def test_opening_the_workspace_reuses_an_empty_conversation() -> None:
    from tests.test_db import scoped_database as temporary_database

    async def scenario() -> None:
        from app.conversation_store import ensure_blank_thread, load_threads, save_timeline

        first = await ensure_blank_thread()
        again = await ensure_blank_thread()
        assert first.thread_id == again.thread_id
        assert len(await load_threads()) == 1
        # Once something has been sent to it, it is no longer the blank one.
        await save_timeline(first.thread_id, {"timeline_snapshot": [{"kind": "user"}]})
        fresh = await ensure_blank_thread()
        assert fresh.thread_id != first.thread_id
        assert len(await load_threads()) == 2

    with temporary_database():
        asyncio.run(scenario())


def test_a_conversation_carried_forward_with_checkpoints_is_not_blank() -> None:
    '''A pre-snapshot conversation has an empty timeline but a real history.'''

    from tests.test_db import scoped_database as temporary_database

    async def scenario() -> None:
        from backend.db import connection as db
        from app.conversation_store import create_thread, ensure_blank_thread

        old = await create_thread("Imported")
        await db.execute("CREATE TABLE IF NOT EXISTS checkpoints (thread_id TEXT, checkpoint_ns TEXT, checkpoint_id TEXT)")
        await db.execute("INSERT INTO checkpoints VALUES (?, '', 'c1')", (old.thread_id,))
        assert (await ensure_blank_thread()).thread_id != old.thread_id

    with temporary_database():
        asyncio.run(scenario())


def test_the_case_studies_are_catalogued_from_what_is_on_disk() -> None:
    client = _client()
    studies = client.get("/api/case-studies").json()
    assert [study["id"] for study in studies] == ["aml", "covid19", "msd"]
    covid = studies[1]
    assert len(covid["runs"]) == 4
    for study in studies:
        for run in study["runs"]:
            assert run["transcript"], (study["id"], run["id"])
            assert run["outputs"], (study["id"], run["id"])
            assert client.get(run["transcript"]).status_code == 200
    first = studies[0]["runs"][0]["outputs"][0]
    assert client.get("/case-files/" + first["path"]).status_code == 200


def _all_runs():
    client = _client()
    for study in client.get("/api/case-studies").json():
        for run in study["runs"]:
            yield client, study["id"], run


def test_every_archived_run_reads_as_workspace_entries() -> None:
    for client, study_id, run in _all_runs():
        entries = client.get(f"/api/case-studies/{study_id}/{run['id']}/entries").json()["entries"]
        label = (study_id, run["id"])
        assert entries and entries[0]["kind"] == "user", label
        assert [e["i"] for e in entries] == list(range(len(entries))), label
        agents = [e["agent"] for e in entries if e["kind"] == "block"]
        assert "planning_agent" in agents and "supervisor" in agents, label
        # The planner's last word before execution is the approval, which the Summary marks the plan with.
        assert agents.count("approval_ack") == 1, label
        for entry in entries:
            if entry["kind"] == "user":
                assert entry["text"].strip(), label
            else:
                assert entry["duration"] is None and entry["status"] == "done", label
                assert entry["variant"] != "report" or "agent-message-section--report" in entry["html"], label


def test_archived_tool_traffic_uses_the_live_tool_renderer() -> None:
    client = _client()
    entries = client.get("/api/case-studies/aml/aml/entries").json()["entries"]
    research = next(e for e in entries if e.get("agent") == "research_agent")
    assert research["tool_count"] == 12
    assert "class='tool-entry " in research["html"] and "tool-call" not in research["html"]
    assert research["last_tool"] and not research["last_tool"].startswith("Transfer back")


def test_archived_text_is_sanitised_before_it_joins_the_page() -> None:
    from app.web.case_transcripts import _parse, _serialize

    dirty = (
        '<p onclick="x()">hi <a href="javascript:alert(1)">bad</a> <a href="https://doi.org/1" onclick="x()">ok</a></p>'
        "<script>alert(1)</script><style>p{}</style><iframe src='//evil'></iframe><img src=x onerror=alert(1)>"
        "<ul><li><strong>kept</strong></li></ul>"
    )
    clean = _serialize(_parse(dirty))
    for forbidden in ("onclick", "onerror", "javascript:", "<script", "<style", "<iframe", "<img", "alert"):
        assert forbidden not in clean, forbidden
    assert '<a href="https://doi.org/1"' in clean and "<strong>kept</strong>" in clean


def test_a_report_agent_that_wrote_nothing_is_not_shown_as_a_report() -> None:
    client = _client()
    entries = client.get("/api/case-studies/covid19/constrain/entries").json()["entries"]
    last = entries[-1]
    assert last["agent"] == "report_agent_complex" and last["variant"] == "activity"
    assert not any(e.get("variant") == "report" for e in entries)


def test_a_case_file_previews_only_if_the_run_lists_it() -> None:
    client = _client()
    run = "/api/case-studies/aml/aml"
    table = next(f for f in client.get("/api/case-studies").json()[0]["runs"][0]["outputs"] if f["kind"] == "table")
    shown = client.get(f"{run}/preview", params={"path": table["path"]}).json()
    assert shown["type"] == "table" and shown["columns"] and shown["rows"]
    for path in ("../app/config.py", "/etc/hosts", "case_study_2_COVID19/primary_screen/input/anything.csv", ""):
        assert client.get(f"{run}/preview", params={"path": path}).status_code == 404, path
    assert client.get("/api/case-studies/aml/nope/entries").status_code == 404
    assert client.get("/api/case-studies/nope/aml/preview", params={"path": "x"}).status_code == 404


def test_a_table_preview_says_when_it_is_cut_short() -> None:
    import tempfile

    from openpyxl import Workbook

    from app.web.payloads import PREVIEW_ROWS, _table_preview

    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for count, cut in ((PREVIEW_ROWS - 1, False), (PREVIEW_ROWS, False), (PREVIEW_ROWS + 1, True), (5000, True)):
            body = "\n".join(f"{index},x" for index in range(count))
            for suffix, text in ((".csv", f"id,v\n{body}\n"), (".tsv", f"id\tv\n{body.replace(',', chr(9))}\n")):
                path = root / f"t{count}{suffix}"
                path.write_text(text)
                shown = _table_preview(path)
                assert shown["columns"] == ["id", "v"], path
                assert len(shown["rows"]) == min(count, PREVIEW_ROWS), (path, len(shown["rows"]))
                assert shown["truncated"] is cut, (path, shown["truncated"])

            workbook = Workbook()
            sheet = workbook.active
            sheet.append(["id", "v"])
            for index in range(count):
                sheet.append([index, "x"])
            # Formatting past the data adds empty rows that are not more data.
            sheet.cell(row=count + 50, column=1).number_format = "0.00"
            workbook.save(root / f"t{count}.xlsx")
            shown = _table_preview(root / f"t{count}.xlsx")
            assert len(shown["rows"]) == min(count, PREVIEW_ROWS), (count, len(shown["rows"]))
            assert shown["truncated"] is cut, (count, shown["truncated"])


def test_a_word_document_previews_as_its_text_in_order() -> None:
    import tempfile

    from docx import Document

    from app.web.payloads import PREVIEW_ROWS, file_kind, preview_payload

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "report.docx"
        document = Document()
        document.add_heading("Candidates", level=1)
        document.add_paragraph("Three drugs passed the filter.")
        document.add_paragraph("metformin", style="List Bullet")
        document.add_paragraph("sirolimus", style="List Bullet")
        table = document.add_table(rows=PREVIEW_ROWS + 5, cols=2)
        table.cell(0, 0).text, table.cell(0, 1).text = "drug", "score"
        merged = document.add_table(rows=1, cols=3)
        merged.cell(0, 0).merge(merged.cell(0, 1)).text = "spans two"
        document.add_heading("Method", level=2)
        document.save(path)

        assert file_kind(path) == "document"
        shown = preview_payload(path, "document")
        assert shown["type"] == "document", shown
        assert [b["kind"] for b in shown["blocks"]] == ["heading", "paragraph", "list", "table", "table", "heading"]
        assert shown["blocks"][0] == {"kind": "heading", "level": 1, "text": "Candidates"}
        assert shown["blocks"][2]["items"] == ["metformin", "sirolimus"]
        assert shown["blocks"][3]["rows"][0] == ["drug", "score"]
        assert len(shown["blocks"][3]["rows"]) == PREVIEW_ROWS
        # A merged cell is one cell, not one per grid column it covers.
        assert shown["blocks"][4]["rows"] == [["spans two", ""]]
        assert shown["truncated"] is True

        broken = Path(folder) / "broken.docx"
        broken.write_bytes(b"not a zip")
        assert preview_payload(broken, "document")["type"] == "none"


def test_a_pdf_is_shown_inline_and_html_never_is() -> None:
    from app.web.api import INLINE_TYPES
    from app.web.payloads import file_kind, preview_payload

    assert file_kind(Path("x.pdf")) == "pdf"
    assert preview_payload(Path("x.pdf"), "pdf") == {"type": "pdf"}
    assert ".pdf" in INLINE_TYPES
    assert not {".html", ".htm", ".svg"} & INLINE_TYPES


def test_the_archive_cannot_be_escaped() -> None:
    client = _client()
    for path in ("/case-files/../app/config.py", "/case-files/%2e%2e/app/config.py", "/case-files/..%2fREADME.md"):
        assert client.get(path).status_code in (400, 404), path


def test_no_directory_name_in_the_archive_needs_escaping() -> None:
    '''The source folders were literally named "output " (trailing space).'''

    from app.config import CASE_STUDIES_ROOT

    odd = [p for p in CASE_STUDIES_ROOT.rglob("*") if p.name != p.name.strip()]
    assert not odd, odd


# --- DESIGN_RULES.md, as checks ------------------------------------------------


def _css() -> str:
    return (STATIC / "css/app.css").read_text() + (STATIC / "css/tokens.css").read_text()


def test_the_red_gradient_is_used_only_where_the_rules_allow() -> None:
    allowed = (".site-nav", ".home-hero", ".hero-band")
    offenders: List[str] = []
    source = re.sub(r"/\*.*?\*/", "", (STATIC / "css/app.css").read_text(), flags=re.S)
    for selector, body in re.findall(r"([^{}]+)\{([^{}]*)\}", source):
        if "gradient" in body and not any(selector.strip().startswith(name) for name in allowed):
            offenders.append(selector.strip())
    assert not offenders, f"gradient outside the nav, home hero and hero bands: {offenders}"


def test_the_stylesheet_avoids_the_patterns_that_read_as_generated() -> None:
    css = _css().lower()
    for banned in ("backdrop-filter", "background-clip", "text-fill-color", "#667eea", "#764ba2", "bounce"):
        assert banned not in css, banned
    # Radii stay small and shadows stay out of the working surfaces.
    radii = [float(v) for v in re.findall(r"border-radius:\s*(\d+(?:\.\d+)?)px", css)]
    assert radii and max(radii) <= 6, max(radii)
    assert "box-shadow" not in css.replace("--hairline", "")


def test_no_page_or_script_uses_emoji() -> None:
    emoji = re.compile("[\U0001F300-\U0001FAFF☀-➿⭐✨]")
    offenders = [
        str(path)
        for path in list(STATIC.glob("*.html")) + list(STATIC.glob("js/*.js"))
        if emoji.search(path.read_text())
    ]
    assert not offenders, offenders


def test_scripts_parse() -> None:
    node = shutil.which("node")
    if node is None:
        return
    import subprocess

    for path in sorted(STATIC.glob("js/*.js")):
        result = subprocess.run([node, "--check", str(path)], capture_output=True, text=True)
        assert result.returncode == 0, f"{path}: {result.stderr}"


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
