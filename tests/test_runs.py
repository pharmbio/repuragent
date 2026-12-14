'''Running, stopping and watching a conversation.

Stop has to do two separate things, so both are asserted here: end the event loop and
close the stream (which abandons the graph), and raise the cancellation flag that long
tool loops check (because work already inside a synchronous tool cannot be interrupted
from outside).

The graph is replaced by a scripted event stream, so this tests the run manager rather
than the agents. A browser is simulated by a subscriber on the manager's event stream.
'''

from __future__ import annotations

import asyncio
from typing import Any, Dict, List, Tuple

from langchain_core.messages import AIMessage

from tests.harness import scoped_results_root


class FakeStream:
    '''A slow event stream that records whether it was closed.'''

    def __init__(self, events: List[Tuple[str, Any]], *, delay: float = 0.05) -> None:
        self._events = list(events)
        self._delay = delay
        self.closed = False
        self.emitted = 0

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self._events:
            raise StopAsyncIteration
        await asyncio.sleep(self._delay)
        self.emitted += 1
        return self._events.pop(0)

    async def aclose(self) -> None:
        self.closed = True


async def _none(*_args, **_kwargs):
    return None


class _Patched:
    '''Swap the graph, the database and the title write for stubs, then put them back.'''

    def __init__(self, stream: FakeStream, approval: Any = None) -> None:
        self.stream = stream
        self.approval = approval
        self.saved: Dict[str, Any] = {}

    def __enter__(self):
        import app.timeline_store as timeline_store
        import app.web.runs as runs

        async def approval(*_a, **_k):
            return self.approval

        self.saved = {
            "stream": runs.stream_langgraph_events,
            "approval": runs.read_pending_approval,
            "title": runs.update_thread_title,
            "restore": timeline_store.restore,
            "persist": timeline_store.persist,
            "files": runs.payloads.list_files,
        }
        runs.stream_langgraph_events = lambda *a, **k: self.stream
        runs.read_pending_approval = approval
        runs.update_thread_title = _none
        timeline_store.restore = _none
        timeline_store.persist = _none
        runs.payloads.list_files = lambda *a, **k: []
        return runs

    def __exit__(self, *_exc):
        import app.timeline_store as timeline_store
        import app.web.runs as runs

        runs.stream_langgraph_events = self.saved["stream"]
        runs.read_pending_approval = self.saved["approval"]
        runs.update_thread_title = self.saved["title"]
        timeline_store.restore = self.saved["restore"]
        timeline_store.persist = self.saved["persist"]
        runs.payloads.list_files = self.saved["files"]


def _chunks(count: int) -> List[Tuple[str, Any]]:
    return [
        ("chunk", {"supervisor": {"messages": [AIMessage(content=f"step {i}", name="supervisor", id=f"m{i}")]}})
        for i in range(count)
    ]


async def _collect(manager, thread: str, *, on_event=None) -> List[Dict[str, Any]]:
    seen: List[Dict[str, Any]] = []
    async for event in manager.events(thread):
        seen.append(event)
        if on_event:
            await on_event(event, len(seen))
    return seen


def _notice_texts(state) -> List[str]:
    return [
        item.get("message", "")
        for block in state.agent_blocks.values()
        for item in block["items"]
        if item.get("type") == "notice"
    ]


def test_a_run_streams_changes_to_a_watcher_and_ends_with_done() -> None:
    from app.web.runs import RunManager

    stream = FakeStream(_chunks(3) + [("complete", {"interrupted": False, "completed_at": 0})], delay=0.01)

    async def scenario():
        manager = RunManager()
        await manager.start("conv", "Find AML candidates")
        return await _collect(manager, "conv")

    with scoped_results_root(), _Patched(stream):
        events = asyncio.run(scenario())

    kinds = [event["type"] for event in events]
    assert kinds[0] == "sync" and kinds[-1] == "done"
    assert "entries" in kinds
    assert events[0]["running"] is True
    assert events[0]["entries"][0] == {"i": 0, "kind": "user", "text": "Find AML candidates"}
    # Changes carry the entry's index so the browser updates it in place.
    changed = [entry for event in events if event["type"] == "entries" for entry in event["entries"]]
    assert changed and all("i" in entry for entry in changed)


def test_a_second_start_on_a_running_conversation_is_refused() -> None:
    from app.web.runs import RunManager, RunRefused

    stream = FakeStream(_chunks(5), delay=0.05)

    async def scenario():
        manager = RunManager()
        run = await manager.start("conv", "first")
        try:
            await manager.start("conv", "second")
        except RunRefused as exc:
            refused = exc
        else:
            refused = None
        manager.stop("conv")
        await run.task
        return refused

    with scoped_results_root(), _Patched(stream):
        refused = asyncio.run(scenario())
    assert refused is not None and refused.status == 409


def test_stop_ends_the_run_and_says_so() -> None:
    from app.web.runs import RunManager
    from backend.utils import cancellation

    stream = FakeStream(_chunks(20) + [("complete", {"interrupted": False, "completed_at": 0})])
    flag: Dict[str, bool] = {}

    async def scenario():
        manager = RunManager()
        run = await manager.start("conv", "Find AML candidates")

        async def on_event(event, count):
            if count == 3:
                assert manager.stop("conv")
                # The flag a tool would see must be raised while the run is live.
                flag["during"] = cancellation.is_cancelled("conv")

        await _collect(manager, "conv", on_event=on_event)
        return manager, run

    with scoped_results_root(), _Patched(stream):
        manager, run = asyncio.run(scenario())

    assert stream.emitted < 20, stream.emitted
    assert stream.closed, "the stream must be closed so the graph is abandoned"
    assert flag["during"], "long tool loops must see the cancellation flag"

    notices = _notice_texts(run.state)
    assert notices and "You stopped this run" in notices[0]
    assert "continue from here" in notices[0]

    assert manager.active("conv") is None, "the thread must be free for the next message"
    assert not cancellation.is_cancelled("conv"), "the flag must be cleared afterwards"
    assert run.state.pending_approval is None


def test_a_new_run_is_not_killed_by_the_previous_stop() -> None:
    '''The cancellation flag is per conversation and must be cleared on start.'''

    from app.web.runs import RunManager
    from backend.utils import cancellation

    stream = FakeStream([("complete", {"interrupted": False, "completed_at": 0})], delay=0.0)

    async def scenario():
        manager = RunManager()
        cancellation.request_cancel("conv")  # left over from an earlier stop
        run = await manager.start("conv", "Try again")
        await run.task
        return run

    with scoped_results_root(), _Patched(stream):
        run = asyncio.run(scenario())

    assert not _notice_texts(run.state), "the run must not report itself as stopped"
    assert stream.emitted == 1


def test_an_unhandled_tool_error_is_surfaced_not_swallowed() -> None:
    from app.web.runs import RunManager

    class ExplodingStream(FakeStream):
        async def __anext__(self):
            await asyncio.sleep(0)
            raise RuntimeError("ChEMBL returned 503")

    stream = ExplodingStream([])

    async def scenario():
        manager = RunManager()
        run = await manager.start("conv", "Find AML candidates")
        await run.task
        return manager, run

    with scoped_results_root(), _Patched(stream):
        manager, run = asyncio.run(scenario())

    errors = [
        item
        for block in run.state.agent_blocks.values()
        for item in block["items"]
        if item.get("type") == "error"
    ]
    assert errors, "the failure must be visible in the transcript"
    assert "ChEMBL returned 503" in errors[0]["detail"]
    assert manager.active("conv") is None


def test_a_paused_conversation_resumes_instead_of_replanning() -> None:
    '''Plain input to an interrupted thread restarts from START; a resume must not.'''

    from langgraph.types import Command

    import app.web.runs as runs

    captured: Dict[str, Any] = {}
    stream = FakeStream([("complete", {"interrupted": False, "completed_at": 0})], delay=0.0)

    def fake_build(prompt, **kwargs):
        captured.update(kwargs, prompt=prompt)
        return Command(resume=prompt) if kwargs["resume"] else {"messages": []}

    async def scenario():
        manager = runs.RunManager()
        run = await manager.start("conv", "Approved. Please proceed.")
        await run.task

    original = runs.build_stream_input
    runs.build_stream_input = fake_build
    try:
        with scoped_results_root(), _Patched(stream, approval={"type": "plan_review"}):
            asyncio.run(scenario())
    finally:
        runs.build_stream_input = original

    assert captured["resume"] is True
    # A resume sends the user's words as they are; no upload paths are appended to it.
    assert captured["prompt"] == "Approved. Please proceed."


def test_complete_payload_is_parsed_into_the_approval_gate() -> None:
    from app.state import UIState
    from app.web.runs import apply_stream_event, parse_complete_payload

    interrupted, approval, completed = parse_complete_payload(
        {"interrupted": True, "approval": {"type": "plan_review", "plan": "p"}, "completed_at": 1_700_000_000}
    )
    assert interrupted and approval["plan"] == "p" and completed is not None

    # An interrupt with no readable payload is still an approval gate.
    interrupted, approval, _ = parse_complete_payload({"interrupted": True, "approval": None})
    assert interrupted and approval == {"type": "plan_review"}

    state = UIState(current_thread_id="conv")
    apply_stream_event("complete", {"interrupted": True, "approval": {"type": "plan_review"}}, state)
    assert state.pending_approval == {"type": "plan_review"}


def test_uploads_are_named_to_the_agents() -> None:
    from app.state import FileRecord
    from app.web.runs import append_file_paths

    assert append_file_paths("Rank these", []) == "Rank these"
    one = append_file_paths("Rank these", [FileRecord(path="/d/a.csv", hash=None, name="a.csv")])
    assert one.endswith("Uploaded file: /d/a.csv")
    two = append_file_paths(
        "Rank these",
        [FileRecord(path="/d/a.csv", hash=None, name="a.csv"), FileRecord(path="/d/b.csv", hash=None, name="b.csv")],
    )
    assert "- /d/a.csv" in two and "- /d/b.csv" in two


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
