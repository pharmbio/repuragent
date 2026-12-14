'''Driving runs, and letting a browser watch one.

A run is a background task that belongs to the server, not to a request. Closing the tab,
reloading, or opening the conversation on another device does not stop it; the browser
attaches to the run's event stream and gets the current state first, then changes. That
replaces the previous arrangement, where the run was a Gradio generator tied to one
websocket and a second "detached" code path kept the timeline current when nobody was
looking.

Four things here are easy to get subtly wrong:

**The output scope.** It is pinned into an explicit `contextvars.Context` that every task
of the run is created in. `asyncio.Task` copies the ambient context *at creation*, and the
loop wraps each `__anext__` in a Task so it can race the file-refresh tick, so a scope
merely set inside the streaming generator lives only in the first task's copy. From the
second event on, every tool call would fall back to `default-thread` and
write artifacts to a directory the conversation never reads.

**Stop.** Two things happen, because one is not enough. The loop breaks and closes the
stream, which abandons the graph mid-run; and a cancellation flag is set that long tool
loops check, because a knowledge-graph traversal already inside a tool cannot be
interrupted from outside, since LangChain runs sync tools in a thread pool.

**Whether a message resumes an approval.** Always asked of the graph, never remembered.
Sending plain input to an interrupted thread makes LangGraph restart from `START` and
re-plan, which used to trap users in an approval loop.

**One run per conversation.** A second start is refused, not queued: it would block on the
lock and then fire minutes later against a conversation that has moved on.
'''

from __future__ import annotations

import asyncio
import contextvars
import time
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

from app import timeline_store
from app.app_config import AppRunConfig
from app.config import FILE_LIST_REFRESH_INTERVAL_SECONDS, logger
from app.conversation_store import update_thread_title
from app.files import list_upload_files
from app.langgraph_runner import (
    build_stream_input,
    read_pending_approval,
    stream_langgraph_events,
)
from app.state import FileRecord, UIState
from app.ui.chat_timeline import (
    append_error_block,
    append_notice_block,
    append_user_message,
    finalize_active_blocks,
    process_chunk,
)
from app.web import payloads
from backend.utils import cancellation
from backend.utils.output_paths import set_current_conversation_id

APPROVE_TEXT = "Approved. Please proceed with the plan as written."
DEFAULT_APPROVAL_MESSAGE = (
    "Review the plan in the Detail trace tab. Approve it to start execution, or describe the "
    "changes you want and the planner will revise it."
)

# Token frames arrive many times a second; the browser is sent at most this often.
TOKEN_PUBLISH_SECONDS = 0.12


class RunRefused(Exception):
    '''A start that cannot proceed; `status` is the HTTP code to answer with.'''

    def __init__(self, message: str, status: int = 409) -> None:
        super().__init__(message)
        self.status = status


# --- Applying events ----------------------------------------------------------


def parse_complete_payload(
    payload: Any,
) -> Tuple[bool, Optional[Dict[str, Any]], Optional[datetime]]:
    if isinstance(payload, dict):
        interrupted = bool(payload.get("interrupted"))
        approval = payload.get("approval") if interrupted else None
        completed_at = payload.get("completed_at")
    else:
        interrupted, approval, completed_at = bool(payload), None, None

    completed = None
    if isinstance(completed_at, (int, float)):
        completed = datetime.fromtimestamp(completed_at, tz=timezone.utc)
    elif isinstance(completed_at, str):
        try:
            completed = datetime.fromisoformat(completed_at)
        except ValueError:
            completed = None
    if interrupted and not isinstance(approval, dict):
        approval = {"type": "plan_review"}
    return interrupted, approval, completed


def apply_stream_event(event_type: str, payload: Any, state: UIState) -> bool:
    '''Fold one streamed event into a timeline. True when it changed.

    Parameters:
    ---------
    event_type (str): `chunk`, `token` or `complete`.
    payload (Any): the event's contents.
    state (UIState): the state whose timeline to fold it into.

    Returns:
    ----------
    changed (boolean): True when the timeline actually changed, so a frame is only sent when it must be.
    '''

    if event_type in ("chunk", "token"):
        return process_chunk(state, payload)
    if event_type == "complete":
        _, approval, _ = parse_complete_payload(payload)
        state.pending_approval = approval
        # Resolve the live spinner once the run settles, whether it finished or
        # paused for approval.
        finalize_active_blocks(state)
        return True
    return False


def record_stream_error(state: UIState, exc: Exception) -> bool:
    state.pending_approval = None
    return append_error_block(
        state,
        "The run stopped before finishing because a tool raised an unhandled error. "
        "Your conversation is preserved. Send another message to adjust the request "
        "and continue from here.",
        title="Run interrupted",
        detail=f"{type(exc).__name__}: {exc}",
    )


def append_file_paths(prompt: str, files: List[FileRecord]) -> str:
    '''Tell the agents where the user's uploads landed.

    Parameters:
    ---------
    prompt (str): what the user typed.
    files (list): this conversation's uploads.

    Returns:
    ----------
    prompt (str): the message with the upload paths appended, so the agents know where the files landed.
    '''

    if not files:
        return prompt
    if len(files) == 1:
        return f"{prompt}\n\nUploaded file: {files[0].path}"
    return prompt + "\n\nUploaded files:\n" + "\n".join(f"- {file.path}" for file in files)


def build_conversation_context(conversation_id: Optional[str]) -> contextvars.Context:
    '''A context with this run's output scope already bound into it.

    Returned rather than entered: the scope has to survive the generator's yield
    boundaries, and `contextvars` mutations do not, because the loop below creates a
    Task per `__anext__` and each Task starts from its own copy of the ambient
    context. Spawning the run's tasks *in* this context sidesteps that entirely.

    Parameters:
    ---------
    conversation_id (str): the conversation being run.

    Returns:
    ----------
    context (contextvars.Context): a context with the output scope already bound.
    '''

    context = contextvars.copy_context()
    context.run(set_current_conversation_id, conversation_id)
    return context


def _spawn(coro, context: Optional[contextvars.Context]):
    if context is not None:
        try:
            return asyncio.get_running_loop().create_task(coro, context=context)
        except TypeError:
            # `context=` needs Python 3.11+. Older runtimes lose the pinned scope,
            # which the graph state still carries.
            logger.debug("create_task(context=...) unsupported; falling back")
    return asyncio.ensure_future(coro)


async def _events_with_ticks(
    stream: AsyncIterator[Tuple[str, Any]],
    interval: float,
    *,
    context: Optional[contextvars.Context] = None,
) -> AsyncIterator[Tuple[str, Any]]:
    '''Merge the event stream with a periodic tick.

    A single knowledge-graph build can take minutes without emitting anything, and
    files written during it (figures especially) should appear while it runs rather
    than all at once when it returns.

    Parameters:
    ---------
    stream (AsyncIterator[Tuple[str, Any]]): the graph's event stream.
    interval (float): seconds between ticks.
    context (contextvars.Context): the pinned context every task of the run is created in.

    Returns:
    ----------
    events (async iterator): `("event", item)` for each graph event and `("tick", None)` on the interval.
    '''

    iterator = stream.__aiter__()
    pending = _spawn(iterator.__anext__(), context)
    timer = asyncio.ensure_future(asyncio.sleep(interval))
    try:
        while True:
            done, _ = await asyncio.wait({pending, timer}, return_when=asyncio.FIRST_COMPLETED)
            if timer in done:
                timer = asyncio.ensure_future(asyncio.sleep(interval))
                yield ("tick", None)
            if pending in done:
                try:
                    event = pending.result()
                except StopAsyncIteration:
                    return
                yield ("event", event)
                pending = _spawn(iterator.__anext__(), context)
    finally:
        for task in (pending, timer):
            task.cancel()
            with suppress(asyncio.CancelledError, Exception):
                await task


# --- A live run ---------------------------------------------------------------


@dataclass
class Subscriber:
    queue: "asyncio.Queue[Dict[str, Any]]" = field(default_factory=asyncio.Queue)
    sent: Dict[int, str] = field(default_factory=dict)


@dataclass
class LiveRun:
    thread_id: str
    state: UIState
    started_at: float = field(default_factory=time.time)
    task: Optional[asyncio.Task] = None
    stop_requested: bool = False
    subscribers: List[Subscriber] = field(default_factory=list)
    last_plan: Optional[str] = None
    last_files: Optional[str] = None
    last_publish: float = 0.0


def _approval_payload(approval: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    if approval is None:
        return None
    return {"message": str(approval.get("message") or DEFAULT_APPROVAL_MESSAGE)}


class RunManager:
    '''The runs in flight, keyed by conversation id.'''

    def __init__(self) -> None:
        self._runs: Dict[str, LiveRun] = {}

    def active(self, thread_id: str) -> Optional[LiveRun]:
        return self._runs.get(thread_id)

    # -- Reading a conversation ------------------------------------------------

    async def load_state(self, thread_id: str) -> UIState:
        '''The conversation's state: the live one while it runs, the stored one otherwise.

        Parameters:
        ---------
        thread_id (str): the conversation.

        Returns:
        ----------
        state (UIState): its timeline, with the approval gate re-read from the graph.
        '''

        live = self._runs.get(thread_id)
        if live is not None:
            return live.state
        state = UIState()
        state.current_thread_id = thread_id
        # `restore`, not a bare snapshot read: a conversation from before the rendered
        # snapshot existed is rebuilt from its checkpoint (once), rather than opening empty.
        await timeline_store.restore(state, thread_id)
        # Whether the thread is paused is always read from the graph, never remembered.
        state.pending_approval = await read_pending_approval(thread_id)
        return state

    async def snapshot(self, thread_id: str) -> Dict[str, Any]:
        '''Everything the browser needs to draw this conversation.

        Parameters:
        ---------
        thread_id (str): the conversation.

        Returns:
        ----------
        snapshot (dict): entries, plan, files, approval gate and whether a run is in flight.
        '''

        state = await self.load_state(thread_id)
        live = self._runs.get(thread_id)
        return {
            "thread_id": thread_id,
            "running": live is not None,
            "started_at": live.started_at if live else None,
            "approval": _approval_payload(state.pending_approval),
            "entries": payloads.entries_payload(state),
            "plan": payloads.plan_payload(thread_id),
            "files": payloads.list_files(thread_id),
        }

    # -- Starting and stopping -------------------------------------------------

    async def start(self, thread_id: str, prompt: str, *, learn: bool = True) -> LiveRun:
        '''Record the user's message and start the run in the background.

        Parameters:
        ---------
        thread_id (str): the conversation.
        prompt (str): what the user typed.
        learn (boolean): whether the planner may use precedent from past conversations.

        Returns:
        ----------
        run (LiveRun): the run, already registered so a subscriber can attach.
        '''

        prompt = (prompt or "").strip()
        if not prompt:
            raise RunRefused("Write a message first.", status=422)
        if thread_id in self._runs:
            raise RunRefused("This conversation is already running. Stop it or wait for it to finish.")

        state = await self.load_state(thread_id)
        resume = state.pending_approval is not None

        uploads = [
            FileRecord(path=str(path), hash=None, name=path.name)
            for path in list_upload_files(thread_id)
        ]
        final_prompt = prompt if resume else append_file_paths(prompt, uploads)

        append_user_message(state, prompt)
        await timeline_store.persist(thread_id, state)
        if sum(1 for message in state.messages if message.role == "user") == 1:
            await update_thread_title(thread_id, prompt[:60].strip())

        state.pending_approval = None
        state.use_episodic_learning = learn
        state.current_app_config = AppRunConfig(
            user_request=final_prompt,
            conversation_id=thread_id,
            use_episodic_learning=learn,
        )

        run = LiveRun(thread_id=thread_id, state=state)
        self._runs[thread_id] = run
        cancellation.clear_cancel(thread_id)
        run.task = asyncio.create_task(self._drive(run, final_prompt, resume, learn))
        return run

    def stop(self, thread_id: str) -> bool:
        '''Ask a run to stop: end the stream, and tell running tools to give up.

        Parameters:
        ---------
        thread_id (str): the conversation.

        Returns:
        ----------
        requested (boolean): False when nothing was running.
        '''

        run = self._runs.get(thread_id)
        if run is None:
            return False
        run.stop_requested = True
        cancellation.request_cancel(thread_id)
        return True

    # -- Watching --------------------------------------------------------------

    async def events(self, thread_id: str) -> AsyncIterator[Dict[str, Any]]:
        '''The event stream for one conversation: a full `sync`, then changes until it is idle.

        Parameters:
        ---------
        thread_id (str): the conversation.

        Returns:
        ----------
        events (async iterator): `sync`, then `entries` / `plan` / `files` / `approval` as they change, ending with `done`.
        '''

        run = self._runs.get(thread_id)
        sync = await self.snapshot(thread_id)
        subscriber = Subscriber()
        # The snapshot awaits the database; the run may have ended meanwhile, and a
        # subscriber added to a finished run would wait for a `done` that never comes.
        if run is not None and self._runs.get(thread_id) is not run:
            run = None
        if run is not None:
            run.last_plan = _digest(sync["plan"])
            run.last_files = _digest(sync["files"])
            subscriber.sent = {entry["i"]: payloads.entry_hash(entry) for entry in sync["entries"]}
            run.subscribers.append(subscriber)
        yield {"type": "sync", **sync}
        if run is None:
            yield {"type": "done"}
            return
        try:
            while True:
                event = await subscriber.queue.get()
                yield event
                if event["type"] == "done":
                    return
        finally:
            with suppress(ValueError):
                run.subscribers.remove(subscriber)

    # -- The run itself --------------------------------------------------------

    def _publish(self, run: LiveRun, *, force: bool, tick: bool = False) -> None:
        '''Send each subscriber what changed since it last heard.

        Token frames are throttled: they carry only display text, and the completed
        message follows moments later.
        '''

        if not run.subscribers:
            return
        now = time.monotonic()
        if not force and now - run.last_publish < TOKEN_PUBLISH_SECONDS:
            return
        run.last_publish = now

        entries = payloads.entries_payload(run.state)
        hashes = {entry["i"]: payloads.entry_hash(entry) for entry in entries}
        for subscriber in run.subscribers:
            changed = [e for e in entries if subscriber.sent.get(e["i"]) != hashes[e["i"]]]
            if changed:
                subscriber.sent.update({e["i"]: hashes[e["i"]] for e in changed})
                subscriber.queue.put_nowait({"type": "entries", "entries": changed})

        if force or tick:
            plan = payloads.plan_payload(run.thread_id)
            digest = _digest(plan)
            if digest != run.last_plan:
                run.last_plan = digest
                self._broadcast(run, {"type": "plan", "plan": plan})
            files = payloads.list_files(run.thread_id)
            digest = _digest(files)
            if digest != run.last_files:
                run.last_files = digest
                self._broadcast(run, {"type": "files", "files": files})

    @staticmethod
    def _broadcast(run: LiveRun, event: Dict[str, Any]) -> None:
        for subscriber in run.subscribers:
            subscriber.queue.put_nowait(event)

    async def _drive(self, run: LiveRun, prompt: str, resume: bool, learn: bool) -> None:
        thread_id, state = run.thread_id, run.state
        stopped = False
        context = build_conversation_context(thread_id)
        stream = stream_langgraph_events(
            state.current_app_config,
            build_stream_input(
                prompt,
                conversation_id=thread_id,
                use_episodic_learning=learn,
                resume=resume,
            ),
            thread_id,
            check_for_interrupts=True,
        )
        self._publish(run, force=True)

        try:
            async for kind, item in _events_with_ticks(
                stream, FILE_LIST_REFRESH_INTERVAL_SECONDS, context=context
            ):
                if run.stop_requested:
                    stopped = True
                    break
                if kind == "tick":
                    self._publish(run, force=False, tick=True)
                    continue

                event_type, payload = item
                if not apply_stream_event(event_type, payload, state):
                    continue
                if event_type == "token":
                    self._publish(run, force=False)
                    continue
                # Only completed messages are written: a snapshot per streamed token
                # would cost more than it shows.
                await timeline_store.persist(thread_id, state)
                self._publish(run, force=True)
                if event_type == "complete":
                    self._broadcast(
                        run, {"type": "approval", "approval": _approval_payload(state.pending_approval)}
                    )
        except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
            logger.exception("Run failed for thread %s", thread_id)
            record_stream_error(state, exc)
            await timeline_store.persist(thread_id, state)
        finally:
            with suppress(Exception):
                await stream.aclose()
            cancellation.clear_cancel(thread_id)

        if stopped:
            self._record_stop(state)
            await timeline_store.persist(thread_id, state)

        self._publish(run, force=True, tick=True)
        self._broadcast(run, {"type": "approval", "approval": _approval_payload(state.pending_approval)})
        self._runs.pop(thread_id, None)
        self._broadcast(run, {"type": "done"})

    @staticmethod
    def _record_stop(state: UIState) -> None:
        '''Leave a visible mark that the user stopped this run.

        Resolving the spinner alone is indistinguishable from finishing normally. The
        graph checkpoint is left mid-run on purpose, so the next message continues from
        there, and the user should know that.
        '''

        state.pending_approval = None
        finalize_active_blocks(state)
        append_notice_block(
            state,
            "You stopped this run. Work already finished is saved, the plan file records "
            "how far it got, and any files it produced are listed under Files. Send "
            "another message to continue from here.",
            title="Run stopped",
        )
        state.current_app_config = None


def _digest(value: Any) -> str:
    return payloads.entry_hash({"v": value})


RUNS = RunManager()

__all__ = [
    "APPROVE_TEXT",
    "RUNS",
    "RunManager",
    "RunRefused",
    "apply_stream_event",
    "append_file_paths",
    "build_conversation_context",
    "parse_complete_payload",
    "record_stream_error",
]
