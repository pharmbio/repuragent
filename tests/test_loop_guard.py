'''The repeated-tool-call guard: an agent that stops choosing is stopped.

Replays what the Open LLM service did on a real run. A data agent re-sent one
byte-identical `python_executor` call 22 times — each generating exactly 492 tokens
against an unchanging result — until `RECURSION_LIMIT` ended the run with nothing
recorded. The handler here answers the same way every time, as a deterministic tool
does, so without the guard every call below would run.
'''

from __future__ import annotations

import asyncio
from typing import Any, List

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool

from core.agents.agents import (
    RefuseRepeatedToolCalls,
    _call_signature,
    _consecutive_repeats,
)
from tests.fakes import tool_call


def _ai(code: str, call_id: str) -> AIMessage:
    return AIMessage(content="", tool_calls=[tool_call("python_executor", {"code": code}, call_id)])


def test_the_signature_ignores_argument_order_but_not_arguments() -> None:
    same = _call_signature({"name": "t", "args": {"a": 1, "b": 2}})
    reordered = _call_signature({"name": "t", "args": {"b": 2, "a": 1}})
    different = _call_signature({"name": "t", "args": {"a": 1, "b": 3}})
    other_tool = _call_signature({"name": "u", "args": {"a": 1, "b": 2}})
    assert same == reordered, "key order is not a different call"
    assert same != different and same != other_tool


def test_only_an_unbroken_run_counts() -> None:
    '''An agent alternating between two calls is choosing badly, not looping.'''

    a, b = _ai("print(1)", "c1"), _ai("print(2)", "c2")
    signature = _call_signature(a.tool_calls[0])
    assert _consecutive_repeats([a], signature) == 1
    assert _consecutive_repeats([a, a], signature) == 2
    assert _consecutive_repeats([a, a, b], signature) == 0
    assert _consecutive_repeats([a, b, a], signature) == 1
    assert _consecutive_repeats([], signature) == 0


class _Request:
    '''Stands in for ToolCallRequest: the guard reads only these three things.'''

    def __init__(self, messages: List[Any], code: str, call_id: str) -> None:
        self.state = {"messages": messages}
        self.tool_call = tool_call("python_executor", {"code": code}, call_id)


def test_the_third_identical_call_is_refused_and_never_runs() -> None:
    guard = RefuseRepeatedToolCalls()
    ran: List[str] = []

    def handler(request):
        ran.append(request.tool_call["id"])
        return ToolMessage(content="same result", tool_call_id=request.tool_call["id"])

    history: List[Any] = [HumanMessage(content="go")]
    results = []
    for index in range(5):
        request = _Request(list(history), "print(1)", f"c{index}")
        message = guard.wrap_tool_call(request, handler)
        results.append(message)
        history.append(_ai("print(1)", f"c{index}"))
        history.append(message)

    # Two run, the rest are refused without reaching the tool.
    assert ran == ["c0", "c1"], ran
    assert [m.status for m in results] == ["success", "success", "error", "error", "error"]
    refusal = results[2].content
    assert refusal == (
        "Refused: this is call 3 of `python_executor` with identical arguments, and it "
        "was not run. The previous 2 returned the same thing, so this one would too. "
        "Try another approach."
    ), refusal
    # The refusal answers its own call, so tool pairing stays valid.
    assert results[2].tool_call_id == "c2"


def test_a_refused_call_still_pairs_with_its_tool_call() -> None:
    '''A ToolMessage that did not answer its call is refused by the chat API.'''

    from tests.harness import tool_pairing_problems

    guard = RefuseRepeatedToolCalls()
    handler = lambda request: ToolMessage(content="r", tool_call_id=request.tool_call["id"])
    history: List[Any] = [HumanMessage(content="go")]
    for index in range(4):
        request = _Request(list(history), "print(1)", f"c{index}")
        history.append(_ai("print(1)", f"c{index}"))
        history.append(guard.wrap_tool_call(request, handler))
    assert not tool_pairing_problems(history), tool_pairing_problems(history)


def test_the_async_hook_refuses_the_same_way() -> None:
    '''The run is streamed, so the async hook is the one production uses.'''

    guard = RefuseRepeatedToolCalls()
    ran: List[str] = []

    async def handler(request):
        ran.append(request.tool_call["id"])
        return ToolMessage(content="same", tool_call_id=request.tool_call["id"])

    async def drive():
        history: List[Any] = [HumanMessage(content="go")]
        out = []
        for index in range(4):
            request = _Request(list(history), "print(1)", f"c{index}")
            message = await guard.awrap_tool_call(request, handler)
            out.append(message)
            history.append(_ai("print(1)", f"c{index}"))
            history.append(message)
        return out

    results = asyncio.run(drive())
    assert ran == ["c0", "c1"], ran
    assert [m.status for m in results] == ["success", "success", "error", "error"]


def test_a_differing_argument_resets_the_count() -> None:
    '''Changing the code is the response the refusal asks for; it must work.'''

    guard = RefuseRepeatedToolCalls()
    ran: List[str] = []
    handler = lambda request: (ran.append(request.tool_call["id"]),
                               ToolMessage(content="r", tool_call_id=request.tool_call["id"]))[1]

    history: List[Any] = [HumanMessage(content="go"), _ai("print(1)", "c0"), _ai("print(1)", "c1")]
    # The third identical call is refused...
    assert guard.wrap_tool_call(_Request(list(history), "print(1)", "c2"), handler).status == "error"
    # ...but a different one runs.
    assert guard.wrap_tool_call(_Request(list(history), "print(2)", "c3"), handler).status == "success"
    assert ran == ["c3"], ran


def test_the_guard_is_installed_on_every_agent() -> None:
    '''A guard on only the data agent would leave the other four able to loop.'''

    import inspect

    from core.agents import agents

    source = inspect.getsource(agents._build)
    assert "RefuseRepeatedToolCalls()" in source, "the guard must be in the shared builder"


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
