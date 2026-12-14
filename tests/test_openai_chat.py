'''The chat-model factory: every role on the Responses API, configured the same way.

Offline. Nothing here reaches OpenAI: the request a model *would* send is built with
langchain-openai's own serializer, and the stream is replayed from fixed chunks. What
the live API did with each of these settings was checked by hand when they were
chosen; see the module docstring of `backend/utils/openai_chat.py`.
'''

from __future__ import annotations

import asyncio
import os
from typing import Any, List

from langchain_core.messages import AIMessage, AIMessageChunk, HumanMessage, ToolMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from tests.fakes import responses_blocks, tool_call


def _model(**kwargs: Any):
    import backend.utils.openai_chat as openai_chat

    original = openai_chat.OPENAI_API_KEY
    openai_chat.OPENAI_API_KEY = "sk-test-not-a-real-key"
    try:
        return openai_chat.build_chat_model("gpt-6.1-terra", **kwargs)
    finally:
        openai_chat.OPENAI_API_KEY = original


def test_every_model_is_built_for_the_responses_api() -> None:
    model = _model()
    assert model.use_responses_api is True
    assert model.output_version == "responses/v1"
    assert model.store is False
    assert model.include == ["reasoning.encrypted_content"]
    assert model.disable_streaming is False

    payload = model._get_request_payload([HumanMessage(content="hi")])
    assert "input" in payload and "messages" not in payload, sorted(payload)
    assert payload["store"] is False
    assert payload["include"] == ["reasoning.encrypted_content"]


def test_a_structured_output_model_never_streams() -> None:
    '''Streamed structured output on the Responses API is refused for `ContextDigest`.'''

    assert _model(stream=False).disable_streaming is True


def test_the_retired_models_are_gone_from_config() -> None:
    import app.config as config

    named = [
        value
        for key, value in vars(config).items()
        if key.endswith("_MODEL") and isinstance(value, str)
    ]
    assert not [name for name in named if name.startswith(("gpt-5-mini", "gpt-5-nano"))], named
    # The defaults, unless a deployment overrides them in its environment.
    if "RESEARCH_MODEL" not in os.environ:
        assert config.RESEARCH_MODEL == "gpt-6.1-terra"
    if "APPROVAL_JUDGE_MODEL" not in os.environ:
        assert config.APPROVAL_JUDGE_MODEL == "gpt-6-luna"


class _Recorder:
    '''Stands in for the run manager: records what the callbacks were handed.'''

    def __init__(self) -> None:
        self.chunks: List[ChatGenerationChunk] = []

    async def on_llm_new_token(self, token: str, *, chunk: ChatGenerationChunk, **_: Any) -> None:
        self.chunks.append(chunk)


def test_every_streamed_chunk_carries_the_response_id() -> None:
    '''Only `response.created` carries the id; the rest are stamped before the callback.

    Unstamped, the text chunks arrive as `lc_run--…` while the finished message is
    `resp_…`, and the timeline matches them only through its per-block fallback.
    '''

    raw = [
        AIMessageChunk(content=[], id="resp_abc"),
        AIMessageChunk(content=[{"type": "reasoning", "id": "rs_1", "summary": [], "index": 0}]),
        AIMessageChunk(content=[{"type": "text", "text": "# Response ", "index": 1}]),
        AIMessageChunk(content=[{"type": "text", "text": "Summary", "index": 1}]),
    ]

    async def parent_astream(self, messages, stop=None, run_manager=None, **kwargs):
        assert run_manager is None, "the parent must not fire the callback with an unstamped chunk"
        for message in raw:
            yield ChatGenerationChunk(message=message.model_copy())

    model = _model()
    recorder = _Recorder()
    original = ChatOpenAI._astream
    ChatOpenAI._astream = parent_astream
    try:

        async def collect():
            return [
                chunk
                async for chunk in model._astream([HumanMessage(content="hi")], run_manager=recorder)
            ]

        yielded = asyncio.run(collect())
    finally:
        ChatOpenAI._astream = original

    assert [chunk.message.id for chunk in yielded] == ["resp_abc"] * 4
    assert [chunk.message.id for chunk in recorder.chunks] == ["resp_abc"] * 4
    merged = yielded[0].message
    for chunk in yielded[1:]:
        merged = merged + chunk.message
    assert merged.id == "resp_abc"
    assert merged.text == "# Response Summary"


def test_the_request_after_keep_tool_calls_sends_no_orphaned_call() -> None:
    '''What langchain-openai's own serializer sends, not what the message claims.'''

    from core.agents.context import keep_tool_calls

    turn = AIMessage(
        content="",
        id="resp_1",
        tool_calls=[
            tool_call("plan_update", {"step": 1}, "p0"),
            tool_call("transfer_to_data_agent", {}, "h1"),
        ],
    )
    turn = turn.model_copy(update={"content": responses_blocks(turn, "resp_1")})
    brief = ToolMessage(content="TASK BRIEF", tool_call_id="h1")

    def sent_calls(message):
        payload = _model()._get_request_payload([HumanMessage(content="go"), message, brief])
        return [item["call_id"] for item in payload["input"] if item.get("type") == "function_call"]

    # The defect: editing `tool_calls` alone still sends the sibling call.
    assert sent_calls(turn.model_copy(update={"tool_calls": [turn.tool_calls[1]]})) == ["p0", "h1"]
    # The fix sends only the answered one, and keeps the reasoning item.
    reduced = keep_tool_calls(turn, ["h1"])
    assert sent_calls(reduced) == ["h1"]
    payload = _model()._get_request_payload([HumanMessage(content="go"), reduced, brief])
    reasoning = [item for item in payload["input"] if item.get("type") == "reasoning"]
    assert reasoning and reasoning[0]["encrypted_content"] == "enc-1", payload["input"]


def test_a_chat_completions_era_history_is_still_sent() -> None:
    '''Conversations checkpointed before the switch hold string content and `call_` ids.'''

    old = [
        HumanMessage(content="Target for EGFR?"),
        AIMessage(content="", tool_calls=[tool_call("lookup", {"gene": "EGFR"}, "call_abc")], id="chatcmpl-1"),
        ToolMessage(content='{"target": "ENSG00000146648"}', tool_call_id="call_abc"),
        AIMessage(content="It is ENSG00000146648.", id="chatcmpl-2"),
        HumanMessage(content="Repeat it."),
    ]
    items = _model()._get_request_payload(old)["input"]
    kinds = [item.get("type") for item in items]
    assert kinds == ["message", "function_call", "function_call_output", "message", "message"], kinds


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
