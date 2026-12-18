'''The chat-model factory: every role on the Open LLM service, configured the same way.

Offline. Nothing here reaches the service: the request a model *would* send is built
with langchain-openai's own serializer. What the live endpoint did with each of these
settings was checked by hand when they were chosen; see the module docstring of
`backend/utils/chat_models.py`.

The load-bearing test is `test_a_responses_era_history_is_still_sent`. Conversations
checkpointed while this app ran on the OpenAI Responses API are still in the SQLite
file under `persistence/`, and they hold list content with `reasoning` and
`function_call` blocks that nothing produces any more. They still have to open.
'''

from __future__ import annotations

import os
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.fakes import responses_blocks, tool_call


def _model(model_name: str = "Qwen/Qwen3.8-27B", **kwargs: Any):
    import backend.utils.chat_models as chat_models

    original = chat_models.OPENLLM_API_KEY
    chat_models.OPENLLM_API_KEY = "sk-test-not-a-real-key"
    try:
        return chat_models.build_chat_model(model_name, **kwargs)
    finally:
        chat_models.OPENLLM_API_KEY = original


def _sent_tool_calls(payload: dict) -> list:
    return [call["id"] for message in payload["messages"] for call in message.get("tool_calls") or []]


def test_every_model_is_built_for_the_open_llm_service() -> None:
    model = _model()
    # Tri-state, and `None` is what makes langchain-openai choose Chat Completions.
    # The service answers /responses with 405, so the payload below is the real check.
    assert model.use_responses_api is not True
    assert model.openai_api_base == "https://openllm.scilifelab.se/api"
    assert model.disable_streaming is False

    payload = model._get_request_payload([HumanMessage(content="hi")])
    assert "messages" in payload and "input" not in payload, sorted(payload)
    assert payload["model"] == "Qwen/Qwen3.8-27B"
    # Responses-only settings must not come back: this endpoint has nowhere to put them.
    assert "store" not in payload and "include" not in payload, sorted(payload)
    # Qwen3's thinking mode off, so no <think> block reaches the transcript.
    assert payload["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}


def test_a_structured_output_model_never_streams() -> None:
    assert _model(stream=False).disable_streaming is True


def test_a_missing_key_is_refused_at_build_time() -> None:
    '''Unset, ChatOpenAI reads OPENAI_API_KEY from the environment and sends it here.'''

    import backend.utils.chat_models as chat_models

    original = chat_models.OPENLLM_API_KEY
    chat_models.OPENLLM_API_KEY = None
    try:
        chat_models.build_chat_model("Qwen/Qwen3.8-27B")
    except RuntimeError as error:
        assert "OPENLLM_API_KEY" in str(error)
    else:
        raise AssertionError("a missing OPENLLM_API_KEY must not build a model")
    finally:
        chat_models.OPENLLM_API_KEY = original


def test_the_embedding_model_is_built_for_the_same_service() -> None:
    '''And with the client-side tokenisation off, which is what makes it work at all.'''

    import backend.utils.embeddings as embeddings

    original = embeddings.OPENLLM_API_KEY
    embeddings.OPENLLM_API_KEY = "sk-test-not-a-real-key"
    try:
        model = embeddings.build_embeddings("bge-m3")
    finally:
        embeddings.OPENLLM_API_KEY = original
    assert model.model == "bge-m3"
    assert model.openai_api_base == "https://openllm.scilifelab.se/api"
    # Left on, langchain-openai sends tiktoken ids where the server expects strings.
    assert model.check_embedding_ctx_length is False


def test_no_role_is_left_pointing_at_a_model_this_service_does_not_serve() -> None:
    '''An OpenAI id means nothing here: the call comes back 400, not a wrong answer.'''

    import app.config as config

    roles = {
        key: value
        for key, value in vars(config).items()
        if key.endswith("_MODEL") and isinstance(value, str) and key != "OPENLLM_MODEL"
    }
    assert "PLANNING_MODEL" in roles and "SOP_EMBEDDING_MODEL" in roles, sorted(roles)
    stale = ("gpt-", "o1-", "o3-", "text-embedding-", "chatgpt")
    assert not {key: value for key, value in roles.items() if value.startswith(stale)}, roles
    for key, value in roles.items():
        if key not in os.environ and key != "SOP_EMBEDDING_MODEL":
            assert value == config.OPENLLM_MODEL, key


def test_the_committed_sop_index_matches_the_configured_embedding_model() -> None:
    '''The vectors in `persistence/` only mean anything to the model that made them.

    `COLLECTION_NAME` carries the model id, so a mismatch is not a wrong answer but an
    empty collection — the retriever returns nothing and the agent reports no SOP.
    '''

    import json

    from app.config import SOP_EMBEDDING_MODEL
    from backend.sop_rag.config import COLLECTION_NAME, MANIFEST_PATH

    assert SOP_EMBEDDING_MODEL == "bge-m3"
    assert COLLECTION_NAME == "sop_rag_bge-m3_c200_o50", COLLECTION_NAME
    # Guarded, because the test roots are redirected and an installation may not ship one.
    manifest_path = MANIFEST_PATH
    if not manifest_path.exists():
        from app.config import REPO_ROOT

        manifest_path = REPO_ROOT / "persistence/memory/sop_documents/ensemble/manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        assert manifest["embedding_model"] == SOP_EMBEDDING_MODEL, manifest["embedding_model"]
        assert manifest["collection_name"] == COLLECTION_NAME, manifest["collection_name"]


def test_a_responses_era_history_is_still_sent() -> None:
    '''Old checkpoints hold `reasoning` and `function_call` blocks. They must still open.

    Checked against the live endpoint: the blocks are dropped, `tool_calls` carries the
    calls, and every `tool` message still answers one — which is all the API asks.
    '''

    turn = AIMessage(
        content="",
        id="resp_1",
        tool_calls=[
            tool_call("plan_update", {"step": 1}, "p0"),
            tool_call("transfer_to_data_agent", {}, "h1"),
        ],
    )
    turn = turn.model_copy(update={"content": responses_blocks(turn, "resp_1")})
    assert [block["type"] for block in turn.content] == ["reasoning", "function_call", "function_call"]

    old = [
        HumanMessage(content="go"),
        turn,
        ToolMessage(content="ok", tool_call_id="p0"),
        ToolMessage(content="TASK BRIEF", tool_call_id="h1"),
        AIMessage(content=[{"type": "reasoning", "id": "rs_9", "summary": []},
                           {"type": "text", "text": "Done."}], id="resp_2"),
    ]
    payload = _model()._get_request_payload(old)
    assert [message["role"] for message in payload["messages"]] == [
        "user", "assistant", "tool", "tool", "assistant",
    ]
    assert _sent_tool_calls(payload) == ["p0", "h1"]
    # The reasoning block is dropped rather than sent as text the model would read.
    assert "rs_9" not in str(payload["messages"][-1])


def test_the_request_after_keep_tool_calls_sends_no_orphaned_call() -> None:
    '''What langchain-openai's own serializer sends, not what the message claims.

    On Chat Completions, editing `tool_calls` would now be enough on its own — but the
    messages this runs against come out of the checkpointer, where a call also sits in
    a `function_call` block, so `keep_tool_calls` still filters both.
    '''

    from core.agents.context import declared_call_ids, keep_tool_calls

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

    reduced = keep_tool_calls(turn, ["h1"])
    assert declared_call_ids(reduced) == ["h1"]
    payload = _model()._get_request_payload([HumanMessage(content="go"), reduced, brief])
    assert _sent_tool_calls(payload) == ["h1"]


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
