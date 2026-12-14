'''OpenAI chat models, over the Responses API.

Every chat model in the system is built here, so the API it talks to and the shape of
what it returns are decided in one place. Model *ids* still live only in
`app/config.py`; this module decides how a model is called, not which one.

Four settings, each of which was checked against the live API before being chosen:

* `use_responses_api=True` — explicit, rather than inferred from the model name or
  the call's arguments, so every role talks to the same endpoint.
* `output_version="responses/v1"` — set explicitly so `LC_OUTPUT_VERSION` in the
  environment cannot change it. `AIMessage.content` is then a **list of blocks**
  (`reasoning`, `text`, `function_call`), never a string. Anything that reads a
  model's words must go through `coerce_text` / `message.text`, not `str(content)`.
* `store=False` — nothing is kept server-side, as with Chat Completions. The
  alternative references earlier output by item id (`rs_…`, `msg_…`), and those
  expire while a conversation in the SQLite checkpoint does not: a follow-up weeks later would
  fail on an id the API no longer holds.
* `include=["reasoning.encrypted_content"]` — what makes `store=False` keep its
  reasoning. Each reasoning item comes back encrypted and is replayed as-is on the
  next call, so an agent's tool loop keeps the reasoning that led to its tool call.
  Replay was checked same-model and across gpt-5.2 / gpt-6.1-terra / gpt-6-luna in
  both directions, because the report agent reads the supervisor's messages.

`ResponsesChatOpenAI` keeps one id per reply. In a Responses stream only the first
chunk (`response.created`) carries the response id; the text chunks after it reach
the callbacks as `lc_run--<run id>`, while the finished message is `resp_…`. The
timeline still renders correctly without this — it falls back to the block's latest
streamed entry when the finished message's id is unknown (measured live) — but then
correctness rests on that fallback. Chat Completions gave every chunk and the finished
message the same `chatcmpl-…` id; this restores that, so the match is by id again.

A content block can also carry a tool call on its own: a `function_call` block is
sent whether or not `tool_calls` still lists it. Code that removes a tool call from
an `AIMessage` must remove both — see `keep_tool_calls` in `core/agents/context.py`.
'''

from __future__ import annotations

from typing import Any, AsyncIterator, Iterator, List, Optional

from langchain_core.messages import BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_openai import ChatOpenAI

from app.config import OPENAI_API_KEY

RESPONSES_API_SETTINGS = {
    "use_responses_api": True,
    "output_version": "responses/v1",
    "store": False,
    "include": ["reasoning.encrypted_content"],
}


def _stamp_response_id(chunk: ChatGenerationChunk, response_id: Optional[str]) -> Optional[str]:
    '''Carry the stream's response id onto a chunk that arrived without one.

    Parameters:
    ---------
    chunk (ChatGenerationChunk): one streamed chunk, stamped in place.
    response_id (str): the id seen so far in this stream, or None before the first.

    Returns:
    ----------
    response_id (str): the id to stamp the next chunk with.
    '''

    message = chunk.message
    if message.id:
        return response_id or message.id
    if response_id:
        message.id = response_id
    return response_id


class ResponsesChatOpenAI(ChatOpenAI):
    '''`ChatOpenAI` whose streamed chunks all carry their response id.

    The callback is fired here rather than inside the parent, because the parent fires
    it before yielding — that is, before any chunk could be stamped.
    '''

    def _stream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> Iterator[ChatGenerationChunk]:
        response_id: Optional[str] = None
        for chunk in super()._stream(messages, stop=stop, run_manager=None, **kwargs):
            response_id = _stamp_response_id(chunk, response_id)
            if run_manager:
                run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk

    async def _astream(
        self,
        messages: List[BaseMessage],
        stop: Optional[List[str]] = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        response_id: Optional[str] = None
        async for chunk in super()._astream(messages, stop=stop, run_manager=None, **kwargs):
            response_id = _stamp_response_id(chunk, response_id)
            if run_manager:
                await run_manager.on_llm_new_token(chunk.text, chunk=chunk)
            yield chunk


def build_chat_model(model_name: str, *, stream: bool = True) -> ChatOpenAI:
    '''A chat model on the Responses API, configured as described above.

    `stream=False` is for structured-output calls. Inside a streamed graph run every
    model call would otherwise stream, and on the Responses API the streamed path does
    not convert a Pydantic schema to its strict form. A flat schema survives that
    (`TaskClassification`, `PlanFeedbackVerdict` were checked live); one with nested
    models and defaults does not — `ContextDigest` is refused with *"'additionalProperties'
    is required to be supplied and to be false"*. The non-streamed path converts every
    schema first, so all helpers use it rather than relying on which schemas are flat.
    Their output is JSON, not something to show token by token anyway.

    Parameters:
    ---------
    model_name (str): the OpenAI model id, from `app/config.py`.
    stream (boolean): whether the model may stream when a caller asks it to.

    Returns:
    ----------
    model (ChatOpenAI): the configured chat model.
    '''

    return ResponsesChatOpenAI(
        model=model_name,
        api_key=OPENAI_API_KEY,
        disable_streaming=not stream,
        **RESPONSES_API_SETTINGS,
    )
