'''Chat models, all of them from the Open LLM service.

Every chat model in the system is built here, so the API it talks to and the shape of
what it returns are decided in one place. Model *ids* still live only in
`app/config.py`; this module decides how a model is called, not which one.

The service is SciLifeLab's: an OpenAI-*compatible* Chat Completions endpoint in front
of open-weight models. `langchain-openai` is the client because that is the protocol,
not because there is an OpenAI account behind it — there is not. What was checked
against the live endpoint before this replaced the OpenAI backend:

* **Tool calling**, which the whole system rests on, and `with_structured_output` for
  both the flat schemas and the nested `ContextDigest` that the Responses API used to
  refuse when streamed.
* **Streaming**, and that a streamed chunk and the finished message share one id all
  the way through the graph — which is what the timeline's de-duplication keys on.
  That is also why `ResponsesChatOpenAI`, the subclass that stamped the response id
  onto every chunk, is gone: Chat Completions puts the id on each chunk itself.
* **Vision**, for the SOP indexer's figure descriptions.
* That `/responses` does **not** exist: a request there is answered `405 Method Not
  Allowed`. So `AIMessage.content` is a plain string again, with no `reasoning` or
  `function_call` blocks, and there is no server-side reasoning to replay.

Conversations checkpointed under the Responses API are still in the SQLite file under
`persistence/`, still hold list content with `reasoning` and `function_call` blocks,
and still load: `coerce_text` takes either shape, and `declared_call_ids` /
`keep_tool_calls` look inside `content` only when it is a list. Do not simplify those
on the grounds that nothing produces blocks any more — the checkpoints do.

Two settings that are not obvious:

* `temperature` is sent, where the OpenAI reasoning models rejected one.
* `OPENLLM_EXTRA_BODY` goes to the serving stack untouched. Its default turns Qwen3's
  thinking mode off: left on, the `<think>` block arrives as ordinary content and
  lands in the transcript and in the report. It is a vLLM chat-template argument, so
  it is not universal — Mistral-Large refuses it outright.
'''

from __future__ import annotations

from langchain_openai import ChatOpenAI

from app.config import (
    OPENLLM_API_KEY,
    OPENLLM_BASE_URL,
    OPENLLM_EXTRA_BODY,
    OPENLLM_TEMPERATURE,
    logger,
)


def build_chat_model(model_name: str, *, stream: bool = True) -> ChatOpenAI:
    '''A chat model on the Open LLM service.

    `stream=False` is for structured-output calls. It is kept from the Responses-API
    build, where a streamed nested schema was refused outright; this endpoint accepts
    either, but a helper whose output is JSON has nothing to show token by token, and
    one code path is easier to reason about than two.

    Parameters:
    ---------
    model_name (str): the served model id, from `app/config.py`.
    stream (boolean): whether the model may stream when a caller asks it to.

    Returns:
    ----------
    model (ChatOpenAI): the configured chat model.
    '''

    if not OPENLLM_API_KEY:
        raise RuntimeError("OPENLLM_API_KEY is not set; put it in .env before starting the app.")
    extra = {"extra_body": dict(OPENLLM_EXTRA_BODY)} if OPENLLM_EXTRA_BODY else {}
    return ChatOpenAI(
        model=model_name,
        api_key=OPENLLM_API_KEY,
        base_url=OPENLLM_BASE_URL,
        temperature=OPENLLM_TEMPERATURE,
        disable_streaming=not stream,
        **extra,
    )


async def check_llm_connectivity(model_name: str) -> bool:
    '''One small call to the service at startup, logged either way.

    A wrong base URL, a missing key or a model id the service does not serve then
    shows up as one line in the log, rather than as a failure several layers inside
    the first run. Deliberately not fatal: the service being briefly unreachable
    should not stop the app from serving its pages, and on a personal machine the
    pages are also how you read what earlier runs produced.

    Parameters:
    ---------
    model_name (str): the model id to probe with.

    Returns:
    ----------
    reachable (boolean): whether the call came back.
    '''

    try:
        await build_chat_model(model_name, stream=False).ainvoke("ping")
    except Exception as error:
        logger.warning(
            "Open LLM service is not reachable with %s (%s: %s).",
            model_name,
            type(error).__name__,
            error,
        )
        return False
    logger.info("Open LLM service ready (%s).", model_name)
    return True
