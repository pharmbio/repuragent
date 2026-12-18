from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from langchain.agents import create_agent
from langchain.agents.middleware import AgentMiddleware
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp

from app.config import TOOL_REPEAT_LIMIT
from backend.utils.cancellation import ExecutionCancelled
from core.agents.context import AgentGraphState, bound_tool_result, build_context_middleware
from core.agents.handoff import build_handoff_tools
from core.prompts.prompts import (
    DATA_SYSTEM_PROMPT,
    PLANNING_SYSTEM_PROMPT,
    PREDICTION_SYSTEM_PROMPT,
    RESEARCH_SYSTEM_PROMPT,
    SUPERVISOR_POSTURE_FOLLOWUP,
    SUPERVISOR_POSTURE_FREE,
    SUPERVISOR_POSTURE_PLAN,
    SUPERVISOR_SYSTEM_PROMPT,
)
from core.tools.chemical_tools import annotate_chemicals
from core.tools.knowledge_graph_tools import (
    create_knowledge_graph,
    extract_drugs_from_kg,
    extract_mechanism_of_actions_from_kg,
    extract_pathways_from_kg,
    extract_proteins_from_kg,
    getDrugsforMechanisms,
    getDrugsforPathways,
    getDrugsforProteins,
    search_disease_id,
)
from core.tools.plan_tools import plan_status, plan_update
from core.tools.prediction_tools import (
    AMES_classifier,
    BBB_classifier,
    CYP1A2_classifier,
    CYP2C9_classifier,
    CYP2C19_classifier,
    CYP2D6_classifier,
    CYP3A4_classifier,
    Lipophilicity_regressor,
    PAMPA_classifier,
    PGP_classifier,
    Solubility_regressor,
    hERG_classifier,
    predict_repurposedrugs,
)
from core.tools.python_executor import python_executor, reset_python_state
from core.tools.read_files import read_files
from core.tools.research_tools import literature_search_litsense, protocol_search_sop

RESEARCH_TOOLS = [
    literature_search_litsense,
    protocol_search_sop,
    search_disease_id,
    create_knowledge_graph,
    extract_drugs_from_kg,
    extract_proteins_from_kg,
    extract_pathways_from_kg,
    extract_mechanism_of_actions_from_kg,
    getDrugsforProteins,
    getDrugsforPathways,
    getDrugsforMechanisms,
    annotate_chemicals,
    python_executor,
    reset_python_state, 
    read_files
]

PREDICTION_TOOLS = [
    CYP3A4_classifier,
    CYP2C19_classifier,
    CYP2D6_classifier,
    CYP1A2_classifier,
    CYP2C9_classifier,
    hERG_classifier,
    AMES_classifier,
    PGP_classifier,
    PAMPA_classifier,
    BBB_classifier,
    Solubility_regressor,
    Lipophilicity_regressor,
    predict_repurposedrugs,
]

DATA_TOOLS = [python_executor, reset_python_state, read_files, protocol_search_sop]

REPORT_TOOLS = [read_files, python_executor]

PLANNING_TOOLS = [
    literature_search_litsense,
    protocol_search_sop,
    read_files
]

# One posture block per route. The supervisor's tools and specialists are identical
# in all three cases and only its guidance differs, so this is a middleware
# concern rather than three separate agents.
SUPERVISOR_POSTURES: Dict[str, str] = {
    "complex": SUPERVISOR_POSTURE_PLAN,
    "simple": SUPERVISOR_POSTURE_FREE,
    "follow_up": SUPERVISOR_POSTURE_FREE,
}

def _supervisor_posture(state: Dict[str, Any]) -> str:
    category = str(state.get("task_category") or "complex")
    if category == "follow_up":
        return SUPERVISOR_POSTURE_FOLLOWUP
    return SUPERVISOR_POSTURES.get(category, SUPERVISOR_POSTURE_PLAN)


logger = logging.getLogger(__name__)


def _tool_failure(request, exc: Exception) -> ToolMessage:
    '''The tool result a model sees when its tool raised.

    Parameters:
    ---------
    request (ToolCallRequest): the call that failed.
    exc (Exception): what it raised.

    Returns:
    ----------
    message (ToolMessage): an error result answering the call, so the agent can retry or work around it.
    '''

    logger.exception("Tool %s raised", request.tool_call.get("name"))
    return ToolMessage(
        content=f"Tool error ({type(exc).__name__}): {exc}. Try different inputs or another approach; if the tool keeps failing, report it as blocked.",
        tool_call_id=request.tool_call["id"],
        name=request.tool_call.get("name"),
        status="error",
    )


def _passes_through(exc: Exception) -> bool:
    '''Whether an exception is control flow rather than a tool failure (interrupts, user stop).'''

    return isinstance(exc, (GraphBubbleUp, ExecutionCancelled))


def _call_signature(tool_call: Dict[str, Any]) -> str:
    '''A stable key for "the same call again": the tool name and its arguments.

    Arguments are compared by their repr with dict keys sorted, so two calls that differ
    only in how the model happened to order the keys count as the same call — which is
    what the agent experiences, since the tool will do the same thing either way.

    Parameters:
    ---------
    tool_call (dict): the `tool_call` from an `AIMessage`.

    Returns:
    ----------
    signature (str): the key to compare against earlier calls.
    '''

    args = tool_call.get("args")
    if isinstance(args, dict):
        rendered = repr(sorted((str(key), repr(value)) for key, value in args.items()))
    else:
        rendered = repr(args)
    return f"{tool_call.get('name')}::{rendered}"


def _consecutive_repeats(messages: List[Any], signature: str) -> int:
    '''How many times this exact call was the agent's most recent call, unbroken.

    Walks back over the agent's own turns, newest first, and stops at the first call that
    is something else. Only an unbroken run counts: an agent that alternates between two
    calls is making a choice, however poor, while one that has sent the same call three
    times running has stopped choosing.

    Parameters:
    ---------
    messages (list): the agent's message list, oldest first.
    signature (str): the signature of the call about to run.

    Returns:
    ----------
    repeats (int): how many identical calls immediately precede this one.
    '''

    repeats = 0
    for message in reversed(messages):
        calls = getattr(message, "tool_calls", None)
        if not calls:
            continue
        for call in reversed(calls):
            if _call_signature(call) != signature:
                return repeats
            repeats += 1
    return repeats


def _repeat_refusal(request, repeats: int) -> ToolMessage:
    '''The tool result that answers a call the guard would not run.

    Phrased like `validate_brief` and `plan_update`: what was not done, why, and that the
    way out is a different approach — delivered as the newest thing in the agent's context
    rather than as a rule in a system prompt it has already read past. Deliberately short
    and without suggestions. Which approach to try instead is the agent's to choose, and
    it has its own tools and its brief to choose from; a list of hints here would be this
    middleware doing the specialist's thinking for it, and would have to name tools that
    not every agent holds.

    Parameters:
    ---------
    request (ToolCallRequest): the call being refused.
    repeats (int): how many identical calls came immediately before it.

    Returns:
    ----------
    message (ToolMessage): an error result answering the call, so pairing stays valid.
    '''

    name = request.tool_call.get("name")
    logger.warning("Refused repeat #%d of %s", repeats + 1, name)
    previous = "The previous one" if repeats == 1 else f"The previous {repeats}"
    return ToolMessage(
        content=(
            f"Refused: this is call {repeats + 1} of `{name}` with identical arguments, "
            f"and it was not run. {previous} returned the same thing, so this one would "
            "too. Try another approach."
        ),
        tool_call_id=request.tool_call["id"],
        name=name,
        status="error",
    )


class RefuseRepeatedToolCalls(AgentMiddleware):
    '''Stop an agent that has stopped choosing, by refusing the Nth identical call.

    Observed on the Open LLM service: a data agent re-sent one byte-identical
    `python_executor` call 22 times, each generating exactly 492 tokens, until
    `RECURSION_LIMIT` ended the run with nothing recorded. An earlier run did the same
    107 times. Neither was a decoding accident that sampling fixes — the tool is
    deterministic, so the result never changed, and nothing in the loop could make the
    next turn differ. `OPENLLM_TEMPERATURE` is a contributing setting, not the cure:
    measured over four completions of one prompt, raising it from 0 to 0.7 moved
    distinct outputs from 1 of 4 to 3 of 4 and a real run looped anyway.

    `DATA_SYSTEM_PROMPT` already says to recover by changing the approach rather than
    repeating it, and the agent repeated anyway: obeying that rule needs the model to
    notice the repeat, which is exactly what it is failing to do. So this is enforced
    where it can be checked rather than taught where it can be read past — the same split
    `validate_brief` makes, and the refusal arrives the same way, as the tool result.

    The first `TOOL_REPEAT_LIMIT - 1` identical calls run normally: a retry after a
    transient failure is legitimate work. Only an unbroken run is counted, so an agent
    alternating between two calls is left alone.
    '''

    def _refusal(self, request) -> Optional[ToolMessage]:
        if TOOL_REPEAT_LIMIT <= 0:
            return None
        state = request.state
        if isinstance(state, dict):
            messages = state.get("messages") or []
        else:
            messages = getattr(state, "messages", None) or []
        signature = _call_signature(request.tool_call)
        repeats = _consecutive_repeats(messages, signature)
        if repeats >= TOOL_REPEAT_LIMIT - 1:
            return _repeat_refusal(request, repeats)
        return None

    def wrap_tool_call(self, request, handler):
        return self._refusal(request) or handler(request)

    async def awrap_tool_call(self, request, handler):
        return self._refusal(request) or await handler(request)


class ContainToolErrors(AgentMiddleware):
    '''Turn a tool's exception into an error result instead of ending the run.

    ToolNode's default handler re-raises everything except bad-arguments errors, so one
    failing tool (an unexpected pandas error inside a ChEMBL annotation, say) used to
    abort the whole conversation turn. Interrupts and the user's stop pass through.
    Both hooks are defined because the run is async but a sync-only hook is rejected there.
    '''

    def wrap_tool_call(self, request, handler):
        try:
            return handler(request)
        except Exception as exc:
            if _passes_through(exc):
                raise
            return _tool_failure(request, exc)

    async def awrap_tool_call(self, request, handler):
        try:
            return await handler(request)
        except Exception as exc:
            if _passes_through(exc):
                raise
            return _tool_failure(request, exc)


def _build(
    *,
    model,
    name: str,
    prompt: str,
    tools: List[Any],
    compress: bool,
    posture_block: Optional[Callable[[Dict[str, Any]], str]] = None,
    include_plan: bool = True,
    include_artifacts: bool = True,
    include_episodes: bool = False,
    include_goal: bool = True,
    isolated: bool = False,
    collapse_delegations: bool = False,
):
    return create_agent(
        model=model,
        tools=tools,
        system_prompt=prompt,
        name=name,
        state_schema=AgentGraphState,
        middleware=[
            # Outermost, so an error result produced below is bounded like any other.
            bound_tool_result,
            # Then: a call this agent has already made twice over is refused without
            # running, so a deterministic tool cannot hold the run until the recursion
            # limit ends it. Above ContainToolErrors because it raises nothing to
            # contain, and the refusal it returns is already the shape a model expects.
            RefuseRepeatedToolCalls(),
            # An uncaught tool exception otherwise ends the whole run: ToolNode's default
            # handler re-raises everything except bad-arguments errors.
            ContainToolErrors(),
            build_context_middleware(
                role=name,
                compress=compress,
                posture_block=posture_block,
                include_plan=include_plan,
                include_artifacts=include_artifacts,
                include_episodes=include_episodes,
                include_goal=include_goal,
                isolated=isolated,
                collapse_delegations=collapse_delegations,
            )
        ],
    )


def _build_specialist(model, *, name: str, prompt: str, tools: List[Any], compress: bool):
    '''A context-isolated specialist.

    Parameters:
    ---------
    model (chat model): the model this specialist runs on.
    name (str): the node name, which is also what the handoff tool routes to.
    prompt (str): its role prompt, ending in the `WHAT TO HAND BACK` section.
    tools (list): the tools it may call.
    compress (boolean): whether older turns are folded into the carried summary.

    Returns:
    ----------
    agent (CompiledGraph): the specialist, built with `state_schema=AgentGraphState` so the scope and plan pointer reach its middleware.
    '''

    return _build(
        model=model,
        name=name,
        prompt=prompt,
        tools=tools,
        compress=compress,
        isolated=True,  # only recieving brief
        include_goal=False,
        include_plan=False,
        include_artifacts=True,
    )


def build_planning_agent(model, *, compress: bool = True):
    '''The planner: no tools, and precedent from episodic memory.

    Parameters:
    ---------
    model (chat model): the model the planner runs on.
    compress (boolean): whether older turns are folded into the carried summary.

    Returns:
    ----------
    agent (CompiledGraph): the planner — no tools, and episodic precedent in its context.
    '''

    return _build(
        model=model,
        name="planning_agent",
        prompt=PLANNING_SYSTEM_PROMPT,
        tools=PLANNING_TOOLS,
        compress=compress,
        include_plan=False,
        include_episodes=True,
    )


def build_supervisor_agent(model, *, compress: bool = True):
    '''The orchestrator: handoff tools plus the two plan-file tools.

    Parameters:
    ---------
    model (chat model): the model the supervisor runs on.
    compress (boolean): whether older turns are folded into the carried summary.

    Returns:
    ----------
    agent (CompiledGraph): the orchestrator, holding the handoff tools plus `plan_status` and `plan_update`.
    '''

    return _build(
        model=model,
        name="supervisor",
        prompt=SUPERVISOR_SYSTEM_PROMPT,
        tools=[*build_handoff_tools(), plan_status, plan_update],
        compress=compress,
        posture_block=_supervisor_posture,
        collapse_delegations=True,
    )


def build_research_agent(model, *, compress: bool = True):
    return _build_specialist(
        model, name="research_agent", prompt=RESEARCH_SYSTEM_PROMPT, tools=RESEARCH_TOOLS, compress=compress
    )


def build_prediction_agent(model, *, compress: bool = True):
    return _build_specialist(
        model, name="prediction_agent", prompt=PREDICTION_SYSTEM_PROMPT, tools=PREDICTION_TOOLS, compress=compress
    )


def build_data_agent(model, *, compress: bool = True):
    return _build_specialist(
        model, name="data_agent", prompt=DATA_SYSTEM_PROMPT, tools=DATA_TOOLS, compress=compress
    )


def build_report_agent(model, *, name: str, prompt: str, compress: bool = True):
    '''

    Parameters:
    ---------
    model (chat model): the model this report variant runs on.
    name (str): the node name, which `REPORT_NODES` styling keys off.
    prompt (str): the report format for this route.
    compress (boolean): whether older turns are folded into the carried summary.

    Returns:
    ----------
    agent (CompiledGraph): the report agent, which keeps the full view because it is the one that has to cite evidence.
    '''

    return _build(
        model=model,
        name=name,
        prompt=prompt,
        tools=REPORT_TOOLS,
        compress=compress,
    )


__all__ = [
    "DATA_TOOLS",
    "PREDICTION_TOOLS",
    "REPORT_TOOLS",
    "RESEARCH_TOOLS",
    "build_data_agent",
    "build_planning_agent",
    "build_prediction_agent",
    "build_report_agent",
    "build_research_agent",
    "build_supervisor_agent",
]
