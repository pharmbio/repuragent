'''The UI layer: tool lines, the timeline, the panels, and the output contract.

The most valuable assertions here are the two that a refactor breaks silently: the
render tuple matching the wired outputs, and id de-duplication surviving a subgraph's
re-emission of the whole transcript.
'''

from __future__ import annotations

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tests.harness import scoped_results_root


# --- One line per tool call ---------------------------------------------------


def test_tool_lines_name_the_action_not_the_function() -> None:
    from app.ui import tool_display as display

    view = display.describe_call(
        "transfer_to_research_agent",
        {
            "objective": "Build the AML knowledge graph",
            "inputs": "MONDO:0018874",
            "expected_output": "the pickle path and counts",
        },
    )
    assert view.label == "Delegated to Research Agent — Build the AML knowledge graph"

    # A conversation recorded before the structured brief still renders its objective.
    legacy = display.describe_call("transfer_to_data_agent", {"task": "Rank the candidates"})
    assert legacy.label == "Delegated to Data Agent — Rank the candidates"

    view = display.describe_call("hERG_classifier", {"smiles_input": ["CCO", "CCC", "c1ccccc1"]})
    assert view.label == "Predicted hERG inhibition · 3 compounds"

    view = display.describe_call("create_knowledge_graph", {"disease_id": "MONDO:0018874"})
    assert view.label == "Built knowledge graph · MONDO:0018874"

    view = display.describe_call(
        "python_executor", {"code": "# rank candidates by composite score\nimport pandas as pd"}
    )
    assert view.label == "Ran Python — rank candidates by composite score"

    view = display.describe_call("literature_search_litsense", {"query": "venetoclax resistance"})
    assert view.label == "Searched literature — venetoclax resistance"


def test_failures_are_visible_without_expanding() -> None:
    from app.ui import tool_display as display

    # LangChain serializes a dict-returning tool into a string, so the envelope has
    # to be decoded or every failure would render with a success tick.
    serialized = (
        '{"ok": false, "error_type": "InterpreterError", '
        '"error": "The variable `df` is not defined.", "recovery": "Load the CSV first."}'
    )
    status, note = display.describe_result("python_executor", serialized)
    assert status == "error"
    assert note.startswith("InterpreterError:")
    body = display.render_result_body("python_executor", serialized)
    assert "Load the CSV first." in body

    status, note = display.describe_result("hERG_classifier", "Error: CPSign failed for hERG")
    assert status == "error" and "CPSign failed" in note

    entry = display.render_tool_entry(
        display.ToolView(label="Ran Python", status="error", note="InterpreterError: x")
    )
    # Collapsed by default, with the outcome on the summary line.
    assert "<details" in entry and "open" not in entry.split(">")[0]
    assert "tool-entry--error" in entry and "✕" in entry


def test_prediction_shortfalls_reach_the_summary_line() -> None:
    '''A model that silently drops compounds must not look like a clean run.'''

    from app.ui import tool_display as display

    result = (
        "/tmp/u/c/hERG_results.csv\n\n[warning] 18 of 20 structures were predicted. "
        "CPSign could not featurize 2: CCO, C."
    )
    status, note = display.describe_result("hERG_classifier", result)
    assert status == "ok"
    assert "18 of 20" in note


def test_plan_traffic_is_suppressed() -> None:
    from app.ui.tool_display import SUPPRESSED_TOOLS

    assert SUPPRESSED_TOOLS == {"plan_update", "plan_status"}


# --- The timeline -------------------------------------------------------------


def _state():
    from app.state import UIState

    return UIState(current_thread_id="conv")


def test_a_call_and_its_result_render_as_one_entry() -> None:
    from app.ui.chat_timeline import process_chunk

    state = _state()
    call = AIMessage(
        content="Delegating.",
        name="supervisor",
        id="m1",
        tool_calls=[{"name": "transfer_to_research_agent", "args": {"task": "kg"}, "id": "c1"}],
    )
    assert process_chunk(state, {"supervisor": {"messages": [call]}})
    block = state.agent_blocks[state.last_agent_block_id]
    entries = [item for item in block["items"] if item["type"] == "tool_call"]
    assert len(entries) == 1 and entries[0]["status"] == "running"

    # The result is committed by the subgraph, under a different node name, and must
    # still land on the supervisor's call — attribution is by tool_call_id.
    result = ToolMessage(content="Delegated", name="transfer_to_research_agent", tool_call_id="c1", id="m2")
    assert process_chunk(state, {"execution": {"messages": [result]}})
    entries = [item for item in block["items"] if item["type"] == "tool_call"]
    assert len(entries) == 1 and entries[0]["status"] == "ok"


def test_a_reemitted_transcript_renders_once() -> None:
    '''A node wrapping a subgraph re-emits every message the subgraph produced.'''

    from app.ui.chat_timeline import process_chunk

    state = _state()
    messages = [
        HumanMessage(content="Find candidates", id="h1"),
        AIMessage(content="Working on it.", name="supervisor", id="m1"),
        AIMessage(content="Graph built.", name="research_agent", id="m2"),
    ]
    process_chunk(state, {"supervisor": {"messages": [messages[1]]}})
    process_chunk(state, {"research_agent": {"messages": [messages[2]]}})
    blocks_before = len(state.agent_blocks)
    texts_before = sum(
        1
        for block in state.agent_blocks.values()
        for item in block["items"]
        if item["type"] == "message"
    )

    # The aggregate arrives under the wrapping node's name.
    changed = process_chunk(state, {"execution": {"messages": messages}})
    texts_after = sum(
        1
        for block in state.agent_blocks.values()
        for item in block["items"]
        if item["type"] == "message"
    )
    assert not changed
    assert len(state.agent_blocks) == blocks_before
    assert texts_after == texts_before


def test_suppressed_nodes_stay_suppressed_inside_an_aggregate() -> None:
    '''Skipping a message is not enough; its id must be recorded.'''

    from app.ui.chat_timeline import process_chunk

    state = _state()
    ledger = AIMessage(content="PLAN · run 1 · 0/4 steps resolved", name="plan_init", id="p1")
    assert not process_chunk(state, {"plan_init": {"messages": [ledger]}})
    assert not state.agent_blocks

    # The same message arrives again inside the execution aggregate.
    assert not process_chunk(state, {"execution": {"messages": [ledger]}})
    rendered = [
        item
        for block in state.agent_blocks.values()
        for item in block["items"]
        if item.get("type") == "message"
    ]
    assert not rendered, "the plan ledger must never reach the transcript"


def test_streamed_text_is_replaced_by_the_completed_message() -> None:
    from langchain_core.messages import AIMessageChunk

    from app.ui.chat_timeline import process_chunk

    state = _state()
    process_chunk(state, {"report_agent_complex": {"messages": [AIMessageChunk(content="Twenty ", id="r1")]}})
    process_chunk(state, {"report_agent_complex": {"messages": [AIMessageChunk(content="candid", id="r1")]}})
    process_chunk(
        state,
        {"report_agent_complex": {"messages": [AIMessage(content="Twenty candidates, ranked.", name="report_agent_complex", id="r1")]}},
    )
    block = state.agent_blocks[state.last_agent_block_id]
    texts = [item["content"] for item in block["items"] if item["type"] == "message"]
    assert texts == ["Twenty candidates, ranked."]


def test_the_deliverable_is_styled_as_a_document() -> None:
    from app.ui.chat_timeline import process_chunk

    state = _state()
    process_chunk(
        state,
        {
            "report_agent_complex": {
                "messages": [
                    AIMessage(
                        content="# Response Summary\n\n## Answer\nTwenty candidates.",
                        name="report_agent_complex",
                        id="r1",
                    )
                ]
            }
        },
    )
    html = state.messages[-1].content
    assert "agent-block-content--report" in html
    assert "agent-message-section--report" in html

    # A report's evidence usually arrives as a markdown table, and `table` is a
    # GFM extension the strict commonmark preset leaves off — without it the
    # pipes render verbatim and the table styling never matches anything.
    state = _state()
    process_chunk(
        state,
        {
            "report_agent_complex": {
                "messages": [
                    AIMessage(
                        content="| Drug | hERG |\n| --- | --- |\n| Midostaurin | 0.5 |",
                        name="report_agent_complex",
                        id="r-table",
                    )
                ]
            }
        },
    )
    assert "<table>" in state.messages[-1].content

    state = _state()
    process_chunk(state, {"planning_agent": {"messages": [AIMessage(content="📋 **PLAN:** x", name="planning_agent", id="p9")]}})
    assert "agent-block-content--plan" in state.messages[-1].content


def test_snapshot_round_trip_preserves_tool_outcomes() -> None:
    from app.ui.chat_timeline import (
        export_timeline_snapshot,
        process_chunk,
        rebuild_from_timeline_snapshot,
    )

    state = _state()
    process_chunk(
        state,
        {
            "research_agent": {
                "messages": [
                    AIMessage(
                        content="Building.",
                        name="research_agent",
                        id="m1",
                        tool_calls=[{"name": "create_knowledge_graph", "args": {"disease_id": "MONDO:1"}, "id": "c1"}],
                    )
                ]
            }
        },
    )
    process_chunk(
        state,
        {"research_agent": {"messages": [ToolMessage(content="/tmp/kg.pkl", name="create_knowledge_graph", tool_call_id="c1", id="m2")]}},
    )
    snapshot = export_timeline_snapshot(state)

    restored = _state()
    assert rebuild_from_timeline_snapshot(restored, snapshot)
    block = next(iter(restored.agent_blocks.values()))
    entry = next(item for item in block["items"] if item["type"] == "tool_call")
    assert entry["status"] == "ok"
    assert entry["label"].startswith("Built knowledge graph")
    # A block that was mid-stream must not come back with a live spinner.
    assert all(
        (message.metadata or {}).get("status") != "pending"
        for message in restored.messages
        if message.role == "assistant"
    )


# --- What the browser is sent -------------------------------------------------


def test_retrieval_results_are_shown_in_full() -> None:
    """The passage is the finding: a reader checking a cited claim has to see the
    same text the agent was handed, not its head and tail."""

    from app.ui import tool_display as display

    # Above MAX_INLINE_RESULT_CHARS, and near a real 3-parent SOP result.
    passage = "Content: " + ("phospholipidosis threshold " * 500)
    assert len(passage) > display.MAX_INLINE_RESULT_CHARS

    for name in display.FULL_RESULT_TOOLS:
        body = display.render_result_body(name, passage)
        assert "characters hidden" not in body, name
        assert passage[len(passage) // 2 : len(passage) // 2 + 60] in body, name
        # Bounded by scrolling, not by clipping, so one result cannot own the page.
        assert "tool-code-block--full" in body, name

    # Every other tool keeps the clip.
    other = display.render_result_body("annotate_chemicals", passage)
    assert "characters hidden" in other
    assert "tool-code-block--full" not in other

    # A failure is clipped whatever the tool: a stack trace has no middle worth keeping.
    failed = display.render_result_body(
        "protocol_search_sop", {"ok": False, "error": passage}
    )
    assert "characters hidden" in failed


def test_the_plan_is_sent_from_the_file() -> None:
    from app.web.payloads import plan_payload
    from backend.utils import plan_store

    with scoped_results_root():
        scope = {"conversation_id": "conv"}
        plan_store.start_run(
            goal="Find AML candidates",
            steps=[
                plan_store.PlanStep(number=1, title="Build the graph", agent="research_agent"),
                plan_store.PlanStep(number=2, title="Screen ADMET", agent="prediction_agent"),
            ],
            kind="complex",
            constraints=["Phase 3 or later"],
            **scope,
        )
        plan_store.update_step(step_number=1, status="completed", note="412 drugs", **scope)

        plan = plan_payload("conv")
        assert plan["goal"] == "Find AML candidates"
        assert (plan["done"], plan["total"]) == (1, 2)
        assert plan["constraints"] == ["Phase 3 or later"]
        first, second = plan["steps"]
        assert first["status"] == "done" and first["agent"] == "Research Agent" and first["note"] == "412 drugs"
        assert second["status"] == "pending"

        # Nothing to show for a conversation with no plan.
        assert plan_payload("other") is None


def test_a_block_is_sent_with_its_header_and_rendered_body() -> None:
    from app.ui.chat_timeline import append_user_message, process_chunk
    from app.web.payloads import entries_payload, entry_hash

    state = _state()
    append_user_message(state, "Find AML candidates")
    process_chunk(
        state,
        {
            "research_agent": {
                "messages": [
                    AIMessage(
                        content="Building.",
                        name="research_agent",
                        id="m1",
                        tool_calls=[{"name": "create_knowledge_graph", "args": {"disease_id": "MONDO:1"}, "id": "c1"}],
                    )
                ]
            }
        },
    )
    user, block = entries_payload(state)
    assert user == {"i": 0, "kind": "user", "text": "Find AML candidates"}
    assert block["kind"] == "block" and block["title"] == "Research Agent"
    assert block["status"] == "pending" and block["tool_count"] == 1
    assert block["variant"] == "activity" and "tool-entry" in block["html"]

    # Equal entries hash equal, so an unchanged block is not re-sent.
    assert entry_hash(block) == entry_hash(dict(block))
    process_chunk(
        state,
        {"research_agent": {"messages": [ToolMessage(content="/tmp/kg.pkl", name="create_knowledge_graph", tool_call_id="c1", id="m2")]}},
    )
    assert entry_hash(entries_payload(state)[1]) != entry_hash(block)


def test_a_file_key_cannot_leave_the_conversation() -> None:
    import app.config as config
    import app.web.payloads as payloads
    from backend.utils.output_paths import task_file_path

    with scoped_results_root() as root:
        original = payloads._BASES[payloads.RESULTS_LABEL]
        # Resolved, as `app.config` resolves the real roots: a temp directory on macOS
        # sits behind a symlink, and a path is compared after resolving.
        root = root.resolve()
        payloads._BASES[payloads.RESULTS_LABEL] = root
        try:
            mine = task_file_path("top20.csv", conversation_id="conv")
            mine.write_text("a,b\n1,2\n")
            theirs = task_file_path("secret.csv", conversation_id="other")
            theirs.write_text("x\n")

            listed = payloads.list_files("conv")
            assert [row["name"] for row in listed] == ["top20.csv"]
            assert listed[0]["kind"] == "table" and listed[0]["role"] == "output"

            assert payloads.resolve_file("conv", listed[0]["key"]) == mine.resolve()
            # Another conversation's file, a traversal, and an unknown root are all refused.
            other_key = "results:" + theirs.resolve().relative_to(root).as_posix()
            assert payloads.resolve_file("conv", other_key) is None
            assert payloads.resolve_file("conv", "results:../../etc/passwd") is None
            assert payloads.resolve_file("conv", "elsewhere:top20.csv") is None
        finally:
            payloads._BASES[payloads.RESULTS_LABEL] = original


if __name__ == "__main__":
    from tests.harness import run_module_tests

    run_module_tests(globals())
