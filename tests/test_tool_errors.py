'''A tool that raises must not end the run, and an input column named like a ChEMBL column must not break annotation.

Both come from one failure: `annotate_chemicals` on a ranked table that already had a
`molecule_chembl_id` column raised `InvalidIndexError`, and because ToolNode re-raises
every error but bad-arguments ones, the whole conversation turn died with it.
'''

from __future__ import annotations

import asyncio

import pandas as pd
from langchain.agents import create_agent
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.tools import tool

from backend.utils.chemical_annotator.misc_utils import _merge_compound_row
from core.agents.agents import ContainToolErrors
from tests.fakes import AIMessage, scripted, tool_call


def test_input_column_named_like_a_chembl_column_is_kept_not_duplicated():
    row_a = {"molecule_chembl_id": "CHEMBL1", "smiles": "C"}
    row_b = {"molecule_chembl_id": "CHEMBL2", "smiles": "CC"}
    chembl_a = pd.DataFrame({"molecule_chembl_id": ["CHEMBL1"] * 2, "assay_id": [1, 2]})
    chembl_b = pd.DataFrame({"molecule_chembl_id": ["CHEMBL2"], "assay_id": [3], "extra": [9]})

    merged = [_merge_compound_row(row_a, chembl_a), _merge_compound_row(row_b, chembl_b)]
    combined = pd.concat(merged, ignore_index=True)  # raised InvalidIndexError before

    assert combined.columns.is_unique
    assert combined["input_molecule_chembl_id"].tolist() == ["CHEMBL1", "CHEMBL1", "CHEMBL2"]
    assert combined["smiles"].tolist() == ["C", "C", "CC"]


def _agent_with_failing_tool():
    @tool
    def broken(x: str) -> str:
        '''Always fails.'''
        raise ValueError("boom")

    model = scripted(
        AIMessage(content="", tool_calls=[tool_call("broken", {"x": "a"}, "c1")]),
        AIMessage(content="recovered"),
    )
    return create_agent(model=model, tools=[broken], middleware=[ContainToolErrors()]), model


def test_a_raising_tool_comes_back_as_an_error_result_and_the_run_continues():
    agent, model = _agent_with_failing_tool()
    result = asyncio.run(agent.ainvoke({"messages": [HumanMessage(content="go")]}))
    tool_messages = [m for m in result["messages"] if isinstance(m, ToolMessage)]
    assert len(tool_messages) == 1
    assert tool_messages[0].status == "error" and "boom" in tool_messages[0].content
    assert result["messages"][-1].content == "recovered"


def test_sync_path_is_contained_too():
    agent, _ = _agent_with_failing_tool()
    result = agent.invoke({"messages": [HumanMessage(content="go")]})
    assert result["messages"][-1].content == "recovered"


def test_the_users_stop_is_not_swallowed():
    from backend.utils.cancellation import ExecutionCancelled

    @tool
    def stopped(x: str) -> str:
        '''Raises the stop signal.'''
        raise ExecutionCancelled("stop")

    model = scripted(AIMessage(content="", tool_calls=[tool_call("stopped", {"x": "a"}, "c1")]))
    agent = create_agent(model=model, tools=[stopped], middleware=[ContainToolErrors()])
    try:
        asyncio.run(agent.ainvoke({"messages": [HumanMessage(content="go")]}))
    except ExecutionCancelled:
        return
    raise AssertionError("ExecutionCancelled was swallowed")
