'''An archived transcript, read into the entries the workspace renders.

The six trace pages in `case_studies/` are static HTML written by an older exporter: one
`<section class="block">` per agent turn, with tool calls and results as `<details>` and the
model's text as a pre-rendered `div.message`. They are used here as a source of content only.
This module parses them into the same entry shape `app/web/payloads.py` sends for a live
conversation (`kind`, `agent`, `variant`, `title`, `tool_count`, `html`, ...), so the case-study
page can show a run as the Summary, Detail trace and Files views the workspace has, instead of
framing the old page.

Two things are done on the way in:

- **Tool traffic is re-rendered with `app/ui/tool_display.py`**, the renderer the live
  transcript uses, so a call reads as "Built knowledge graph" with a result note rather than as
  a raw CALL / RESULT pair.
- **The model's text is sanitised.** It is inserted into this site's own page, not into a
  sandboxed frame, so only a short list of formatting tags survives, no attribute but a
  `http(s)` link survives, and `<script>` / `<style>` are dropped with their contents.

Nothing is invented. The archive records no durations and no plan file, so entries carry
`duration: None` and the page shows no plan-step table.
'''

from __future__ import annotations

from functools import lru_cache
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from app.ui import tool_display
from app.ui.chat_timeline import AGENT_TITLES

# Elements the parser must not wait for a closing tag on.
_VOID = {"br", "hr", "img", "input", "meta", "link", "wbr"}

# What survives sanitising. Everything else is unwrapped (its children are kept).
_ALLOWED_TAGS = {
    "a", "blockquote", "br", "code", "del", "em", "h1", "h2", "h3", "h4", "h5", "hr", "li",
    "ol", "p", "pre", "strong", "table", "tbody", "td", "th", "thead", "tr", "ul",
}
_DROPPED_TAGS = {"script", "style", "iframe", "object", "embed", "template"}

# The archive's agent names, mapped to the node names the live timeline uses so that the page's
# own rules (`REPORT_NODES`, `PLAN_NODES`, the stage titles) apply unchanged.
_NODE_NAMES = {"report_agent": "report_agent_complex"}


class _Node:
    '''One element of the parsed page.'''

    __slots__ = ("tag", "attrs", "children")

    def __init__(self, tag: str, attrs: Dict[str, str]) -> None:
        self.tag = tag
        self.attrs = attrs
        self.children: List[Any] = []

    @property
    def classes(self) -> List[str]:
        return (self.attrs.get("class") or "").split()


class _TreeBuilder(HTMLParser):
    '''A forgiving element tree. The exporter's markup is regular, so this stays small.'''

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.root = _Node("#root", {})
        self._stack: List[_Node] = [self.root]

    def handle_starttag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        node = _Node(tag, {key: value or "" for key, value in attrs})
        self._stack[-1].children.append(node)
        if tag not in _VOID:
            self._stack.append(node)

    def handle_startendtag(self, tag: str, attrs: List[Tuple[str, Optional[str]]]) -> None:
        self._stack[-1].children.append(_Node(tag, {key: value or "" for key, value in attrs}))

    def handle_endtag(self, tag: str) -> None:
        for position in range(len(self._stack) - 1, 0, -1):
            if self._stack[position].tag == tag:
                del self._stack[position:]
                return

    def handle_data(self, data: str) -> None:
        self._stack[-1].children.append(data)


def _parse(markup: str) -> _Node:
    builder = _TreeBuilder()
    builder.feed(markup)
    builder.close()
    return builder.root


def _walk(node: _Node):
    for child in node.children:
        if isinstance(child, _Node):
            yield child
            yield from _walk(child)


def _text(node: Any) -> str:
    if isinstance(node, str):
        return node
    return "".join(_text(child) for child in node.children)


def _serialize(node: Any) -> str:
    '''The node as safe HTML: allow-listed tags, no attributes except a web link's `href`.'''

    if isinstance(node, str):
        return escape(node)
    if node.tag in _DROPPED_TAGS:
        return ""
    inner = "".join(_serialize(child) for child in node.children)
    if node.tag not in _ALLOWED_TAGS:
        return inner
    if node.tag in _VOID:
        return f"<{node.tag}>"
    if node.tag == "a":
        href = node.attrs.get("href", "")
        if href.lower().startswith(("http://", "https://")):
            return f'<a href="{escape(href, quote=True)}" target="_blank" rel="noopener noreferrer">{inner}</a>'
        return inner
    return f"<{node.tag}>{inner}</{node.tag}>"


def _plain_text(message: _Node) -> str:
    '''A message as plain text, lists kept as lines: what a user bubble shows.'''

    lines: List[str] = []
    for child in message.children:
        if isinstance(child, str):
            if child.strip():
                lines.append(child.strip())
        elif child.tag in ("ul", "ol"):
            lines.extend(
                f"- {_text(item).strip()}" for item in child.children if isinstance(item, _Node) and item.tag == "li"
            )
        elif _text(child).strip():
            lines.append(_text(child).strip())
    return "\n".join(lines)


def _blocks(root: _Node) -> List[_Node]:
    return [
        node
        for node in _walk(root)
        if node.tag == "section" and "block" in node.classes and node.attrs.get("data-agent")
    ]


def _find(node: _Node, tag: str, css_class: str) -> Optional[_Node]:
    return next((n for n in _walk(node) if n.tag == tag and css_class in n.classes), None)


def _block_items(body: _Node) -> List[Dict[str, Any]]:
    '''A block's body as an ordered list of messages and tool calls, results attached to their call.

    A result is matched to the earliest unanswered call of the same tool, which is how the
    exporter wrote them; a call with no result is left without one.
    '''

    items: List[Dict[str, Any]] = []
    for child in body.children:
        if not isinstance(child, _Node):
            continue
        if child.tag == "details" and "tool" in child.classes:
            name = _text(_find(child, "code", "tool-name") or "").strip()
            content = _text(_find(child, "div", "tool-body") or "").strip()
            if "tool-call" in child.classes:
                items.append({"type": "call", "name": name, "args": content, "result": None})
            else:
                pending = next(
                    (i for i in items if i["type"] == "call" and i["name"] == name and i["result"] is None), None
                )
                if pending is not None:
                    pending["result"] = content
        elif child.tag == "div" and "message" in child.classes:
            items.append({"type": "message", "node": child})
    return items


def _render_items(items: List[Dict[str, Any]], variant: str) -> Dict[str, Any]:
    '''A block's items as the HTML the transcript shows, with the facts the Summary tables need.

    `last_tool` skips the hand-back to the supervisor that ends every specialist's turn: it is
    plumbing, and the Summary's "last tool call" column is meant to say what the stage did.
    '''

    sections: List[str] = []
    substantive: List[str] = []
    calls = 0
    messages = 0
    failed = 0
    for item in items:
        if item["type"] == "message":
            body = "".join(_serialize(child) for child in item["node"].children).strip()
            if body:
                messages += 1
                sections.append(
                    f"<section class='agent-message-section agent-message-section--{variant}'>{body}</section>"
                )
            continue
        name = item["name"]
        if name in tool_display.SUPPRESSED_TOOLS:
            continue
        view = tool_display.describe_call(name, item["args"])
        status, note = ("ok", "")
        if item["result"] is not None:
            status, note = tool_display.describe_result(name, item["result"])
        failed += status == "error"
        calls += 1
        if not name.startswith("transfer_back"):
            substantive.append(view.label)
        sections.append(
            tool_display.render_tool_entry(
                tool_display.ToolView(label=view.label, status=status, note=note),
                call_body=tool_display.render_call_body(name, item["args"]),
                result_body=tool_display.render_result_body(name, item["result"]) if item["result"] else "",
            )
        )
    html = f"<div class='agent-block-content agent-block-content--{variant}'>{''.join(sections)}</div>"
    return {
        "html": html,
        "tool_count": calls,
        "last_tool": substantive[-1] if substantive else None,
        "failed_tools": failed,
        "messages": messages,
    }


def _variant(node_name: str) -> str:
    if node_name == "report_agent_complex":
        return "report"
    if node_name == "planning_agent":
        return "plan"
    return "activity"


def read_entries(path: Path) -> List[Dict[str, Any]]:
    '''The entries of one archived transcript, in the shape `payloads.entry_payload` sends.

    The planning agent's last turn before execution starts is the "your plan is approved"
    acknowledgement, not a plan; it is renamed `approval_ack` so the Summary marks the plan
    above it Approved, exactly as it does live.

    Parameters:
    ---------
    path (Path): an archived transcript, `case_study_*.html`.

    Returns:
    ----------
    entries (list): a `user` entry carries `text`; a `block` entry carries `agent`, `variant`, `title`, `status`, `tool_count`, `last_tool`, `failed_tools` and its rendered `html`. `duration` is always None: the archive does not record one.
    '''

    return _cached_entries(str(path), path.stat().st_mtime_ns)


@lru_cache(maxsize=16)
def _cached_entries(path: str, mtime_ns: int) -> List[Dict[str, Any]]:
    blocks = _blocks(_parse(Path(path).read_text(encoding="utf-8")))
    names = [_NODE_NAMES.get(b.attrs["data-agent"], b.attrs["data-agent"]) for b in blocks]

    first_execution = next((i for i, n in enumerate(names) if n not in ("user", "planning_agent")), None)
    if first_execution is not None and first_execution > 0 and names[first_execution - 1] == "planning_agent":
        names[first_execution - 1] = "approval_ack"

    entries: List[Dict[str, Any]] = []
    for block, name in zip(blocks, names):
        if name == "user":
            message = _find(block, "div", "message")
            text = _plain_text(message) if message else ""
            # One archive has a blank approval turn; an empty bubble says nothing.
            if text:
                entries.append({"i": len(entries), "kind": "user", "text": text})
            continue
        body = _find(block, "div", "block-body")
        variant = _variant(name)
        rendered = _render_items(_block_items(body) if body else [], variant)
        # A report agent that only handed control back wrote no report. Three of the archived
        # runs end that way; showing an empty Report card would claim an answer that is not there.
        if variant == "report" and not rendered["messages"]:
            variant = "activity"
            rendered = _render_items(_block_items(body) if body else [], variant)
        entries.append(
            {
                "i": len(entries),
                "kind": "block",
                "id": block.attrs.get("id"),
                "agent": name,
                "variant": variant,
                "title": AGENT_TITLES.get(name, name),
                "status": "done",
                "duration": None,
                "tool_count": rendered["tool_count"],
                "last_tool": rendered["last_tool"],
                "failed_tools": rendered["failed_tools"],
                "html": rendered["html"],
            }
        )
    return entries


__all__ = ["read_entries"]
