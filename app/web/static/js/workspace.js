/* Workspace: the run list, the three views of a run, and the live event stream.
 *
 * The server owns the run. This page asks for a conversation's state, then follows
 * its event stream: a full `sync` first, then only what changed. Closing the tab does
 * not stop a run, and reopening it picks the run up again from the same `sync`.
 */
(function () {
  "use strict";
  const { api, h, formatSize, formatDuration, formatWhen, renderPreview } = window.RA;

  const $ = (id) => document.getElementById(id);
  const el = {
    workspace: $("workspace"), threadList: $("thread-list"), newTask: $("new-task"),
    title: $("run-title"), sub: $("run-sub"), monitor: $("monitor"), transcript: $("transcript"),
    approval: $("approval"), approvalText: $("approval-text"), approve: $("approve"), changes: $("request-changes"),
    prompt: $("prompt"), send: $("send"), stop: $("stop"), composer: $("composer"), note: $("composer-note"),
    fileList: $("file-list"), filesCount: $("files-count"), filter: $("file-filter"), preview: $("preview"),
    dropzone: $("dropzone"), input: $("file-input"), clear: $("clear-uploads"), pick: $("pick-files"), attach: $("attach"), attachments: $("attachments"),
    learn: $("learn"), extract: $("extract-learning"),
    toast: $("toast"), sidebarToggle: $("sidebar-toggle"),
  };

  const state = {
    threads: [], currentId: null, running: false, startedAt: null,
    entries: [], plan: null, files: [], approval: null,
    pending: new Set(), pendingFor: null, tab: "monitor", selectedFile: null, stream: null, streamFor: null,
    reported: new Set(), reportedKey: "", scrolledFor: null,
  };

  // ---- Small helpers ------------------------------------------------------

  let toastTimer;
  function toast(text, kind) {
    el.toast.textContent = text;
    el.toast.dataset.kind = kind || "";
    el.toast.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { el.toast.hidden = true; }, 5000);
  }

  function fail(error) { toast(error.message || String(error), "error"); }
  const current = () => state.threads.find((t) => t.id === state.currentId) || null;

  // ---- Threads ------------------------------------------------------------

  async function loadThreads() {
    state.threads = await api("/api/threads");
    renderThreads();
  }

  function renderThreads() {
    el.threadList.replaceChildren();
    if (!state.threads.length) {
      el.threadList.append(h("p", { class: "hint", style: "padding:var(--space-3)", text: "No runs yet. Start a new task." }));
      return;
    }
    for (const thread of state.threads) {
      const row = h("div", { class: "thread", role: "listitem", tabindex: "0", "aria-current": String(thread.id === state.currentId) }, [
        h("div", { style: "min-width:0" }, [
          h("div", { class: "thread-title", title: thread.title, text: thread.title }),
          h("div", { class: "thread-meta", text: (thread.running ? "Running · " : "") + "Updated " + formatWhen(thread.updated_at) }),
        ]),
        h("button", {
          class: "thread-delete", type: "button", "aria-label": "Delete " + thread.title, text: "Delete",
          onclick: (event) => { event.stopPropagation(); removeThread(thread); },
        }),
      ]);
      row.addEventListener("click", () => openThread(thread.id));
      row.addEventListener("keydown", (event) => { if (event.key === "Enter") openThread(thread.id); });
      el.threadList.append(row);
    }
  }

  async function removeThread(thread) {
    if (!confirm("Delete “" + thread.title + "” and its files? This cannot be undone.")) return;
    try {
      await api("/api/threads/" + encodeURIComponent(thread.id), { method: "DELETE" });
      if (state.currentId === thread.id) { closeStream(); state.currentId = null; resetView(); }
      await loadThreads();
      if (!state.currentId && state.threads.length) openThread(state.threads[0].id);
    } catch (error) { fail(error); }
  }

  const noPreview = () => h("div", { class: "preview-body muted", text: "Select a file to preview it." });

  // Whatever opens a conversation, an existing one or a new one, starts on its Summary:
  // the Files tab or the Detail trace of the thread you left is not this thread's view.
  function resetView() {
    Object.assign(state, { entries: [], plan: null, files: [], approval: null, running: false, startedAt: null, selectedFile: null, scrolledFor: null });
    history.replaceState(null, "", location.pathname);
    el.preview.replaceChildren(noPreview());
    monitorScroll.pin();
    transcriptScroll.pin();
    renderAll();
    selectTab("monitor");
  }

  async function newTask() {
    closeStream();
    state.currentId = null;
    resetView();
    renderThreads();
    el.prompt.focus();
    el.workspace.dataset.sidebar = "closed";
  }

  async function openThread(id) {
    closeStream();
    state.currentId = id;
    el.workspace.dataset.sidebar = "closed";
    history.replaceState(null, "", "#" + encodeURIComponent(id));
    renderThreads();
    try {
      state.selectedFile = null;
      el.preview.replaceChildren(noPreview());
      monitorScroll.pin();
      transcriptScroll.pin();
      applySync(await api("/api/threads/" + encodeURIComponent(id)));
      selectTab("monitor");
      if (state.running) openStream(id);
    } catch (error) {
      fail(error);
      state.currentId = null;
      resetView();
    }
  }

  // ---- Event stream -------------------------------------------------------

  function closeStream() {
    if (state.stream) state.stream.close();
    state.stream = null;
    state.streamFor = null;
  }

  function openStream(id) {
    closeStream();
    const source = new EventSource("/api/threads/" + encodeURIComponent(id) + "/events");
    state.stream = source;
    state.streamFor = id;
    source.onmessage = (message) => {
      if (state.streamFor !== id) return;
      const event = JSON.parse(message.data);
      switch (event.type) {
        case "sync": applySync(event); break;
        case "entries": applyEntries(event.entries); break;
        case "plan": state.plan = event.plan; renderMonitor(); break;
        case "files": state.files = event.files; renderFiles(); renderMonitor(); break;
        case "approval": state.approval = event.approval; renderApproval(); renderComposer(); break;
        case "done": finishRun(id); break;
      }
    };
    source.onerror = () => {
      // EventSource retries by itself; if the run ended in the meantime the next
      // `sync` says so. Closing here avoids a retry loop against a dead connection.
      if (source.readyState === EventSource.CLOSED && state.streamFor === id) finishRun(id);
    };
  }

  async function finishRun(id) {
    closeStream();
    if (state.currentId !== id) return;
    state.running = false;
    try { applySync(await api("/api/threads/" + encodeURIComponent(id))); } catch (error) { fail(error); }
    loadThreads().catch(() => {});
  }

  function applySync(data) {
    state.running = !!data.running;
    state.startedAt = data.started_at;
    state.entries = data.entries || [];
    state.plan = data.plan;
    state.files = data.files || [];
    state.approval = data.approval;
    renderAll();
  }

  function applyEntries(changed) {
    for (const entry of changed) state.entries[entry.i] = entry;
    renderTranscript(changed);
    renderMonitor();
    renderComposer();
    if (updateReported()) renderFiles();
    renderHeader();
  }

  // ---- Rendering ----------------------------------------------------------

  function renderAll() {
    renderHeader();
    renderApproval();
    renderMonitor();
    renderTranscript();
    renderFiles();
    renderComposer();
    renderTab();
  }

  function renderHeader() {
    const thread = current();
    el.title.textContent = thread ? thread.title : "New task";
    el.title.title = thread ? thread.title : "";
    const bits = [];
    if (state.running) bits.push("Running");
    else if (state.approval) bits.push("Waiting for your approval");
    else if (state.entries.some(Boolean)) bits.push(endState());
    if (thread) bits.push("Started " + formatWhen(thread.created_at));
    el.sub.textContent = bits.join(" · ");
    el.extract.disabled = !thread || state.running || !state.entries.some(Boolean);
  }

  // How a run that is no longer going ended, for the line under the title.
  function endState() {
    const last = [...state.entries].reverse().find(Boolean);
    if (last && last.variant === "error") return "Stopped with an error";
    if (last && last.variant === "notice" && /stopped|interrupted/i.test(last.title || "")) return "Stopped";
    return "Completed";
  }

  function renderApproval() {
    const waiting = !!state.approval && !state.running;
    el.approval.hidden = !waiting;
    if (waiting) el.approvalText.textContent = state.approval.message;
    renderHeader();
  }

  function renderComposer() {
    el.send.disabled = state.running;
    el.stop.hidden = !state.running;
    el.prompt.placeholder = state.approval
      ? "Approve above, or describe what should change about the plan."
      : state.entries.length ? "Ask a follow-up." : "Describe the task. Include the disease or target, and what a good answer looks like.";
    el.note.textContent = state.running
      ? "Running. Stop it to send something else."
      : "Enter sends, Shift+Enter adds a line. Drop or paste files here to attach them.";
    renderAttachments();
  }

  // Files already uploaded to this task. They are sent to the agents with the next
  // message, so showing them beside the message box is what makes that visible.
  function renderAttachments() {
    // Only files not yet sent with a message; once sent they live in the Files tab.
    const uploads = state.pendingFor === state.currentId ? state.files.filter((f) => f.role === "upload" && state.pending.has(f.key)) : [];
    el.attachments.hidden = !uploads.length;
    el.attachments.replaceChildren(...uploads.map((f) => h("span", { class: "attachment", title: f.name + " (" + formatSize(f.size) + ")" }, [
      h("span", { text: f.name }),
      h("button", { type: "button", "aria-label": "Remove " + f.name, text: "×", disabled: state.running, onclick: () => removeUpload(f) }),
    ])));
  }

  async function removeUpload(file) {
    try {
      state.files = await api("/api/threads/" + encodeURIComponent(state.currentId) + "/uploads/file?key=" + encodeURIComponent(file.key), { method: "DELETE" });
      state.pending.delete(file.key);
      if (state.selectedFile === file.key) { state.selectedFile = null; el.preview.replaceChildren(noPreview()); }
      renderFiles();
      renderAttachments();
    } catch (error) { fail(error); }
  }

  // Live views ------------------------------------------------------------
  //
  // Both the Summary and the Detail trace grow while a run streams, and stay on their
  // newest content for as long as the reader does. What decides that is what the reader
  // did, not where the page happens to be when a frame arrives: scrolling up lets go,
  // reaching the bottom again takes hold. Measuring the distance to the bottom at render
  // time, as this used to, pulled the reader back several times a second, before one
  // wheel notch could carry them out of range, so the page could not be scrolled at all
  // while the planner wrote.

  // A scroll event arrives a frame after the scroll, and a token frame can land in
  // between: a reader who scrolled down to the bottom is then measured as a little short
  // of it. Moving down to within this distance of the end counts as reaching it.
  const REACHED_BOTTOM_PX = 96;

  function followBottom(scroller, content) {
    let pinned = true;
    let lastTop = scroller.scrollTop;
    const visible = () => scroller.clientHeight > 0;
    const toBottom = () => { scroller.scrollTop = scroller.scrollHeight; };
    scroller.addEventListener("scroll", () => {
      if (!visible()) return;
      const top = scroller.scrollTop;
      const distance = scroller.scrollHeight - top - scroller.clientHeight;
      // At the end (content shrinking under the reader also lands here); otherwise any
      // move up lets go, and a move down that reaches the end takes hold again.
      if (distance <= 4) pinned = true;
      else if (top < lastTop) pinned = false;
      else if (top > lastTop && distance <= REACHED_BOTTOM_PX) pinned = true;
      lastTop = top;
    }, { passive: true });
    // Opening or closing a card is reading it: following the bottom from there would
    // carry the card the reader just opened out of view.
    content.addEventListener("click", (event) => { if (event.target.closest("summary")) pinned = false; });
    // Growth fires no scroll event, so it is caught here: new content, images loading,
    // the panel being shown again, the window being resized.
    const observer = new ResizeObserver(() => { if (pinned && visible()) toBottom(); });
    observer.observe(content);
    observer.observe(scroller);
    return {
      pin() { pinned = true; if (visible()) toBottom(); },
      release() { pinned = false; },
    };
  }

  const monitorScroll = followBottom(el.monitor.parentElement, el.monitor);
  const transcriptScroll = followBottom(el.transcript.parentElement, el.transcript);

  // Server-rendered HTML is applied to the nodes already on the page rather than put
  // in their place. A block's HTML is one wrapper around everything in it, so replacing
  // whatever changed meant replacing all of it: every code block the reader had open
  // folded whenever a tool call started or finished, and text they had selected was
  // lost while an answer streamed.
  function fragment(html) {
    const template = document.createElement("template");
    template.innerHTML = html;
    return template.content;
  }

  // Nodes are matched by position: content only grows at its end, and a tool call keeps
  // its place in its block as its status changes. A `<details>` keeps the open state the
  // reader gave it. A button is never reused: it carries a click handler that markup
  // cannot express, so one meant for another file must not survive under a new label.
  function patchChildren(target, source) {
    const next = source instanceof Node ? [...source.childNodes] : source;
    const current = [...target.childNodes];
    next.forEach((incoming, index) => {
      const present = current[index];
      if (!present) target.append(incoming);
      else if (present.isEqualNode(incoming)) return;
      else if (present.nodeType === Node.TEXT_NODE && incoming.nodeType === Node.TEXT_NODE) present.nodeValue = incoming.nodeValue;
      else if (present.nodeType === Node.ELEMENT_NODE && present.tagName === incoming.tagName && present.tagName !== "BUTTON") patchElement(present, incoming);
      else present.replaceWith(incoming);
    });
    for (const node of current.slice(next.length)) node.remove();
  }

  function patchElement(present, incoming) {
    const keep = present.tagName === "DETAILS" ? new Set(["open"]) : new Set();
    for (const { name } of [...present.attributes]) if (!keep.has(name) && !incoming.hasAttribute(name)) present.removeAttribute(name);
    for (const { name, value } of [...incoming.attributes]) if (!keep.has(name) && present.getAttribute(name) !== value) present.setAttribute(name, value);
    patchChildren(present, incoming);
  }

  // Put `nodes` under `parent` in this order, moving only what is out of place.
  function syncChildren(parent, nodes) {
    nodes.forEach((node, index) => {
      const at = parent.children[index];
      if (at !== node) parent.insertBefore(node, at || null);
    });
    while (parent.children.length > nodes.length) parent.lastElementChild.remove();
  }

  // Summary tab -----------------------------------------------------------
  //
  // The conversation by turn. Each turn is your message (right-aligned) and under it
  // the work that answered it, as separate cards: plan, progress, report.
  //
  // Every turn and card is a node kept by key and updated in place when its own content
  // changes. A token frame therefore touches the one card being written; the tab used to
  // be rebuilt from nothing on each frame, which threw away the reader's place, their
  // selection and the element that had focus.

  function chip(status, label) { return h("span", { class: "chip", "data-state": status, text: label || status }); }
  const STEP_LABEL = { pending: "Pending", active: "In progress", done: "Done", blocked: "Blocked", skipped: "Skipped" };

  // Variants that render as a card of their own; every other entry is one stage of work.
  const CARD_VARIANTS = new Set(["report", "plan", "error", "notice"]);
  // Bookkeeping nodes: their only message is a status line, which the plan card's
  // "Approved" chip already says.
  const HIDDEN_IN_PROGRESS = new Set(["approval_ack"]);

  // One word per stage: Running or Done. Failed tool calls are not counted here, they
  // belong to the Detail trace.
  function statusInfo(entry) {
    return entry.status === "pending" ? { state: "active", label: "Running" } : { state: "done", label: "Done" };
  }
  const statusChip = (entry) => { const info = statusInfo(entry); return chip(info.state, info.label); };

  function progressRows(entries) { return entries.filter((entry) => !HIDDEN_IN_PROGRESS.has(entry.agent)); }

  // The Summary's nodes, by key. `piece` makes a node's parts once with `create` and
  // calls `update` whenever its signature differs from the one it was last drawn from.
  // Whatever a render does not ask for is dropped after it.
  const pieces = new Map();
  let piecesFor;
  let renderPass = 0;

  function piece(key, signature, create, update) {
    let item = pieces.get(key);
    if (!item) {
      item = { parts: create(), signature: null };
      pieces.set(key, item);
    }
    item.pass = renderPass;
    if (item.signature !== signature) {
      item.signature = signature;
      update(item.parts);
    }
    return item.parts;
  }

  // Open/closed state of the collapsible cards. The default is re-applied on every
  // update (open while there is something to decide or watch, so a finished Progress
  // card folds away), until the reader opens or closes the card themselves; from then
  // on their choice wins. Keys carry the thread id, so one conversation's choice never
  // opens a card in another.
  const cardOpen = new Map();

  function foldable(className) {
    const summary = h("summary");
    const node = h("details", { class: className }, summary);
    // `toggle` fires for changes made here too; only one that differs from what was
    // last applied is the reader's.
    node.addEventListener("toggle", () => { if (node.open !== node.applied) cardOpen.set(node.memo, node.open); });
    return { node, summary };
  }

  function applyOpen(node, key, defaultOpen) {
    // `toggle` is dispatched later, so a frame can arrive between the reader's click and
    // the event. A state that differs from the last one applied is theirs either way.
    if (node.memo && node.open !== node.applied) cardOpen.set(node.memo, node.open);
    node.memo = (state.currentId || "") + "|" + key;
    const open = cardOpen.has(node.memo) ? cardOpen.get(node.memo) : defaultOpen;
    node.applied = open;
    if (node.open !== open) node.open = open;
  }

  function activityTable(rows) {
    return h("table", { class: "table activity" }, [
      h("thead", {}, h("tr", {}, [h("th", { text: "Stage" }), h("th", { text: "Status" }), h("th", { class: "num", text: "Time" }), h("th", { class: "num", text: "Tool calls" }), h("th", { text: "Last tool call" })])),
      h("tbody", {}, rows.map((b) => h("tr", { "data-selectable": "", onclick: () => jumpToBlock(b) }, [
        h("td", { text: b.title }),
        h("td", {}, statusChip(b)),
        h("td", { class: "num", text: b.duration != null ? formatDuration(b.duration) : "" }),
        h("td", { class: "num", text: b.tool_count || "" }),
        h("td", { class: "muted cell-clip", title: b.last_tool || "", text: b.last_tool || "" }),
      ]))),
    ]);
  }

  // The plan as the executor recorded it: the one place the plan's numbered steps and
  // the stages above meet.
  function planStepsTable(plan) {
    return h("table", { class: "table plan-steps" }, [
      h("thead", {}, h("tr", {}, [h("th", { text: "#" }), h("th", { text: "Plan step" }), h("th", { text: "Agent" }), h("th", { text: "Status" }), h("th", { text: "Note" })])),
      h("tbody", {}, plan.steps.map((s) => h("tr", {}, [
        h("td", { class: "step-num", text: s.number }),
        h("td", { text: s.title }),
        h("td", { class: "muted", text: s.agent }),
        h("td", {}, chip(s.status, STEP_LABEL[s.status])),
        h("td", { class: "muted", text: s.note }),
      ]))),
    ]);
  }

  function progressCard(rows, key, withPlan) {
    const signature = JSON.stringify([
      rows.map((r) => [r.i, r.title, r.status, r.duration, r.tool_count, r.last_tool]),
      withPlan ? state.plan : null,
    ]);
    return piece(key, signature, () => {
      const parts = foldable("phase phase-progress");
      parts.body = h("div", { class: "phase-body" });
      parts.node.append(parts.body);
      return parts;
    }, (parts) => {
      const running = rows.some((r) => r.status === "pending");
      const total = rows.reduce((sum, r) => sum + (r.duration || 0), 0);
      const meta = rows.length + (rows.length === 1 ? " stage" : " stages") + (total ? " · " + formatDuration(total) : "");
      parts.summary.replaceChildren(
        h("span", { class: "phase-label", text: "Progress" }),
        running ? chip("active", "Running") : chip("done", "Done"),
        h("span", { class: "phase-meta", text: meta }),
      );
      const content = [];
      if (withPlan) {
        content.push(h("div", { class: "section-title", text: "Plan steps" }), planStepsTable(state.plan));
        if (state.plan.outcome) content.push(h("p", { class: "hint", text: state.plan.outcome }));
        content.push(h("div", { class: "section-title", text: "Stages" }));
      }
      content.push(activityTable(rows));
      parts.body.replaceChildren(...content);
      applyOpen(parts.node, key, running);
    }).node;
  }

  // The plan card. The model's own wording is kept; only what cannot be styled away is
  // tidied: the rules around it, the clipboard glyph before the goal, and the closing
  // "Review this plan" line, which is a question only while the plan is waiting for you.
  const PLAN_ASK = /^(please )?review this plan/i;
  function tidyPlan(root, awaiting) {
    for (const rule of root.querySelectorAll("hr")) rule.remove();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) {
      node.nodeValue = node.nodeValue.replace(/^\s*\u{1F4CB}\s*/u, "");
    }
    const asks = [...root.querySelectorAll("*")].filter((node) => PLAN_ASK.test(node.textContent.trim()) && ![...node.children].some((c) => PLAN_ASK.test(c.textContent.trim())));
    const ask = asks[asks.length - 1];
    if (!ask) return;
    if (awaiting) { ask.classList.add("plan-callout"); return; }
    const parent = ask.parentElement;
    ask.remove();
    if (parent && parent !== root && !parent.textContent.trim() && !parent.children.length) parent.remove();
  }

  function planCard(entry, awaiting, superseded, approved) {
    const key = "plan:" + entry.i;
    return piece(key, JSON.stringify([entry.html, entry.status, awaiting, superseded, approved]), () => {
      const parts = foldable("phase phase-plan");
      parts.body = h("div", { class: "report-view plan-body" });
      parts.node.append(parts.body);
      return parts;
    }, (parts) => {
      const label = awaiting ? "Plan for review" : superseded ? "Earlier draft of the plan" : "Plan";
      const status = entry.status === "pending" ? chip("active", "Drafting") : awaiting ? chip("active", "Needs your approval") : (!superseded && approved ? chip("done", "Approved") : null);
      parts.summary.replaceChildren(...[h("span", { class: "phase-label", text: label }), status].filter(Boolean));
      const content = fragment(entry.html);
      tidyPlan(content, awaiting);
      patchChildren(parts.body, content);
      applyOpen(parts.node, key, !superseded);
    }).node;
  }

  const openFile = (file) => { selectTab("files"); previewFile(file); };

  // A file the report names in code style becomes a link to it in the Files tab.
  function linkFiles(root) {
    const byName = new Map();
    for (const f of state.files) if (!byName.has(f.name) || f.role !== "upload") byName.set(f.name, f);
    for (const code of [...root.querySelectorAll("code")]) {
      if (code.closest("pre")) continue;
      const file = byName.get(code.textContent.trim());
      if (!file) continue;
      const link = h("button", { type: "button", class: "file-link", title: "Open " + file.name + " in the Files tab", onclick: () => openFile(file) });
      code.replaceWith(link);
      link.append(code);
    }
  }

  function reportCard(entry) {
    // The file list is part of what the card shows: a name becomes a link once the file exists.
    const files = state.files.map((f) => f.role + ":" + f.name);
    return piece("report:" + entry.i, JSON.stringify([entry.html, entry.status, files]), () => {
      const label = h("span", { class: "phase-label" });
      const view = h("div", { class: "report-view" });
      const node = h("section", { class: "phase phase-report", "data-report": entry.i }, [h("div", { class: "phase-head" }, label), view]);
      return { node, label, view, sources: null };
    }, (parts) => {
      parts.label.textContent = "Report" + (entry.status === "pending" ? " (writing)" : "");
      const content = fragment(entry.html);
      // The report agent's own file reads are how it got the facts, not part of the
      // answer: keep them, folded, after it.
      const reads = [...content.querySelectorAll(".tool-entry")];
      for (const read of reads) read.remove();
      linkFiles(content);
      patchChildren(parts.view, content);
      if (!reads.length) {
        if (parts.sources) { parts.sources.node.remove(); parts.sources = null; }
        return;
      }
      if (!parts.sources) {
        parts.sources = foldable("sources");
        parts.sources.list = h("div", { class: "sources-list" });
        parts.sources.node.append(parts.sources.list);
        parts.node.append(parts.sources.node);
      }
      parts.sources.summary.replaceChildren(h("span", { text: "Sources read to write this report (" + reads.length + ")" }));
      patchChildren(parts.sources.list, reads);
      applyOpen(parts.sources.node, "sources:" + entry.i, false);
    }).node;
  }

  function noticeCard(entry) {
    return piece(entry.variant + ":" + entry.i, entry.html, () => {
      const view = h("div", { class: "report-view" });
      return { node: h("section", { class: "phase phase-" + entry.variant }, view), view };
    }, (parts) => patchChildren(parts.view, fragment(entry.html))).node;
  }

  // The task monitor: plan progress while a run is in flight. It is shown only while
  // running, so it appears when work starts and is gone once the run settles.
  function taskMonitor() {
    return piece("monitor", JSON.stringify(state.plan), () => ({
      node: h("section", { class: "task-monitor", "aria-label": "Task monitor" }),
    }), (parts) => {
      const box = parts.node;
      box.replaceChildren(h("div", { class: "section-title", text: "Task monitor" }));
      const plan = state.plan;
      if (!plan) {
        box.append(h("p", { class: "muted" }, [h("span", { class: "live", text: "Working" }), " The plan appears here once it is approved."]));
        return;
      }
      const percent = plan.total ? Math.round((100 * plan.done) / plan.total) : 0;
      if (plan.goal) box.append(h("div", { class: "goal", text: plan.goal }));
      box.append(h("div", { class: "progress" }, [
        h("span", { class: "mono", text: plan.done + " of " + plan.total + " steps resolved" }),
        h("div", { class: "bar", role: "progressbar", "aria-valuenow": percent, "aria-valuemin": 0, "aria-valuemax": 100 }, h("span", { style: "width:" + percent + "%" })),
        h("span", { class: "live", text: "Working" }),
      ]));
      if (plan.constraints && plan.constraints.length) {
        box.append(h("div", { class: "conditions" }, [
          h("b", { text: "Your approval conditions" }),
          h("ul", {}, plan.constraints.map((c) => h("li", { text: c }))),
        ]));
      }
      box.append(planStepsTable(plan));
    }).node;
  }

  // Once every plan step is resolved, or the report is being written, only the report
  // agent is left, so the monitor has nothing more to show.
  function monitorVisible() {
    if (!state.running) return false;
    if (state.plan && state.plan.total && state.plan.done >= state.plan.total) return false;
    return !state.entries.some((e) => e && e.variant === "report" && e.status === "pending");
  }

  function userBubble(entry) {
    return piece("user:" + entry.i, entry.text, () => {
      const text = h("span");
      return { node: h("div", { class: "turn-user" }, [h("small", { text: "You" }), text]), text };
    }, (parts) => { parts.text.textContent = entry.text; }).node;
  }

  function turnNode(key) {
    return piece(key, "", () => ({ node: h("section"), results: h("div", { class: "turn-results" }) }), () => {});
  }

  function renderMonitor() {
    if (piecesFor !== state.currentId) { pieces.clear(); piecesFor = state.currentId; }
    renderPass += 1;
    const showMonitor = monitorVisible();
    const top = [];

    if (!state.entries.some(Boolean)) {
      top.push(piece("empty", "", () => ({ node: emptyState() }), () => {}).node);
      if (showMonitor) top.push(taskMonitor());
    } else {
      const turns = [];
      for (const entry of state.entries) {
        if (!entry) continue;
        if (entry.kind === "user") turns.push({ user: entry, items: [] });
        else {
          if (!turns.length) turns.push({ user: null, items: [] });
          turns[turns.length - 1].items.push(entry);
        }
      }
      const lastPlan = state.entries.reduce((found, e) => (e && e.variant === "plan" ? e.i : found), -1);
      const awaiting = !!state.approval && !state.running;
      // The finished plan's steps go under the last turn that did any work, which is not
      // always the last turn: a follow-up that was stopped at once has only a notice.
      const hasStages = (turn) => progressRows(turn.items.filter((e) => !CARD_VARIANTS.has(e.variant))).length > 0;
      let planHost = -1;
      turns.forEach((turn, index) => { if (hasStages(turn)) planHost = index; });

      turns.forEach((turn, turnIndex) => {
        const isLast = turnIndex === turns.length - 1;
        const previous = turns[turnIndex - 1];

        // Consecutive stages make one Progress card; any other card ends the group.
        const pieceList = [];
        let group = [];
        const flush = () => {
          const rows = progressRows(group);
          if (rows.length) pieceList.push({ rows });
          group = [];
        };
        for (const entry of turn.items) {
          if (CARD_VARIANTS.has(entry.variant)) {
            flush();
            pieceList.push({ card: entry });
          } else group.push(entry);
        }
        flush();
        const lastRows = pieceList.reduce((found, p, index) => (p.rows ? index : found), -1);

        const results = [];
        pieceList.forEach((p, index) => {
          if (p.card) {
            const entry = p.card;
            if (entry.variant === "plan") {
              const approved = state.entries.some((e) => e && e.i > entry.i && e.agent === "approval_ack");
              results.push(planCard(entry, awaiting && entry.i === lastPlan, entry.i < lastPlan, approved));
            } else if (entry.variant === "report") results.push(reportCard(entry));
            else results.push(noticeCard(entry));
          } else {
            const withPlan = turnIndex === planHost && index === lastRows && !showMonitor && !state.running && state.plan && state.plan.steps && state.plan.steps.length;
            results.push(progressCard(p.rows, "progress:" + p.rows[0].i, !!withPlan));
          }
        });
        if (isLast && showMonitor) results.push(taskMonitor());

        const turnParts = turnNode("turn:" + (turn.user ? turn.user.i : "lead"));
        turnParts.node.className = "turn" + (previous && previous.items.some((e) => e.variant === "report") ? " turn-new" : "");
        syncChildren(turnParts.results, results);
        syncChildren(turnParts.node, [turn.user ? userBubble(turn.user) : null, results.length ? turnParts.results : null].filter(Boolean));
        top.push(turnParts.node);
      });
    }

    syncChildren(el.monitor, top);
    for (const [key, item] of pieces) if (item.pass !== renderPass) pieces.delete(key);
    focusReport();
  }

  // Opening a finished run lands on its answer, not on the top of the log above it.
  function focusReport() {
    if (state.tab !== "monitor" || state.running || !state.currentId || state.scrolledFor === state.currentId) return;
    const cards = el.monitor.querySelectorAll("[data-report]");
    const card = cards[cards.length - 1];
    if (!card) return;
    state.scrolledFor = state.currentId;
    monitorScroll.release();
    card.scrollIntoView({ block: "start" });
  }

  function emptyState() {
    const examples = [
      "Which approved drugs could be repurposed for acute myeloid leukemia? Rank the top 20 for experimental testing.",
      "For the compounds in my uploaded table, predict hERG, Ames and CYP inhibition and flag the risky ones.",
      "What does the literature say about mTOR inhibitors in tuberous sclerosis? Cite the passages.",
    ];
    return h("div", { class: "empty" }, [
      h("h2", { text: "Welcome to Repuragent - AI agent for drug repurposing" }),
      h("p", { text: "Describe your question in natural language in the box below. For a multi-step question, the planner drafts a workflow first, and nothing runs until you approve it. To use your own data, upload it on the Files tab before you send." }),
      h("p", { class: "muted", text: "Examples to start from:" }),
      h("ul", {}, examples.map((text) => h("li", {}, h("button", { type: "button", text, onclick: () => { el.prompt.value = text; el.prompt.focus(); } })))),
    ]);
  }

  function jumpToBlock(block) {
    selectTab("conversation");
    const node = el.transcript.querySelector('[data-index="' + block.i + '"]');
    if (node) { transcriptScroll.release(); node.open = true; node.scrollIntoView({ block: "start" }); }
  }

  // Transcript ------------------------------------------------------------

  const blockNodes = new Map();

  function renderTranscript(changed) {
    const root = el.transcript;
    if (!changed) { root.replaceChildren(); blockNodes.clear(); }
    const list = changed || state.entries;
    if (!state.entries.length) {
      root.append(h("p", { class: "muted", text: "The conversation will appear here." }));
      return;
    }
    if (changed && root.firstElementChild && root.firstElementChild.tagName === "P") root.replaceChildren();

    for (const entry of list) {
      if (!entry) continue;
      let node = blockNodes.get(entry.i);
      if (entry.kind === "user") {
        if (!node) {
          node = h("div", { class: "turn-user" }, [h("small", { text: "You" }), h("span", { text: entry.text })]);
          place(root, node, entry.i);
          blockNodes.set(entry.i, node);
        }
        continue;
      }
      if (!node) {
        node = h("details", { class: "block", "data-index": entry.i }, [
          h("summary", {}, [h("span", { class: "block-title" }), h("span", { class: "chip" }), h("span", { class: "block-meta" })]),
          h("div", { class: "block-body" }),
        ]);
        node.open = entry.status === "pending" || entry.variant !== "activity";
        // `toggle` fires asynchronously for the `open` set above too, so listen only
        // after it has: otherwise every block would count as touched by the reader.
        setTimeout(() => node.addEventListener("toggle", () => { node.dataset.touched = "1"; }), 0);
        place(root, node, entry.i);
        blockNodes.set(entry.i, node);
      }
      updateBlock(node, entry);
    }
  }

  function place(root, node, index) {
    // Entries arrive in order, so appending is right except when one is filled in late.
    const next = [...blockNodes.entries()].filter(([i]) => i > index).sort((a, b) => a[0] - b[0])[0];
    if (next) root.insertBefore(node, next[1]); else root.append(node);
  }

  function updateBlock(node, entry) {
    node.dataset.variant = entry.variant;
    const [title, status, meta] = node.querySelector("summary").children;
    title.textContent = entry.title;
    const running = entry.status === "pending";
    status.textContent = running ? "Running" : "Done";
    status.dataset.state = running ? "active" : "done";
    status.hidden = entry.variant === "error" || entry.variant === "notice";
    const parts = [];
    if (entry.tool_count) parts.push(entry.tool_count + (entry.tool_count === 1 ? " call" : " calls"));
    if (entry.duration != null) parts.push(formatDuration(entry.duration));
    meta.textContent = parts.join(" · ");
    const body = node.querySelector(".block-body");
    if (body.dataset.html !== entry.html) {
      patchChildren(body, fragment(entry.html));
      body.dataset.html = entry.html;
    }
    // An activity block folds away once it finishes, unless the reader opened or closed
    // it, or has a tool call open inside it: folding that would close what they are reading.
    const reading = body.querySelector("details[open]");
    if (!running && entry.variant === "activity" && !node.dataset.touched && !reading && node.open && node.dataset.wasRunning) {
      node.open = false;
      delete node.dataset.touched;
    }
    // Only at the moment it finishes: a block left open then is not folded by a later update.
    if (running) node.dataset.wasRunning = "1";
    else delete node.dataset.wasRunning;
  }

  // Files -----------------------------------------------------------------

  // Files the final report names, so the deliverable stands out among everything the agents wrote.
  function updateReported() {
    const last = [...state.entries].reverse().find((e) => e && e.variant === "report");
    const names = state.files.filter((f) => f.role !== "upload").map((f) => f.name);
    const key = (last ? last.html.length + ":" + (last.status || "") : "") + "|" + names.join("\n");
    if (key === state.reportedKey) return false;
    state.reportedKey = key;
    const found = new Set();
    if (last) {
      const template = document.createElement("template");
      template.innerHTML = last.html;
      const known = new Set(names);
      for (const code of template.content.querySelectorAll("code")) if (known.has(code.textContent.trim())) found.add(code.textContent.trim());
    }
    state.reported = found;
    return true;
  }

  function fileTable(files, role) {
    const generated = role === "output";
    return h("table", { class: "table" }, [
      h("thead", {}, h("tr", {}, [
        h("th", { text: "Name" }), h("th", { class: "num", text: "Size" }), h("th", { class: "num", text: "Modified" }), h("th", {}),
        generated ? null : h("th", {}),
      ])),
      h("tbody", {}, files.map((f) => h("tr", { "data-selectable": "", "aria-selected": String(f.key === state.selectedFile), onclick: () => previewFile(f) }, [
        h("td", { style: "overflow-wrap:anywhere" }, [f.name, role === "output" && state.reported.has(f.name) ? chip("done", "In report") : null]),
        h("td", { class: "num", text: formatSize(f.size) }),
        h("td", { class: "num", text: formatWhen(f.modified) }),
        h("td", {}, h("a", { href: fileUrl(f), "aria-label": "Download " + f.name, text: "Download", onclick: (e) => e.stopPropagation() })),
        generated ? null : h("td", {}, h("button", { class: "link-button", type: "button", "aria-label": "Remove " + f.name, text: "Remove", disabled: state.running, onclick: (e) => { e.stopPropagation(); removeUpload(f); } })),
      ]))),
    ]);
  }

  function renderFiles() {
    el.filesCount.textContent = state.files.length ? " " + state.files.length : "";
    const query = el.filter.value.trim().toLowerCase();
    const match = (f) => !query || f.name.toLowerCase().includes(query);
    const uploads = state.files.filter((f) => f.role === "upload");
    updateReported();
    const outputs = state.files.filter((f) => f.role !== "upload")
      .map((f, i) => ({ f, i })).sort((a, b) => (state.reported.has(b.f.name) - state.reported.has(a.f.name)) || (a.i - b.i)).map((x) => x.f);
    el.clear.disabled = !uploads.length;
    el.fileList.replaceChildren();

    const group = (title, all, role, empty) => {
      const shown = all.filter(match);
      el.fileList.append(h("div", { class: "section-title", text: title + " (" + all.length + ")" }));
      el.fileList.append(shown.length ? fileTable(shown, role) : h("p", { class: "muted", text: all.length ? "No file matches the filter." : empty }));
    };
    group("Uploaded by you", uploads, "upload", "Nothing uploaded. Drop files above or use Attach files next to the message box.");
    group("Generated by the agents", outputs, "output", "Nothing generated yet. Tables, figures and reports the agents write appear here.");
  }

  const fileUrl = (f, inline) => "/api/threads/" + encodeURIComponent(state.currentId) + "/file?key=" + encodeURIComponent(f.key) + (inline ? "&inline=true" : "");

  async function previewFile(file) {
    state.selectedFile = file.key;
    renderFiles();
    const body = h("div", { class: "preview-body" }, h("span", { class: "muted", text: "Loading" }));
    el.preview.replaceChildren(
      h("div", { class: "preview-head" }, [h("b", { text: file.name }), h("a", { href: fileUrl(file), text: "Download" })]),
      body,
    );
    try {
      const data = await api("/api/threads/" + encodeURIComponent(state.currentId) + "/preview?key=" + encodeURIComponent(file.key));
      if (state.selectedFile !== file.key) return;
      body.replaceChildren();
      body.append(...renderPreview(data, fileUrl(file, true), file.name));
    } catch (error) { body.textContent = error.message; }
  }

  async function uploadFiles(fileList) {
    if (!fileList.length) return;
    try {
      if (!state.currentId) {
        const created = await api("/api/threads", { method: "POST" });
        state.threads.unshift(created);
        state.currentId = created.id;
        history.replaceState(null, "", "#" + encodeURIComponent(created.id));
        renderThreads();
      }
      const form = new FormData();
      for (const file of fileList) form.append("uploads", file);
      const out = await api("/api/threads/" + encodeURIComponent(state.currentId) + "/uploads", { method: "POST", body: form });
      const before = new Set(state.files.map((f) => f.key));
      if (state.pendingFor !== state.currentId) { state.pending = new Set(); state.pendingFor = state.currentId; }
      for (const f of out.files) if (f.role === "upload" && !before.has(f.key)) state.pending.add(f.key);
      state.files = out.files;
      renderFiles();
      renderAttachments();
      renderHeader();
      toast(out.saved.length ? "Uploaded " + out.saved.join(", ") + (out.skipped.length ? ". Already present: " + out.skipped.join(", ") : "") : "Those files are already uploaded.");
    } catch (error) { fail(error); }
  }

  // Tabs ------------------------------------------------------------------

  function selectTab(tab) {
    state.tab = tab;
    renderTab();
    if (tab === "conversation") transcriptScroll.pin();
    if (tab === "monitor") focusReport();
  }

  function renderTab() {
    for (const button of document.querySelectorAll("[data-tab]")) {
      button.setAttribute("aria-selected", String(button.dataset.tab === state.tab));
      $("panel-" + button.dataset.tab).hidden = button.dataset.tab !== state.tab;
    }
  }

  // ---- Actions ------------------------------------------------------------

  async function send(text) {
    text = (text || "").trim();
    if (!text || state.running) return;
    try {
      if (!state.currentId) {
        const created = await api("/api/threads", { method: "POST" });
        state.threads.unshift(created);
        state.currentId = created.id;
        history.replaceState(null, "", "#" + encodeURIComponent(created.id));
      }
      const id = state.currentId;
      await api("/api/threads/" + encodeURIComponent(id) + "/messages", { json: { text, learn: el.learn.checked } });
      el.prompt.value = "";
      state.pending = new Set();
      state.running = true;
      state.approval = null;
      state.scrolledFor = null;
      monitorScroll.pin();
      transcriptScroll.pin();
      renderThreads();
      renderAll();
      openStream(id);
      if (state.tab === "files") selectTab("monitor");
    } catch (error) { fail(error); }
  }

  async function approve() {
    el.approve.disabled = true;
    try {
      await api("/api/threads/" + encodeURIComponent(state.currentId) + "/approve", { method: "POST" });
      state.scrolledFor = null;
      state.running = true;
      state.approval = null;
      monitorScroll.pin();
      transcriptScroll.pin();
      renderAll();
      openStream(state.currentId);
    } catch (error) { fail(error); } finally { el.approve.disabled = false; }
  }

  async function stop() {
    try {
      await api("/api/threads/" + encodeURIComponent(state.currentId) + "/stop", { method: "POST" });
      toast("Stopping after the current tool call.");
    } catch (error) { fail(error); }
  }

  el.composer.addEventListener("submit", (event) => { event.preventDefault(); send(el.prompt.value); });
  el.prompt.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) { event.preventDefault(); send(el.prompt.value); }
  });
  el.approve.addEventListener("click", approve);
  el.changes.addEventListener("click", () => {
    selectTab("conversation");
    el.prompt.placeholder = "Describe what should change about the plan, then send.";
    el.prompt.focus();
  });
  el.stop.addEventListener("click", stop);
  el.newTask.addEventListener("click", newTask);
  el.filter.addEventListener("input", renderFiles);
  el.pick.addEventListener("click", () => el.input.click());
  el.attach.addEventListener("click", () => el.input.click());
  // The message box takes files too: dropped, or pasted (a screenshot or a copied file).
  for (const type of ["dragenter", "dragover"]) el.composer.addEventListener(type, (e) => { if (e.dataTransfer && [...e.dataTransfer.types].includes("Files")) { e.preventDefault(); el.composer.dataset.over = "true"; } });
  for (const type of ["dragleave", "drop"]) el.composer.addEventListener(type, () => { el.composer.dataset.over = "false"; });
  el.composer.addEventListener("drop", (e) => { if (e.dataTransfer && e.dataTransfer.files.length) { e.preventDefault(); uploadFiles([...e.dataTransfer.files]); } });
  el.prompt.addEventListener("paste", (e) => {
    const files = [...(e.clipboardData ? e.clipboardData.files : [])];
    if (files.length) { e.preventDefault(); uploadFiles(files); }
  });
  el.input.addEventListener("change", () => { uploadFiles([...el.input.files]); el.input.value = ""; });
  el.clear.addEventListener("click", async () => {
    if (!state.currentId || !confirm("Remove the files you uploaded to this task?")) return;
    try { state.files = await api("/api/threads/" + encodeURIComponent(state.currentId) + "/uploads", { method: "DELETE" }); renderFiles(); } catch (error) { fail(error); }
  });
  for (const type of ["dragenter", "dragover"]) el.dropzone.addEventListener(type, (e) => { e.preventDefault(); el.dropzone.dataset.over = "true"; });
  for (const type of ["dragleave", "drop"]) el.dropzone.addEventListener(type, (e) => { e.preventDefault(); el.dropzone.dataset.over = "false"; });
  el.dropzone.addEventListener("drop", (e) => uploadFiles([...e.dataTransfer.files]));
  el.extract.addEventListener("click", async () => {
    el.extract.disabled = true;
    try { toast((await api("/api/threads/" + encodeURIComponent(state.currentId) + "/learn", { method: "POST" })).message); } catch (error) { fail(error); } finally { renderHeader(); }
  });
  el.sidebarToggle.addEventListener("click", () => { el.workspace.dataset.sidebar = el.workspace.dataset.sidebar === "open" ? "closed" : "open"; });
  for (const button of document.querySelectorAll("[data-tab]")) button.addEventListener("click", () => selectTab(button.dataset.tab));
  window.matchMedia("(max-width: 900px)").addEventListener("change", (m) => { el.sidebarToggle.style.display = m.matches ? "" : "none"; });
  if (window.matchMedia("(max-width: 900px)").matches) el.sidebarToggle.style.display = "";

  // ---- Start --------------------------------------------------------------

  (async function init() {
    const wantedTab = new URLSearchParams(location.search).get("tab");
    if (["monitor", "conversation", "files"].includes(wantedTab)) state.tab = wantedTab;
    try {
      // No sign-in here. A link to a conversation opens it; arriving from Home or the nav
      // starts a new task, the same state the New task button gives — and like that button
      // it creates nothing, so a visit that goes nowhere leaves no empty conversation
      // behind. The first message is what makes the conversation. A hash naming a
      // conversation that is gone starts a new task too, rather than opening an unrelated one.
      const wanted = decodeURIComponent(location.hash.slice(1));
      await loadThreads();
      const start = wanted ? state.threads.find((t) => t.id === wanted) : null;
      if (start) await openThread(start.id); else await newTask();
      // A link may ask for a particular tab; opening a thread starts on Summary otherwise.
      if (["monitor", "conversation", "files"].includes(wantedTab)) selectTab(wantedTab);
    } catch (error) { fail(error); }
  })();
  // The runs column is user-resizable: drag the edge, or focus it and use the arrow
  // keys; double-click resets. The width is a per-browser preference, so it lives in
  // localStorage and the page works the same without it.
  (function () {
    const handle = $("sidebar-resizer");
    if (!handle) return;
    const MIN = 200, MAX = 560, DEFAULT = 272, KEY = "repuragent.sidebarWidth";
    const clamp = (n) => Math.max(MIN, Math.min(MAX, Math.round(n)));
    const apply = (n) => {
      const width = clamp(n);
      el.workspace.style.setProperty("--sidebar-w", width + "px");
      handle.setAttribute("aria-valuenow", String(width));
      return width;
    };
    const save = (n) => { try { localStorage.setItem(KEY, String(n)); } catch (_) { /* optional */ } };
    let saved = NaN;
    try { saved = parseInt(localStorage.getItem(KEY), 10); } catch (_) { /* optional */ }
    apply(Number.isFinite(saved) ? saved : DEFAULT);

    let current = DEFAULT;
    // Listeners go on the window while dragging, so the drag keeps working when the
    // pointer leaves the thin handle or crosses the iframe-free main column.
    const move = (event) => { current = apply(event.clientX - el.workspace.getBoundingClientRect().left); };
    const stop = () => {
      window.removeEventListener("pointermove", move);
      window.removeEventListener("pointerup", stop);
      window.removeEventListener("pointercancel", stop);
      delete el.workspace.dataset.resizing;
      save(current);
    };
    handle.addEventListener("pointerdown", (event) => {
      if (event.button !== undefined && event.button !== 0) return;
      event.preventDefault();
      el.workspace.dataset.resizing = "true";
      window.addEventListener("pointermove", move);
      window.addEventListener("pointerup", stop);
      window.addEventListener("pointercancel", stop);
    });
    handle.addEventListener("dblclick", () => { current = apply(DEFAULT); save(current); });
    handle.addEventListener("keydown", (event) => {
      const step = event.shiftKey ? 48 : 16;
      if (event.key === "ArrowLeft") current = apply(current - step);
      else if (event.key === "ArrowRight") current = apply(current + step);
      else return;
      event.preventDefault();
      save(current);
    });
    current = parseInt(handle.getAttribute("aria-valuenow"), 10) || DEFAULT;
  })();
})();
