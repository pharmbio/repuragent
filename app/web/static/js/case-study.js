/* Case studies: pick a study and a run, then read it as the workspace shows a run:
   Summary, Detail trace and Files. The entries come from the archived transcript, converted on
   the server into the same shape a live conversation sends, so the markup and the styles are
   the workspace's own. A run here is finished and read-only: no approval gate, no composer. */
(function () {
  "use strict";
  const { api, h, formatSize, renderPreview } = window.RA;
  const list = document.getElementById("cs-list");
  const detail = document.getElementById("cs-detail");

  const TABS = [["monitor", "Summary"], ["conversation", "Detail trace"], ["files", "Files"]];
  const state = { studies: [], study: 0, run: 0, tab: "monitor", selectedFile: null, filter: "", entries: new Map() };

  const CARD_VARIANTS = new Set(["report", "plan"]);
  const HIDDEN_IN_PROGRESS = new Set(["approval_ack"]);
  const chip = (status, label) => h("span", { class: "chip", "data-state": status, text: label });
  const currentStudy = () => state.studies[state.study];
  const currentRun = () => currentStudy().runs[state.run];
  const runKey = () => currentStudy().id + "/" + currentRun().id;
  const fileUrl = (f) => "/case-files/" + f.path.split("/").map(encodeURIComponent).join("/");

  // Open/closed state of the Summary's cards survives switching tabs.
  const cardOpen = new Map();
  function collapsible(key, defaultOpen, className, summaryChildren, body) {
    const memo = runKey() + "|" + key;
    const node = h("details", { class: className }, [h("summary", {}, summaryChildren), body]);
    node.open = cardOpen.has(memo) ? cardOpen.get(memo) : defaultOpen;
    node.addEventListener("toggle", () => cardOpen.set(memo, node.open));
    return node;
  }

  // Summary ---------------------------------------------------------------

  function activityTable(rows, jump) {
    return h("table", { class: "table activity" }, [
      h("thead", {}, h("tr", {}, [h("th", { text: "Stage" }), h("th", { text: "Status" }), h("th", { class: "num", text: "Tool calls" }), h("th", { text: "Last tool call" })])),
      h("tbody", {}, rows.map((b) => h("tr", { "data-selectable": "", onclick: () => jump(b) }, [
        h("td", { text: b.title }),
        h("td", {}, chip("done", "Done")),
        h("td", { class: "num", text: b.tool_count || "" }),
        h("td", { class: "muted cell-clip", title: b.last_tool || "", text: b.last_tool || "" }),
      ]))),
    ]);
  }

  function progressCard(rows, key, jump) {
    const calls = rows.reduce((sum, r) => sum + (r.tool_count || 0), 0);
    const meta = rows.length + (rows.length === 1 ? " stage" : " stages") + " · " + calls + (calls === 1 ? " tool call" : " tool calls");
    return collapsible(key, false, "phase phase-progress", [
      h("span", { class: "phase-label", text: "Progress" }), chip("done", "Done"), h("span", { class: "phase-meta", text: meta }),
    ], h("div", { class: "phase-body" }, activityTable(rows, jump)));
  }

  // The plan as the model wrote it. The rules around it and the clipboard glyph are tidied away
  // and the closing "Review this plan" question is dropped: this plan was approved long ago.
  const PLAN_ASK = /^(please )?review this plan/i;
  function tidyPlan(root) {
    for (const rule of root.querySelectorAll("hr")) rule.remove();
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    for (let node = walker.nextNode(); node; node = walker.nextNode()) node.nodeValue = node.nodeValue.replace(/^\s*\u{1F4CB}\s*/u, "");
    const asks = [...root.querySelectorAll("*")].filter((node) => PLAN_ASK.test(node.textContent.trim()) && ![...node.children].some((c) => PLAN_ASK.test(c.textContent.trim())));
    const ask = asks[asks.length - 1];
    if (ask) ask.remove();
  }

  function planCard(entry, superseded, approved) {
    const body = h("div", { class: "report-view plan-body", html: entry.html });
    tidyPlan(body);
    return collapsible("plan:" + entry.i, !superseded, "phase phase-plan", [
      h("span", { class: "phase-label", text: "Plan" }),
      !superseded && approved ? chip("done", "Approved") : null,
    ], body);
  }

  // A file the report names in code style becomes a link to it in the Files tab.
  function linkFiles(root, files) {
    const byName = new Map(files.map((f) => [f.name, f]));
    for (const code of [...root.querySelectorAll("code")]) {
      if (code.closest("pre")) continue;
      const file = byName.get(code.textContent.trim());
      if (!file) continue;
      const link = h("button", { type: "button", class: "file-link", title: "Open " + file.name + " in the Files tab", onclick: () => { state.selectedFile = file.path; select("files"); } });
      code.replaceWith(link);
      link.append(code);
    }
  }

  function reportCard(entry, files) {
    const view = h("div", { class: "report-view", html: entry.html });
    // The report agent's own reads are how it got the facts, not part of the answer.
    const reads = [...view.querySelectorAll(".tool-entry")];
    let sources = null;
    if (reads.length) {
      const items = h("div", { class: "sources-list" });
      sources = collapsible("sources:" + entry.i, false, "sources", [h("span", { text: "Sources read to write this report (" + reads.length + ")" })], items);
      items.append(...reads);
    }
    linkFiles(view, files);
    const card = h("section", { class: "phase phase-report" }, [h("div", { class: "phase-head" }, h("span", { class: "phase-label", text: "Report" })), view]);
    if (sources) card.append(sources);
    return card;
  }

  function renderSummary(root, entries) {
    const files = currentRun().outputs;
    const turns = [];
    for (const entry of entries) {
      if (entry.kind === "user") turns.push({ user: entry, items: [] });
      else {
        if (!turns.length) turns.push({ user: null, items: [] });
        turns[turns.length - 1].items.push(entry);
      }
    }
    const lastPlan = entries.reduce((found, e) => (e.variant === "plan" ? e.i : found), -1);
    turns.forEach((turn, index) => {
      const previous = turns[index - 1];
      const node = h("section", { class: "turn" + (previous && previous.items.some((e) => e.variant === "report") ? " turn-new" : "") });
      if (turn.user) node.append(h("div", { class: "turn-user" }, [h("small", { text: "You" }), h("span", { text: turn.user.text })]));
      const results = h("div", { class: "turn-results" });
      // Consecutive stages make one Progress card; a plan or report card ends the group.
      let group = [];
      const flush = () => {
        const rows = group.filter((e) => !HIDDEN_IN_PROGRESS.has(e.agent));
        if (rows.length) results.append(progressCard(rows, "progress:" + rows[0].i, jumpToBlock));
        group = [];
      };
      for (const entry of turn.items) {
        if (!CARD_VARIANTS.has(entry.variant)) { group.push(entry); continue; }
        flush();
        if (entry.variant === "plan") {
          const approved = entries.some((e) => e.i > entry.i && e.agent === "approval_ack");
          results.append(planCard(entry, entry.i < lastPlan, approved));
        } else results.append(reportCard(entry, files));
      }
      flush();
      if (results.children.length) node.append(results);
      root.append(node);
    });
  }

  // Detail trace ----------------------------------------------------------

  function renderTrace(root, entries) {
    for (const entry of entries) {
      if (entry.kind === "user") {
        root.append(h("div", { class: "turn-user" }, [h("small", { text: "You" }), h("span", { text: entry.text })]));
        continue;
      }
      const node = h("details", { class: "block", "data-index": entry.i, "data-variant": entry.variant }, [
        h("summary", {}, [
          h("span", { class: "block-title", text: entry.title }),
          chip("done", "Done"),
          h("span", { class: "block-meta", text: entry.tool_count ? entry.tool_count + (entry.tool_count === 1 ? " call" : " calls") : "" }),
        ]),
        h("div", { class: "block-body", html: entry.html }),
      ]);
      node.open = entry.variant !== "activity";
      root.append(node);
    }
  }

  async function jumpToBlock(entry) {
    await select("conversation");
    const node = panel.querySelector('[data-index="' + entry.i + '"]');
    if (node) { node.open = true; node.scrollIntoView({ block: "start" }); }
  }

  // Files -----------------------------------------------------------------

  // Files the final report names, so the deliverable stands out among everything written.
  function reportedNames(entries, files) {
    const last = [...entries].reverse().find((e) => e.variant === "report");
    const found = new Set();
    if (!last) return found;
    const template = document.createElement("template");
    template.innerHTML = last.html;
    const known = new Set(files.map((f) => f.name));
    for (const code of template.content.querySelectorAll("code")) if (known.has(code.textContent.trim())) found.add(code.textContent.trim());
    return found;
  }

  function fileTable(files, reported) {
    return h("table", { class: "table" }, [
      h("thead", {}, h("tr", {}, [h("th", { text: "Name" }), h("th", { class: "num", text: "Size" }), h("th", {})])),
      h("tbody", {}, files.map((f) => h("tr", { "data-selectable": "", "aria-selected": String(f.path === state.selectedFile), onclick: () => previewFile(f) }, [
        h("td", { style: "overflow-wrap:anywhere", title: f.path }, [f.name, reported.has(f.name) ? chip("done", "In report") : null]),
        h("td", { class: "num", text: formatSize(f.size) }),
        h("td", {}, h("a", { href: fileUrl(f), download: f.name, "aria-label": "Download " + f.name, text: "Download", onclick: (e) => e.stopPropagation() })),
      ]))),
    ]);
  }

  const noPreview = () => h("div", { class: "preview-body muted", text: "Select a file to preview it." });

  function renderFiles(root, entries) {
    const run = currentRun();
    const reported = reportedNames(entries, run.outputs);
    const outputs = run.outputs.map((f, i) => ({ f, i })).sort((a, b) => (reported.has(b.f.name) - reported.has(a.f.name)) || (a.i - b.i)).map((x) => x.f);
    const left = h("div", {});
    const filter = h("input", { class: "input", type: "search", placeholder: "Filter by name", "aria-label": "Filter files", value: state.filter });
    const groups = h("div", {});
    const draw = () => {
      const query = state.filter.trim().toLowerCase();
      groups.replaceChildren();
      for (const [title, all, empty] of [["Input files", run.inputs, "This run had no input files."], ["Generated by the agents", outputs, "Nothing was written."]]) {
        const shown = all.filter((f) => !query || f.name.toLowerCase().includes(query));
        groups.append(h("div", { class: "section-title", text: title + " (" + all.length + ")" }));
        groups.append(shown.length ? fileTable(shown, reported) : h("p", { class: "muted", text: all.length ? "No file matches the filter." : empty }));
      }
    };
    filter.addEventListener("input", () => { state.filter = filter.value; draw(); });
    draw();
    redrawFiles = draw;
    left.append(h("div", { class: "files-bar" }, filter), groups);
    root.append(h("div", { class: "files-layout" }, [left, h("div", { class: "preview", id: "preview" }, noPreview())]));
    const selected = [...run.inputs, ...run.outputs].find((f) => f.path === state.selectedFile);
    if (selected) previewFile(selected);
  }
  let redrawFiles = () => {};

  async function previewFile(file) {
    state.selectedFile = file.path;
    redrawFiles();
    const pane = document.getElementById("preview");
    if (!pane) return;
    const body = h("div", { class: "preview-body" }, h("span", { class: "muted", text: "Loading" }));
    pane.replaceChildren(h("div", { class: "preview-head" }, [h("b", { text: file.name }), h("a", { href: fileUrl(file), download: file.name, text: "Download" })]), body);
    try {
      const data = await api("/api/case-studies/" + encodeURIComponent(currentStudy().id) + "/" + encodeURIComponent(currentRun().id) + "/preview?path=" + encodeURIComponent(file.path));
      if (state.selectedFile !== file.path) return;
      body.replaceChildren();
      body.append(...renderPreview(data, fileUrl(file), file.name));
    } catch (error) { body.textContent = error.message; }
  }

  // Page ------------------------------------------------------------------

  function setHash() {
    const study = currentStudy();
    const parts = [study.id];
    if (study.runs.length > 1) parts.push(currentRun().id);
    if (state.tab !== "monitor") parts.push(state.tab);
    history.replaceState(null, "", "#" + parts.join("/"));
  }

  async function select(tab) { state.tab = tab; setHash(); await renderRun(); }

  function renderList() {
    list.replaceChildren(...state.studies.map((study, index) => h("button", {
      class: "cs-item", type: "button", role: "tab", "aria-selected": String(index === state.study),
      onclick: () => { state.study = index; state.run = 0; state.tab = "monitor"; state.selectedFile = null; setHash(); render(); },
    }, [h("b", { text: study.title }), h("span", { text: study.kicker })])));
  }

  function renderHead() {
    const study = currentStudy();
    const runs = study.runs.length > 1 ? h("div", { class: "cs-runs", role: "tablist", "aria-label": "Stages" }, study.runs.map((r, index) => h("button", {
      type: "button", role: "tab", "aria-selected": String(index === state.run), text: r.label,
      onclick: () => { state.run = index; state.selectedFile = null; setHash(); render(); },
    }))) : null;
    return [
      h("div", { class: "cs-head" }, [
        h("h2", { text: study.title }),
        ...study.summary.split("\n").map((t) => h("p", { text: t })),
        study.source ? h("p", { class: "hint" }, ["Based on: ", h("a", { href: study.source.url, target: "_blank", rel: "noopener noreferrer", text: study.source.label })]) : null,
      ]),
      runs,
    ].filter(Boolean);
  }

  const panel = h("div", { class: "cs-panel", role: "tabpanel", "aria-live": "polite" });
  let renderToken = 0;

  async function renderRun() {
    const run = currentRun();
    const count = run.inputs.length + run.outputs.length;
    for (const button of document.querySelectorAll(".cs-run .tabs button")) {
      button.setAttribute("aria-selected", String(button.dataset.tab === state.tab));
    }
    const filesCount = document.getElementById("cs-files-count");
    if (filesCount) filesCount.textContent = " " + count;
    const token = ++renderToken;
    panel.replaceChildren(h("p", { class: "muted", text: "Loading" }));
    let entries = state.entries.get(runKey());
    if (!entries) {
      try {
        entries = (await api("/api/case-studies/" + encodeURIComponent(currentStudy().id) + "/" + encodeURIComponent(run.id) + "/entries")).entries;
        state.entries.set(runKey(), entries);
      } catch (error) {
        if (token === renderToken) panel.replaceChildren(h("p", { class: "muted", text: error.message }));
        return;
      }
    }
    if (token !== renderToken) return;
    panel.replaceChildren();
    if (state.tab === "monitor") renderSummary(panel, entries);
    else if (state.tab === "conversation") renderTrace(panel, entries);
    else renderFiles(panel, entries);
  }

  function render() {
    renderList();
    const run = currentRun();
    const bar = h("div", { class: "cs-run-head" }, [
      h("div", { class: "cs-run-title" }, h("b", { text: run.label })),
      h("div", { class: "tabs", role: "tablist", "aria-label": "Run views" }, TABS.map(([id, label]) => h("button", {
        type: "button", role: "tab", "data-tab": id, "aria-selected": String(id === state.tab), onclick: () => select(id),
      }, id === "files" ? [label, h("span", { class: "count", id: "cs-files-count" })] : label))),
    ]);
    detail.replaceChildren(...renderHead(), h("div", { class: "cs-run" }, [bar, panel]));
    renderRun();
  }

  api("/api/case-studies").then((studies) => {
    state.studies = studies;
    const [studyId, second, third] = location.hash.slice(1).split("/");
    const found = studies.findIndex((s) => s.id === studyId);
    if (found >= 0) {
      state.study = found;
      const runs = studies[found].runs;
      const runIndex = runs.findIndex((r) => r.id === second);
      if (runIndex >= 0) state.run = runIndex;
      const tab = TABS.find(([id]) => id === (runIndex >= 0 ? third : second));
      if (tab) state.tab = tab[0];
    }
    render();
  }).catch((error) => { detail.textContent = error.message; });
})();
