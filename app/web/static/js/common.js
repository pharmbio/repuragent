/* Shared helpers: fetch wrapper, formatting, the mobile menu. */
(function () {
  "use strict";

  async function api(path, options) {
    const init = Object.assign({ credentials: "same-origin" }, options || {});
    if (init.json !== undefined) {
      init.method = init.method || "POST";
      init.headers = Object.assign({ "Content-Type": "application/json" }, init.headers);
      init.body = JSON.stringify(init.json);
      delete init.json;
    }
    const response = await fetch(path, init);
    let data = null;
    const type = response.headers.get("content-type") || "";
    if (type.includes("application/json")) data = await response.json();
    if (!response.ok) {
      let message = (data && (data.detail || data.message)) || response.statusText;
      if (Array.isArray(message)) message = message.map((m) => m.msg).join(" ");
      const error = new Error(message);
      error.status = response.status;
      throw error;
    }
    return data;
  }

  function formatSize(bytes) {
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / 1024 / 1024).toFixed(1) + " MB";
  }

  function formatDuration(seconds) {
    if (seconds == null) return "";
    if (seconds < 60) return seconds.toFixed(0) + " s";
    const m = Math.floor(seconds / 60);
    return m + " min " + String(Math.round(seconds % 60)).padStart(2, "0") + " s";
  }

  function formatWhen(iso) {
    const date = new Date(iso);
    if (isNaN(date)) return "";
    const now = new Date();
    const sameDay = date.toDateString() === now.toDateString();
    const opts = sameDay ? { hour: "2-digit", minute: "2-digit" } : { day: "numeric", month: "short", hour: "2-digit", minute: "2-digit" };
    return date.toLocaleString(undefined, opts);
  }

  function h(tag, attrs, children) {
    const node = document.createElement(tag);
    for (const [key, value] of Object.entries(attrs || {})) {
      if (value == null || value === false) continue;
      if (key === "text") node.textContent = value;
      else if (key === "html") node.innerHTML = value;
      else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
      else node.setAttribute(key, value === true ? "" : value);
    }
    for (const child of [].concat(children || [])) {
      if (child == null || child === false) continue;
      node.append(child.nodeType ? child : document.createTextNode(child));
    }
    return node;
  }

  // A rendered table of rows; `head` is the header row, or null when the rows have none.
  function previewTable(head, rows) {
    return h("table", {}, [
      head ? h("thead", {}, h("tr", {}, head.map((c) => h("th", { text: c, title: c })))) : null,
      h("tbody", {}, rows.map((r) => h("tr", {}, r.map((c) => h("td", { text: c, title: c }))))),
    ]);
  }

  // The nodes a file preview shows, from the server's preview payload. `src` is the file's own
  // URL, which images and PDFs are shown from. Shared by the workspace and the case studies.
  // DOM append() renders null as the text "null", so every list is filtered before it is used.
  function renderPreview(data, src, name) {
    const hint = (text) => h("p", { class: "hint", text });
    let nodes;
    if (data.type === "image") nodes = [h("img", { src, alt: name })];
    else if (data.type === "pdf") nodes = [h("iframe", { class: "preview-pdf", src, title: name })];
    else if (data.type === "text") nodes = [h("pre", { text: data.text }), data.truncated ? hint("Showing the first part of the file.") : null];
    else if (data.type === "table") {
      nodes = [
        data.note ? hint(data.note) : null,
        previewTable(data.columns, data.rows),
        data.truncated ? hint("Showing the first " + data.rows.length + " rows.") : null,
      ];
    } else if (data.type === "document") {
      const heading = { 1: "h3", 2: "h4", 3: "h5" };
      nodes = [
        data.note ? hint(data.note) : null,
        h("div", { class: "preview-doc" }, data.blocks.map((b) => {
          if (b.kind === "heading") return h(heading[b.level] || "h5", { text: b.text });
          if (b.kind === "list") return h("ul", {}, b.items.map((t) => h("li", { text: t })));
          if (b.kind === "table") return previewTable(b.rows.length > 1 ? b.rows[0] : null, b.rows.length > 1 ? b.rows.slice(1) : b.rows);
          return h("p", { text: b.text });
        })),
        data.truncated ? hint("Showing the first part of the document.") : null,
        data.blocks.length ? null : h("p", { class: "muted", text: "This document has no text to show." }),
      ];
    } else nodes = [h("p", { class: "muted", text: data.message || "No preview." })];
    return nodes.filter(Boolean);
  }

  const toggle = document.getElementById("nav-toggle");
  const links = document.getElementById("nav-links");
  if (toggle && links) {
    toggle.addEventListener("click", () => {
      const open = links.dataset.open !== "true";
      links.dataset.open = String(open);
      toggle.setAttribute("aria-expanded", String(open));
    });
  }

  window.RA = { api, formatSize, formatDuration, formatWhen, h, renderPreview };
})();
