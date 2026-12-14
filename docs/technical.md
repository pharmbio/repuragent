# Technical Details

This chapter presents technical details under the hood of Repuragent. It provides developers with the understanding needed to customise the system. Use this section when you need to extend the system (e.g., add a new tool), audit data flows, or explain to others exactly how Repuragent handles their information. Refer back to the [Usage Guidelines](shared_usage.md) for operator-facing workflows.

## 5.1 System Architecture Overview

### 5.1.1 Core Services

| Component | Role | Local app | Web app |
| --- | --- | --- | --- |
| UI/API | FastAPI serving static pages, a JSON API and an event stream (`app/web/`) | Listens on `127.0.0.1`; no sign-in, a Host/Origin guard instead | Same pages, plus sign-in and retention |
| Agent graph | `core/agents/agentic_system.py` — classify → plan → human approval → a nested execution subgraph | Identical | Identical |
| Short-term memory | LangGraph checkpoints (conversations, tool outputs) | SQLite, `persistence/memory/shortterm_memory/langgraph_checkpoints.db` | PostgreSQL database |
| Conversation list | Titles and rendered timelines | The `conversations` table in the same SQLite file | The `user_threads` table, scoped by account |
| Long-term memory | Chroma episodic store (`persistence/memory/episodic_memory`) | On disk, inside the mounted volume | Same path |
| SOP retrieval | `backend/sop_rag` — an ensemble retriever (BM25 + parent-document dense) with an incremental indexer | `persistence/memory/sop_documents/ensemble` | Same layout |


### 5.1.2 Data Flow

1. **User input** is posted to `/api/threads/<id>/messages`. The run executes on the server (`app/web/runs.py`), independent of the browser tab, which follows it over an event stream; LangGraph checkpoints it, and it becomes the “messages” consumed by the graph.
2. **Routing** (`task_classifier`) decides between a full plan, a direct execution, a follow-up, and a question about the conversation itself. It routes on *dependence*, not size, so a follow-up like “now rank those by hERG risk” is recognised as one.
3. **Planning agent** produces the breakdown and the run stops at a human-approval interrupt. Approval may carry conditions, which become constraints on the execution.
4. **`plan_init`** parses the approved plan into `plan.md` in the conversation's output folder. That file is the contract the supervisor executes and the progress the task-monitor panel renders.
5. **Supervisor** writes a brief per step and delegates it to a specialist, recording each outcome with `plan_update`. Specialists are context-isolated: by default each sees its brief and its own work, not the conversation. A delegation that continues one of the specialist's sessions also shows it its own earlier work in that session (see *Specialist sessions*).
6. **Specialist agents** (research, prediction, data) are LangGraph nodes bound to tool suites. Tool calls persist artifacts via `backend/utils/output_paths.py` inside the active conversation's directory.
7. **Report agent** writes the final answer against the evidence the run produced.
8. **Files** are addressed by opaque keys (`data:<path>` / `results:<path>`), never by a filesystem path. A key resolves only if it is listed for that conversation and lies inside its own folders, and HTML or SVG an agent wrote is always served as a download, never rendered on the app's origin.

## 5.2 Agents & Tools

The graph is assembled in `core/agents/agentic_system.py`; each agent is built with
`langchain.agents.create_agent`, and the tool suite each one receives is the list of the
same name in `core/agents/agents.py`. Agent-facing tools all live in `core/tools/`, which
is therefore the complete inventory of what the system can do.

### Planning agent (`PLANNING_TOOLS`)

- **Main role:** decomposes user requirements into a multi-step plan before execution begins.
- **Tools:**
  - `literature_search_litsense` – ranked PubMed passages via the LitSense API.
  - `protocol_search_sop` – RAG tools for REMEDi4ALL's SOPs.
- **Notes:** Uses `PLANNING_SYSTEM_PROMPT`, whose Examples placeholder is filled from episodic memory by the context middleware. It also has `read_files`, so it can look at an upload before planning around it. Its output format is parsed by `parse_plan_steps` — change one and the other must follow.

---

### Research agent (`RESEARCH_TOOLS`)

- **Main role:** gathers biomedical context, builds or inspects knowledge graphs, and surfaces citations plus KG-derived candidates.
- **Tools:**
  - `literature_search_litsense` – ranked PubMed passages via the LitSense API.
  - `protocol_search_sop` – RAG tools for REMEDi4ALL's SOPs.
  - `annotate_chemicals` – Collect drug annotations from public chemical databases (including, ChEMBL, UniChem, PubChem, and KEGG) based on exact match with query pattern.
  - `search_disease_id` – resolves disease names to the identifiers required by KGG.
  - `create_knowledge_graph` – kicks off KGG graph generation and stores it as a pickle file.
  - `extract_drugs_from_kg` – pulls drug nodes plus metadata from an existing KG.
  - `extract_proteins_from_kg` – pulls protein targets from the KG snapshot.
  - `extract_pathways_from_kg` – pulls pathway associations captured in the KG.
  - `extract_mechanism_of_actions_from_kg` – pulls MoA relationships from the KG.
  - `getDrugsforProteins` – pulls Open Targets `knownDrugs` rows given proteins.
  - `getDrugsforMechanisms` – queries ChEMBL’s mechanism/molecule endpoints for the supplied MoA strings, filters by phase/type, and returns the matching drug set with SMILES.
  - `getDrugsforPathways` – resolves pathway names to Reactome IDs, maps associated proteins to Ensembl IDs, and reuses Open Targets `knownDrugs` + ChEMBL SMILES to list pathway-linked drugs.

---

### Data agent (`DATA_TOOLS`)

- **Main role:** performs data analysis and visualization inside a sandboxed workspace.
- **Tools:**
  - `python_executor` – sandboxed Python REPL (pandas, NumPy, RDKit, scikit-learn, etc.) that preserves state between calls. It is an AST-walking interpreter, not `exec`, and every write is clamped inside the conversation's output folder.
  - `reset_python_state` – clears the Python namespace to recover from errors or keep memory low.
  - `read_files` – bounded reads of uploads and outputs, with a preview envelope for large files.

---

### Prediction agent (`PREDICTION_TOOLS`)

- **Main role:** standardizes SMILES inputs and executes CPSign/RDKit models to score ADME/Tox liabilities plus physicochemical properties.
- **Tools:**
  - `predict_repurposedrugs` – new-indication prediction for a set of candidates.
  - `CYP3A4_classifier` – CPSign classification model for CYP3A4 inhibition.
  - `CYP2C19_classifier` – CPSign classification model for CYP2C19 inhibition.
  - `CYP2D6_classifier` – CPSign classification model for CYP2D6 inhibition.
  - `CYP1A2_classifier` – CPSign classification model for CYP1A2 inhibition.
  - `CYP2C9_classifier` – CPSign classification model for CYP2C9 inhibition.
  - `hERG_classifier` – CPSign classification model for hERG cardiotoxicity risk.
  - `AMES_classifier` – CPSign classification model for Ames mutagenicity.
  - `PGP_classifier` – CPSign classification model for P-gp substrate.
  - `PAMPA_classifier` – CPSign classification model for PAMPA permeability.
  - `BBB_classifier` – CPSign classification model for Blood–brain Barrier Penetration.
  - `Solubility_regressor` – CPSign regression model for solubility (output logS).
  - `Lipophilicity_regressor` – RDKit-backed logP estimator.
- **Notes:** Every tool writes its output to a CSV under `persistence/results/<thread_id>/`, and the sidebar lists it for download. The classifiers are **conformal**: a prediction of `0.5` means both labels are plausible at the configured confidence — an abstention, not a probability, and not something to average. CPSign also silently omits structures it cannot featurize, so results are joined on `smiles`, never on row order.

---

### Report agent (`REPORT_TOOLS`)

- **Main role:** assembles the final narrative brief once execution completes.
- **Tools:** `read_files`, `python_executor` — enough to open an artifact it needs to cite.
- **Notes:** Guided by the report prompts, which emit `# Response Summary` → `## Answer` / `## Evidence` / `## Open Issues`. Those headings are what the report stylesheet is built around. Unlike the specialists, the report agent keeps the full conversation view, because it is the one that has to cite evidence.

---

### Supervisor (`core/agents/handoff.py`)

- **Main role:** executes the approved plan by delegating one step at a time, and keeps `plan.md` current.
- **Tools:**
  - `transfer_to_research_agent` / `transfer_to_prediction_agent` / `transfer_to_data_agent` – hand one step to a specialist. The brief is asked for in parts (`objective`, `inputs`, `artifacts`, `constraints`, `expected_output`, `context`) rather than as free text, because the specialist is context-isolated and the brief is its entire input. An optional `session_id` continues one of that specialist's earlier sessions instead of starting a fresh one. A brief with a dangling reference, an unexplained artifact or no expected output is refused and comes back to be rewritten, and so is an unknown `session_id`.
  - `plan_status` / `plan_update` – read and advance the on-disk plan. `plan_update` validates the step number and status against the file, timestamps it, and returns the refreshed ledger; that ledger *is* the progress display.
- **Notes:** The report agent is a graph node rather than a delegation target, so there is no `transfer_to_report_agent`. 

### Specialist sessions (`core/agents/sessions.py`)

Every delegation opens a session, recorded on the handoff brief itself (`specialist_session` in the brief's `additional_kwargs`), so it survives the checkpoint and a reload without a new state field. Ids are `<short role>-<n>` (`data-1`, `research-2`) and are chosen by the handoff tool, never by the model.

- **Fresh by default.** Without `session_id` the specialist's input is exactly as before: its brief and its own work on it.
- **Continuing.** With `session_id`, the specialist also sees its own earlier work in that session, and only that: its earlier briefs, tool calls and reports, not the conversation or other sessions. Its system prompt says it is continuing, and tells it not to rely on Python variables from earlier delegations but to reload what it needs from the saved files. The brief must still stand alone.
- **Session list.** The supervisor's context lists the sessions it can continue, most recently used first, with each brief's objective. It is built from the stored briefs, so sessions delegated before a context summary stay listed.
- **Limits.** Continued history is bounded: at most `SPECIALIST_SESSION_MAX_SPANS` earlier delegations (default 3) within `SPECIALIST_SESSION_HISTORY_MAX_CHARS` (default 40000). Each earlier delegation's tool results are trimmed to `TOOL_RESULT_ELIDED_CHARS` (default 800) so the code that produced them is kept rather than evicted by one large output. Older delegations are dropped whole; a single oversized one keeps only its brief and final report; a short note says what was left out. The list shows `SPECIALIST_SESSION_LIST_MAX_ITEMS` sessions in detail (default 10) and only the ids of older ones.
- **Shared, as before.** The Python interpreter and the conversation's files are shared by all sessions; a session does not get its own interpreter.
- **Stopped turns.** Stopping a run still discards that turn's specialist work, so a stopped delegation leaves no session to continue, and its id may be used again.
