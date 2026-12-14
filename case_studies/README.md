# `agent_trace/`: Raw RepurAgent runs

This directory preserves the **actual runs of RepurAgent** for each case study: the full
reasoning transcript plus every file the agent read (`input/`) and wrote (`output/`).


Each case study folder contains:

- A **`case_study_*.html`** transcript: the complete agent conversation, including its
  planning, tool calls, and intermediate results. (These can
  also be viewed live at [https://repuragent.serve.scilifelab.se](https://repuragent.serve.scilifelab.se).)
- One or more **`input/`** folders: the exact files handed to the agent.
- One or more **`output/`** folders: the files the agent generated (rankings, knowledge
  graphs, ADMET predictions, annotations, figures, and agent-authored run logs/reports).

## Contents

| Folder | Case study | Structure |
|--------|-----------|-----------|
| `case_study_1_AML/` | AML: end-to-end repurposing | Single run: one HTML trace + one `output/` folder. |
| `case_study_2_COVID19/` | COVID-19: agent as assistant | Four sub-runs, one per screening stage (`primary_screen`, `primary_screen_constrain`, `validation_screen`, `final_selection`), each with its own HTML trace, `input/`, and `output/`. |
| `case_study_3_MSD/` | MSD: library prioritization | Single run: one HTML trace + `input/` (SPECS library) + `output/`. |