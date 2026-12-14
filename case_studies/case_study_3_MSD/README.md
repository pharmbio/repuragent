# Case Study 3 (MSD)

RepurAgent's **library-prioritization** run for Multiple Sulfatase Deficiency (MSD), an ultra-rare disease. The agent was given a ~5,000-compound SPECS
library and asked to prioritize it for repurposing potential, assigning confidence tiers.

- **`case_study_3.html`**: full agent reasoning transcript.
- **`input/SPECS-library.csv`**: the input library (5,159 compounds: `compound_name`, `chembl_id`).
- **`output /`**: the agent's outputs (note the trailing space in the folder name).

## Key output files

| File | Description |
|------|-------------|
| `kg_Orphanet_585.pkl` | Pickled MSD knowledge graph |
| `annotations_drugs_info.xlsx`, `annotations_drugs_moa.xlsx`, `annotations_drugs_assay.xlsx`, `annotations_drugs_assay_targets_info.xlsx`, `annotations_targets_info.xlsx`, `annotations_pathway_info.xlsx` | ChEMBL-derived annotation tables joined to the library. |
| `MSD_repurposing_screen_all.csv` | Full ranked screen: rank, target, mechanism category + rationale, supporting evidence, `confidence_tier` (High/Medium/Low), composite score, pChEMBL, physchem, and tier-hit flags.|
