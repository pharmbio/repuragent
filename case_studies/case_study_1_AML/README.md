# Case Study 1 (AML)

RepurAgent's **end-to-end** run for Acute Myeloid Leukemia (AML). The agent
was asked to build a disease knowledge graph, find candidate drugs, predict ADMET
properties, score/rank them, and return the top 20.

- **`case_study_1.html`**: full agent reasoning transcript.
- **`output /`**: everything the agent generated (note the trailing space in the folder name).

## Key output files

| File | Description |
|------|-------------|
| `kg_MONDO_0018874.pkl` | Pickled disease knowledge graph built by the agent. |
| `associated_genes.csv`, `pathways.csv`, `mechanism_of_actions.csv` | Disease entities queried from the knowledge graph (genes, pathways, MoA). |
| `protein_drug_candidates.csv`, `pathway_drug_candidates.csv`, `mechanism_drug_candidate.csv` | Candidate drugs retrieved per evidence type. |
| `known_drugs.csv` | Drugs already indicated for AML. |
| `master_dataset.csv`, `master_compounds_dedup_by_inchikey.csv` | Merged, de-duplicated candidate table. |
| `*_results.csv` (`AMES`, `BBB`, `CYP1A2/2C19/2C9/2D6/3A4`, `hERG`, `PAMPA`, `PGP`, `Lipophilicity`, `Solubility`) | Per-endpoint ADMET predictions from ML models. |
| `full_ranked_list.csv` | All candidates scored and ranked. |
| `top20_for_experimental_testing.csv` | Top-20 drugs with mechanistic score, evidence counts, max clinical phase,  and ADMET flags. |