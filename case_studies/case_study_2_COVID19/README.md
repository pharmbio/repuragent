# Case Study 2 (COVID-19)

Here RepurAgent acts as an **assistant to experimental scientists** on a real ~5,000-compound
SARS-CoV-2 phenotypic screen (original study by Elin *et al.*,
[doi:10.14293/iDR.25.010EA](https://drugrepocentral.scienceopen.com/hosted-document?doi=10.14293/iDR.25.010EA)).
The workflow is split into **four sequential sub-runs**, each with its own HTML transcript,
`input/`, and `output/`.

| Sub-run | HTML | What the agent did |
|---------|------|--------------------|
| [`primary_screen/`](primary_screen/) | `case_study_2_primary.html` | Integrate and normalize the three primary assays (Cell Painting morphology, antibody infection, CPE cytopathicity), flag confounders, and produce an integrated ranking. |
| [`primary_screen_constrain/`](primary_screen_constrain/) | `case_study_2_primary_constrain.html` | The same primary integration under an **additional constraint set**, with discrepancy explanations for the most discordant compounds and summary distribution plots. |
| [`validation_screen/`](validation_screen/) | `case_study_2_validation.html` | Normalize and rank the validation-stage readouts (A549-ACE2 morphology + infection, plus phospholipidosis counter-screen), with a confounder report. |
| [`final_selection/`](final_selection/) | `case_study_2_final.html` | Rank the **74 validation hits**, pull ChEMBL annotations (targets, MoA, approval), and produce the top-5 candidate dossiers with figures. |