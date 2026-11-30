# AI usage statement

List every use of an AI assistant (ChatGPT, Claude, Copilot, Gemini, etc.) in this project. Every member must be able to explain all submitted code and figures.

| Date | Tool | Task (what you asked) | Where it is used (file/section) | What you verified and how |
# AI usage statement

List every use of an AI assistant (ChatGPT, Claude, Copilot, Gemini, etc.) in this project. Every member must be able to explain all submitted code and figures.

| Date | Tool | Task (what you asked) | Where it is used (file/section) | What you verified and how |
|---|---|---|---|---|
| 2026-11-16 | ChatGPT | Requested assistance with developing and debugging the data downloading script. | `scripts/download_data.py` | Ran the script  and verified that the datasets were downloaded successfully. Checked the output record counts. |
| 2026-11-16 | ChatGPT | Requested assistance with data preprocessing, including cleaning, transforming, merging datasets from different sources, handling missing values, and resolving implementation issues. | `scripts/preprocess.py` | Reviewed the preprocessing steps, checked the resulting dataset structure and columns, and inspected the output (cleaned_data.csv) CSV files. |
| 2026-11-16 | Claude | Asked for assistance with exploratory data analysis (EDA), including statistical analysis, descriptive statistics, group comparisons, and interpreting relationships between variables. | `scripts/eda.ipynb` | Reviewed the analysis outputs, statistical results, and generated plots to ensure they were consistent with the research questions and dataset. |
| 2026-11-17 | Claude | Requested help developing and improving data visualizations, including  formatting axes, displaying statistical information, and improving figure readability. | `scripts/figures.py`  | The generated figures were examined; axis labels, scales, legends, and the plotted variables were checked; and the visualizations were compared against the analytical dataset. |
| 2026-11-17 | Claude | Check the NOAA inclusion criteria for significant earthquakes | `data/README.md` (limitations, written in our own words) | Read the criteria on the NOAA NCEI website ourselves |
| 2026-11-18 | Claude | Feedback on Fig. 1 and Fig. 2 layout (titles, colour-blind safe palette, log axes) | `visuals/fig1_rq1_income_groups.png`, `visuals/fig2_rq2_magnitude_human_losses.png` | Checked plotted medians against the summary tables in the notebook |
| 2026-11-18 | Claude | Help structure the M2 webpage | `index.html` | Opened the page locally and on GitHub Pages; checked all images and links load |
| 2026-11-28 | Claude | Suggest a non-obvious RQ3 figure; write code for the damage-per-death histogram (Fig. 3); make the script find the repo root when run from any folder | `scripts/figures.py` (`fig3_rq3_damage_per_death`), `visuals/fig3_rq3_damage_per_death.png` | Recomputed n = 410, the GDP split ($4,278) and both medians by hand in pandas; ran the script from the repo root and from inside a notebook |
| 2026-11-29 | Claude | Write the interactive plotly chart (damage per death vs GDP per capita, with country highlight menu) | `scripts/interactive_figure.py`, `visuals/interactive_damage_per_death.html` | Checked Spearman ρ = 0.61 in pandas; spot-checked hover values (e.g. Turkey 2023) against `cleaned_data.csv` |
| 2026-11-29 | Claude | Draft README file descriptions and run steps | `README.md` | Checked every listed file exists and ran the commands in order; findings rewritten in our own words |

Sections written entirely in our own words: data card, limitations, conclusions.
