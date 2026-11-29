# AI usage statement

List every use of an AI assistant (ChatGPT, Claude, Copilot, Gemini, etc.) in this project. Every member must be able to explain all submitted code and figures.

| Date | Tool | Task (what you asked) | Where it is used (file/section) | What you verified and how |
# AI usage statement

List every use of an AI assistant (ChatGPT, Claude, Copilot, Gemini, etc.) in this project. Every member must be able to explain all submitted code and figures.

| Date | Tool | Task (what you asked) | Where it is used (file/section) | What you verified and how |
|---|---|---|---|---|
| 2026-11-16 | Claude | Review our EDA notebook; remove the mock-data and Colab `git clone` cells; translate code comments to English | `scripts/eda.ipynb` | Re-ran the notebook top to bottom on `data/cleaned_data.csv`; checked that all numbers come from the real data |
| 2026-11-17 | Claude | Suggest robust statistics for skewed loss data (medians, Spearman, bootstrap CIs incl. country-cluster resampling) and help write the helper functions | `scripts/figures.py` (`median_ci`, `spearman_ci`, `median_diff_ci`, `spearman_cluster_ci`) | Compared outputs with pandas `median()` / `corr(method="spearman")`; re-ran with different seeds to check CI stability |
| 2026-11-17 | Claude | Check the NOAA inclusion criteria for significant earthquakes | `data/README.md` (limitations, written in our own words) | Read the criteria on the NOAA NCEI website ourselves |
| 2026-11-18 | Claude | Feedback on Fig. 1 and Fig. 2 layout (titles, colour-blind safe palette, log axes) | `visuals/fig1_rq1_income_groups.png`, `visuals/fig2_rq2_magnitude_human_losses.png` | Checked plotted medians against the summary tables in the notebook |
| 2026-11-18 | Claude | Help structure the M2 webpage | `index.html` | Opened the page locally and on GitHub Pages; checked all images and links load |
| 2026-11-28 | Claude | Suggest a non-obvious RQ3 figure; write code for the damage-per-death histogram (Fig. 3); make the script find the repo root when run from any folder | `scripts/figures.py` (`fig3_rq3_damage_per_death`), `visuals/fig3_rq3_damage_per_death.png` | Recomputed n = 410, the GDP split ($4,278) and both medians by hand in pandas; ran the script from the repo root and from inside a notebook |
| 2026-11-29 | Claude | Write the interactive plotly chart (damage per death vs GDP per capita, with country highlight menu) | `scripts/interactive_figure.py`, `visuals/interactive_damage_per_death.html` | Checked Spearman ρ = 0.61 in pandas; spot-checked hover values (e.g. Turkey 2023) against `cleaned_data.csv` |
| 2026-11-29 | Claude | Draft README file descriptions and run steps | `README.md` | Checked every listed file exists and ran the commands in order; findings rewritten in our own words |
| YYYY-MM-DD | ChatGPT | (what you asked) | (file/section) | (how you checked it) |

Sections written entirely in our own words: data card, limitations, conclusions.

Sections written entirely in our own words: data card, limitations, conclusions.
