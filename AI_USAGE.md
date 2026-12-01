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
| 2026-11-17 | Claude | Checked NOAA inclusion criteria for significant earthquakes | `data/README.md` (limitations section) | Cross-checked inclusion thresholds against the official NOAA NCEI documentation; wrote the limitations section in our own words. |
| 2026-11-18 | Claude | Refined layout and styling for Fig. 1 and Fig. 2 (active titles, colour-blind-safe palette, log scale) | `visuals/fig1_rq1_income_groups.png`, `visuals/fig2_rq2_magnitude_human_losses.png` | Verified plotted median values against summary tables in `scripts/eda.ipynb`. |
| 2026-11-18 | Claude | Structured layout for the Milestone 2 webpage | `index.html` | Inspected the rendered page locally and on GitHub Pages; confirmed all images and links load without broken paths. |
| 2026-11-28 | Claude | Proposed an RQ3 figure design, wrote damage-per-death histogram code, and added repo-root path resolution | `scripts/figures.py` (`fig3_rq3_damage_per_death`), `visuals/fig3_rq3_damage_per_death.png` | Recomputed n = 410, the GDP split ($4,278), and both group medians in pandas; ran the script from the repo root and from a notebook subdirectory. |
| 2026-11-29 | Claude | Drafted interactive Plotly scatter chart with country highlight control | `scripts/interactive_figure.py`, `visuals/interactive_damage_per_death.html` | Verified Spearman ρ = 0.61 in pandas and spot-checked hover tooltips (including Turkey 2023) against `cleaned_data.csv`. |
| 2026-11-29 | Claude | Drafted file descriptions and root-level run instructions | `README.md` | Verified every referenced file exists in the repository, executed commands in sequence, and wrote findings in our own words. |
| 2026-12-01 | Gemini | Iterated on trend-over-time chart designs and wrote Google Colab code for the annual tsunami-generating earthquake share (M ≥ 6.5, 1960–2024) | `scripts/figures.py` / Colab trend analysis, `fig4_trend_tsunami_share.png` | Verified filtered event count (n = 1,012 for M ≥ 6.5 in 1960–2024) and annual mean tsunami share (~52.6%) in Python; checked colour-blind-safe palette (`#56B4E9`) and axis labels. |

Sections written entirely in our own words: data card, limitations, conclusions. (No AI-generated prose was used in these sections.)
