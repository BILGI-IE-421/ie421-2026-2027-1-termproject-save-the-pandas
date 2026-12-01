# IE 421 - Data Science for Engineers Term Project (Please keep this main title in Readme as it is)

## Who Pays the Price of an Earthquake? Prosperity, Tsunamis and Losses from Significant Earthquakes (1960–2024)
Earthquakes of similar size can have very different consequences depending on where they strike. This project combines the NOAA/NCEI Significant Earthquake Database (1960–2024) with World Bank GDP per capita (constant 2015 US$) and the US CPI from FRED, which we use to convert damage to 2024 US dollars. Each event is matched to the GDP per capita of the affected country in the year it occurred. We ask three questions. First, how is economic prosperity associated with the loss of lives and with economic damage? Second, within the same half-unit magnitude band, how do losses differ between earthquakes with and without a recorded tsunami association? Third, do higher reported deaths go together with greater economic damage? Because loss figures are highly skewed and many are missing, we rely on medians, Spearman correlations and bootstrap confidence intervals rather than means. We also keep in mind that NOAA lists an event only if it meets at least one significance criterion, and that a blank loss field can mean zero or unknown. Our results describe associations in recorded data, not causal effects, and reporting quality itself varies with country income.

## Student Names
- Avsu Evren (122203065)
- İlke Bakangil (122203050)
- Yasemin Celiloğlu (122203054)

## Files (Explain each of them with a sentence)
- `data/cleaned_data.csv`: The cleaned event-level table (one row per earthquake) with magnitude, tsunami flag, deaths, damage in 2024 US$, and the country's GDP per capita in the event year.
- `data/README.md`: The data card, which describes the three sources, every column, the cleaning steps and the known limitations.
- `downloads/raw/`: Raw files created by `download_data.py`. They are not committed and can be downloaded again at any time.
- `scripts/download_data.py`: Downloads the NOAA earthquake data, World Bank GDP per capita and FRED CPI into `downloads/raw/`.
- `scripts/preprocess.py`: Cleans and merges the three raw datasets, converts damage to 2024 US$ with the CPI, and writes `data/cleaned_data.csv`.
- `scripts/figures.py`: Produces the static figures (Fig. 1–3) in `visuals/` and holds the shared helper functions (medians, bootstrap CIs, Spearman).
- `scripts/interactive_figure.py`: Produces the interactive plotly chart `visuals/interactive_damage_per_death.html`.
- `scripts/eda.ipynb`: Exploratory analysis notebook with the summary tables and statistics behind each figure.
- `visuals/fig1_rq1_income_groups.png`: RQ1, a comparison of median deaths and damage across GDP per capita quartiles.
- `visuals/fig2_rq2_magnitude_human_losses.png`: RQ2, the relationship between magnitude band and human losses for events with and without a tsunami association.
- `visuals/fig3_rq3_damage_per_death.png`: RQ3 × RQ1, the distribution of economic damage per reported death in poorer vs richer countries.
- `visuals/interactive_damage_per_death.html`: Interactive scatter of damage per reported death against GDP per capita, with a menu to highlight one country's earthquakes.
- `index.html`: The main webpage for GitHub Pages hosting.
- `PROPOSAL.md`, `AI_USAGE.md`: Our proposal and our AI usage statement.
- `requirements.txt`: Python libraries the scripts need.
- `.github/`: The automatic repository check.

## How to run (from the repository root)
```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/preprocess.py
python scripts/figures.py
python scripts/interactive_figure.py
```

## Key findings
1. Earthquakes of similar magnitude (median 5.8–6.2) kill more people in poorer countries (median 9 reported deaths in the poorest GDP quartile vs 3 in the richest) but cause far less recorded damage (about $21M vs $178M).
2. Per reported death, earthquakes in the richer half of countries cause about 22 times more damage than in the poorer half (median ≈ $20.3M vs ≈ $0.94M; Spearman ρ = 0.61, n = 410). Losses are also very concentrated: just 10 events account for 75% of all reported deaths.
3. Within the same magnitude band, we found no clear difference in median losses between tsunami-associated and other earthquakes (every bootstrap CI for the difference contains 0). However, tsunami events much less often have a recorded death figure (27% vs 67% in the M6.5–6.9 band), so this comparison rests on few events.

## Hosting
The project website is prepared for hosting using GitHub Pages.

Repository: https://github.com/BILGI-IE-421/ie421-2026-2027-1-termproject-save-the-pandas

Website: https://bilgi-ie-421.github.io/ie421-2026-2027-1-termproject-save-the-pandas/
