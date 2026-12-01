# IE 421 - Data Science for Engineers Term Project (Please keep this main title in Readme as it is)

## Earthquake Impacts: The Role of Economic Prosperity, Tsunamis, and Magnitude (1960–2024)
Earthquakes of similar magnitude can have very different consequences depending on where they occur. While some events result in significant loss of life, others cause substantial economic damage. These differences highlight the importance of understanding the factors associated with the varying impacts of earthquakes.

This project explores how a country's economic prosperity is associated with earthquake-related loss of life and economic damage, how human and economic losses differ between significant earthquakes with and without a recorded tsunami association within the same half-unit magnitude band, and whether higher reported death tolls are associated with greater economic damage.

Using global earthquake and economic data from 1960 to 2024, we aim to better understand why the impacts of significant earthquakes vary across countries and events.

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
- `scripts/figures.py`: Produces the static, interactive, advanced figures in `visuals/` and holds the shared helper functions (medians, bootstrap CIs, Spearman).
- `scripts/interactive_figure.py`: Produces the interactive plotly chart `visuals/interactive_damage_per_death.html`.
- `scripts/eda.ipynb`: Exploratory analysis notebook with the summary tables and statistics behind each figure.
- `visuals/fig1_income_groups.png`: RQ1, a comparison of median reported deaths and median economic damage across four GDP per capita quartiles (Q1–Q4).
- `visuals/fig2_magnitude_tsunami_loss_relationship.png`: RQ2, an exploration of the relationship between earthquake magnitude, tsunami association, and human and economic losses. The visualization compares reported human losses and economic damage across earthquake magnitude bands (5.5–8.5), distinguishing tsunami-associated events from those without a recorded tsunami association. 
- `visuals/fig3_rq3_damage_per_death.png`: RQ3 × RQ1, the distribution of economic damage per reported death between the poorer and richer halves of countries.
- `visuals/fig4_trend_tsunami_share.png`: RQ2, a time-series analysis showing the annual percentage of significant earthquakes (magnitude ≥ 6.5) associated with a tsunami between 1960 and 2024.
- `visuals/interactive_deaths_vs_damage.html`: Interactive RQ3 visualization, a scatter plot exploring the relationship between reported deaths and economic damage. Users can filter earthquakes by tsunami association and adjust the earthquake magnitude range interactively.
- `visuals/map_damage_per_death.html`: An interactive RQ1 × RQ2 × RQ3 visualization—a country-level map displaying the average economic damage per reported death. Users can interactively explore country-level earthquake data, including reported deaths, economic damage, GDP per capita, and the association with tsunamis.
- `index.html`: The main webpage for GitHub Pages hosting.
- `PROPOSAL.md`: The project Proposal, outlining the research problem, selected datasets, research questions.
- `AI_USAGE.md`: AI usage statement.
- `requirements.txt`: Python libraries the scripts need.
- `.github/`: The automatic repository check.

## How to run (from the repository root)
```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/preprocess.py
python scripts/figures.py
```

## Key findings
1. Income and earthquake impacts: Earthquakes in higher-GDP countries show fewer reported deaths but greater reported economic damage than those in lower-GDP countries.
2. Magnitude, tsunami association, and losses: At comparable earthquake magnitudes, tsunami-associated events do not consistently show higher reported human or economic losses than events without a recorded tsunami association.
3. Economic damage per reported death: In 410 earthquakes for which reported deaths, economic damage, and GDP were available, the median economic damage per reported death was approximately 22 times higher in the group of wealthier countries compared to the group of poorer countries.

## Hosting
The project website is prepared for hosting using GitHub Pages.

Repository: https://github.com/BILGI-IE-421/ie421-2026-2027-1-termproject-save-the-pandas

Website: https://bilgi-ie-421.github.io/ie421-2026-2027-1-termproject-save-the-pandas/
