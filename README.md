# IE 421 - Data Science for Engineers Term Project 

## One Planet Different Impacts
Earthquakes of similar magnitude can leave very different footprints: some are measured mainly in lives lost, others mainly in economic damage. This project examines how these consequences vary with economic conditions, earthquake magnitude and recorded tsunami association.

We merge 2,635 significant earthquakes from the NOAA database (1960–2024) with country-year GDP per capita from the World Bank and US CPI from FRED, which we use to express damage in 2024 US dollars. We address three questions: how GDP per capita is associated with reported deaths and economic damage; how losses differ between earthquakes with and without a recorded tsunami association within the same half-unit magnitude band; and whether higher reported death tolls go together with greater economic damage.

Because loss figures are heavily skewed and often missing, we rely on medians, Spearman rank correlations and bootstrap confidence intervals rather than means, and we treat blank NOAA fields as missing, not zero. We use exploratory data analysis, statistical comparisons, and static, interactive, and map-based visualizations to communicate our findings. Lower-GDP events show more reported deaths but far less recorded damage; tsunami association shows no consistent difference in losses at comparable magnitudes; and deaths and damage are only moderately correlated (Spearman's ρ = 0.44). The results highlight differences in reported human and economic impacts while acknowledging limitations in the available records and indicators; they describe associations, not causal effects.

## Student Names
- Avsu Evren (122203065)
- İlke Bakangil (122203050)
- Yasemin Celiloğlu (122203054)

## Files 
- `data/cleaned_data.csv`: The cleaned event-level table (one row per earthquake) with magnitude, tsunami flag, deaths, damage in 2024 US$, and the country's GDP per capita in the event year.
- `data/README.md`: The data card, which describes the three sources, every column, the cleaning steps and the known limitations.
- `downloads/raw/`: A temporary directory created by `download_data.py` to store the original raw datasets locally during preprocessing; it is not included in the repository.
- `scripts/download_data.py`: Downloads the NOAA earthquake data, World Bank GDP per capita and FRED CPI into `downloads/raw/`.
- `scripts/preprocess.py`: Cleans and merges the three raw datasets, converts damage to 2024 US$ with the CPI, and writes `data/cleaned_data.csv`.
- `scripts/figures.py`: Produces the static, interactive, advanced figures in `visuals/` and holds the shared helper functions (medians, bootstrap CIs, Spearman). 
- `scripts/eda.ipynb`: Exploratory analysis notebook with the summary tables and statistics behind each figure.
- `visuals/`: Contains all static and interactive visualizations generated during the analysis, including:

   - `fig1_income_groups.png`: Compares median reported deaths and median economic damage across four groups based on GDP per capita quartiles (Q1–Q4).
   - `fig2_magnitude_tsunami_loss_relationship.png`: Explores the relationship between earthquake magnitude, tsunami association, and human and economic losses.
   - `fig3_trend_tsunami_share.png`: Shows the annual percentage of significant earthquakes (magnitude ≥ 6.5) associated with a tsunami between 1960 and 2024.
   - `fig4_damage_per_death.png`: Compares the distribution of economic damage per reported death between lower-income and higher-income country groups.
   - `fig5_interactive_deaths_vs_damage.html`: An interactive scatter plot exploring the relationship between reported deaths and economic damage, with filters for tsunami association and earthquake magnitude.
   - `fig6_map_damage_per_death.html`: An interactive country-level map visualizing average economic damage per reported death and providing access to country-level information on reported deaths, economic damage, GDP per capita, and tsunami association.
- `index.html`: The main webpage for GitHub Pages hosting.
- `PROPOSAL.md`: The project Proposal, outlining the research problem, selected datasets, research questions.
- `AI_USAGE.md`: AI usage statement.
- `requirements.txt`: Python libraries the scripts need.
- `.github/`: The automatic repository check.

## How to run 
```
pip install -r requirements.txt
python scripts/download_data.py
python scripts/preprocess.py
python -m jupyter nbconvert --to notebook --execute --inplace scripts/eda.ipynb
python scripts/figures.py
```

## Key findings
1. Income and earthquake impacts: In the lowest-GDP quarter of earthquakes, the median event has 9 reported deaths and about $21 million of damage; in the highest-GDP quarter, 3 reported deaths and about $178 million (2024 US$). The 95% bootstrap intervals of the two groups do not overlap for either outcome.
2. Tsunami association and losses: Within half-unit magnitude bands where both groups have at least 10 events, tsunami-associated earthquakes have the higher median in only 1 of 4 bands for deaths and 1 of 3 for damage, so the data show no consistent higher-loss pattern.
3. **Deaths and economic damage: Across 438 earthquakes with both reported deaths and damage, higher death tolls go together with higher damage only moderately (Spearman's ρ = 0.44), and individual events vary over several orders of magnitude.
4. Economic damage per reported death: Among 410 earthquakes with reported deaths, damage and GDP data, the median recorded damage per reported death is about $0.9 million in the lower-GDP half and about $20 million in the higher-GDP half, at similar median magnitudes (M6.6 and M6.5).
5. Data coverage: Deaths are blank in NOAA for 1,489 of 2,635 earthquakes and damage for 2,074, so every comparison rests on the subset of events with recorded losses.

## Hosting
The project website is prepared for hosting using GitHub Pages.

Repository: https://github.com/BILGI-IE-421/ie421-2026-2027-1-termproject-save-the-pandas

Website: https://bilgi-ie-421.github.io/ie421-2026-2027-1-termproject-save-the-pandas/
