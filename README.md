# IE 421 - Data Science for Engineers Term Project 

## One Planet Different Impacts
Earthquakes of similar magnitude can produce very different consequences. Some cause substantial loss of life, while others lead to considerable economic damage. These differences raise an important question: why do earthquake impacts vary across countries and events?

This project investigates the relationship between earthquake impacts, economic conditions, magnitude, and recorded tsunami association. We combine global earthquake records from NOAA with GDP per capita data from the World Bank and Consumer Price Index data from FRED, covering 1960–2024. The datasets are cleaned and merged at the earthquake-event level, and reported economic damage is adjusted to 2024 US dollars to improve comparability over time.

Our analysis addresses three questions. First, how is a country's GDP per capita associated with reported deaths and economic damage from significant earthquakes? Second, within the same half-unit magnitude bands, how do human and economic losses differ between earthquakes with and without a recorded tsunami association? Third, are higher reported death tolls associated with greater economic damage?

We use exploratory data analysis, statistical comparisons, and static, interactive, and map-based visualizations to communicate our findings. The results highlight differences in reported human and economic impacts while acknowledging limitations in the available records and indicators.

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
- `scripts/interactive_figure.py`: Produces the interactive plotly chart `visuals/interactive_damage_per_death.html`.
- `scripts/eda.ipynb`: Exploratory analysis notebook with the summary tables and statistics behind each figure.
- `visuals/`: Contains all static and interactive visualizations generated during the analysis, including:

   - `fig1_income_groups.png`: Compares median reported deaths and median economic damage across four groups based on GDP per capita quartiles (Q1–Q4).
   - `fig2_magnitude_tsunami_loss_relationship.png`: Explores the relationship between earthquake magnitude, tsunami association, and human and economic losses.
   - `fig3_rq3_damage_per_death.png`: Compares the distribution of economic damage per reported death between lower-income and higher-income country groups.
   - `fig4_trend_tsunami_share.png`: Shows the annual percentage of significant earthquakes (magnitude ≥ 6.5) associated with a tsunami between 1960 and 2024.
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
1. Income and earthquake impacts: Earthquakes in higher-GDP countries show fewer reported deaths but greater reported economic damage than those in lower-GDP countries.
2. Magnitude, tsunami association, and losses: At comparable earthquake magnitudes, tsunami-associated events do not consistently show higher reported human or economic losses than events without a recorded tsunami association.
3. Economic damage per reported death: In 410 earthquakes for which reported deaths, economic damage, and GDP were available, the median economic damage per reported death was approximately 22 times higher in the group of wealthier countries compared to the group of poorer countries.

## Hosting
The project website is prepared for hosting using GitHub Pages.

Repository: https://github.com/BILGI-IE-421/ie421-2026-2027-1-termproject-save-the-pandas

Website: https://bilgi-ie-421.github.io/ie421-2026-2027-1-termproject-save-the-pandas/
