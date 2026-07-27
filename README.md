# Breast-Cancer-Survival-Analysis
I aim to predict breast cancer survival in years by using breast cancer patient data from the Netherlands Cancer Institute(NKI). The predictor works by identifying various physiological features and their relation to patient survival. I made various models including k-nearest neighbors, random forest, PCA, and multiple regression to better predict survival. My goal is to make models that allow cancer patients to predict their survival in years given their personal input values such as age, grade, and protein expression. The multiple regression is the best model I made for predicting survival given the all the protein expression levels. Regardless, all the models should not be used to actually predict survival as they all represent bad or very weak relationship between the x-variables and y-variable. 

## Gedaref dengue analysis

The repository also contains a self-contained Bayesian human-vector dengue model
for the 2023 Gedaref daily surveillance series. The script embeds the source
observations, preserves absent calendar dates as missing by default, fits the
ODE model with Turing, and writes posterior summaries and diagnostic plots.

```julia
include("gedaref_dengue_analysis.jl")
run_gedaref_analysis()
```

The analysis requires Julia packages `Turing`, `Distributions`,
`DifferentialEquations`, `SciMLBase`, `MCMCChains`, `StatsPlots`, `StatsBase`,
`DataFrames`, and `CSV`. Sampling is computationally intensive; use smaller
`n_adapt`, `n_samples`, and `n_chains` values for a smoke run.
