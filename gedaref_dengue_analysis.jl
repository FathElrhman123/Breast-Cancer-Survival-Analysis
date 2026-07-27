"""Bayesian SEI_d I_u R / SEI dengue model for daily Gedaref surveillance."""

using Turing
using Distributions
using DifferentialEquations
using SciMLBase
using MCMCChains
using StatsPlots
using StatsBase: sample
using DataFrames
using CSV
using Dates
using Random
using Statistics
using Serialization

Random.seed!(20260727)
Turing.setprogress!(true)

const DAYS_PER_YEAR = 365.0
rate_from_days(days::Real) = 1 / Float64(days)

Base.@kwdef struct FixedParams
    Nh::Float64 = 340_000.0
    mosquito_human_ratio::Float64 = 3.5
    μh::Float64 = rate_from_days(65 * DAYS_PER_YEAR)
    μv::Float64 = rate_from_days(10)
    σ::Float64 = rate_from_days(5.5)
    κ::Float64 = rate_from_days(10)
    θ::Float64 = 1.0
    u1::Float64 = 0.0
    u2::Float64 = 0.0
    cv::Float64 = 0.0
    exposed_vector_ratio::Float64 = 1.0
end

const GEDAREF_OBSERVED_DATES = Date.(split("""
2023-07-30 2023-07-31 2023-08-03 2023-08-04 2023-08-06 2023-08-07 2023-08-08 2023-08-09 2023-08-10 2023-08-13 2023-08-15 2023-08-16 2023-08-17 2023-08-18 2023-08-19 2023-08-20 2023-08-21 2023-08-22 2023-08-23 2023-08-24 2023-08-25 2023-08-28 2023-08-29 2023-08-30 2023-08-31 2023-09-01 2023-09-02 2023-09-04 2023-09-05 2023-09-06 2023-09-07 2023-09-08 2023-09-09 2023-09-10 2023-09-12 2023-09-13 2023-09-14 2023-09-15 2023-09-16 2023-09-17 2023-09-18 2023-09-19 2023-09-20 2023-09-22 2023-09-23 2023-09-24 2023-09-25 2023-09-26 2023-09-27 2023-09-28 2023-09-29 2023-09-30 2023-10-01 2023-10-02 2023-10-03 2023-10-04 2023-10-05 2023-10-06 2023-10-07 2023-10-08 2023-10-09 2023-10-10 2023-10-11 2023-10-12 2023-10-13 2023-10-14 2023-10-15 2023-10-16 2023-10-17 2023-10-18 2023-10-19 2023-10-20 2023-10-21 2023-10-22 2023-10-23 2023-10-24 2023-10-25 2023-10-26 2023-10-27 2023-10-28 2023-10-29 2023-10-30 2023-10-31 2023-11-01
"""))

const GEDAREF_OBSERVED_CASES = parse.(Int, split("""
1 1 2 1 3 3 1 3 2 3 1 2 3 1 3 5 2 2 5 2 2 15 42 19 1 4 41 28 4 54 98 4 75 19 17 21 51 40 34 47 31 46 47 63 65 38 54 44 32 40 45 38 96 75 58 58 72 58 74 86 79 68 43 48 37 31 70 49 35 31 25 27 37 54 27 28 44 33 36 13 1 28 14 6
"""))

length(GEDAREF_OBSERVED_DATES) == length(GEDAREF_OBSERVED_CASES) ||
    error("Embedded dates and case counts have different lengths")

struct DailyCaseData
    dates::Vector{Date}
    cases::Vector{Union{Missing,Int}}
    observed::BitVector
end

function complete_daily_data(dates, cases; missing_day=:missing, cleaned_output=nothing)
    missing_day in (:missing, :zero) || error("missing_day must be :missing or :zero")
    isempty(dates) && error("No observations were supplied")
    any(x -> x < 0, cases) && error("Daily case counts must be nonnegative")

    daily = combine(groupby(DataFrame(Date=dates, Cases=cases), :Date),
                    :Cases => sum => :Cases)
    sort!(daily, :Date)
    calendar = collect(first(daily.Date):Day(1):last(daily.Date))
    lookup = Dict(row.Date => Int(row.Cases) for row in eachrow(daily))
    values = Vector{Union{Missing,Int}}(undef, length(calendar))
    observed = falses(length(calendar))
    for (i, date) in pairs(calendar)
        if haskey(lookup, date)
            values[i] = lookup[date]
            observed[i] = true
        elseif missing_day === :zero
            values[i] = 0
            observed[i] = true
        else
            values[i] = missing
        end
    end
    data = DailyCaseData(calendar, values, observed)
    cleaned_output === nothing || write_daily_data(cleaned_output, data)
    return data
end

function write_daily_data(path, data)
    mkpath(dirname(abspath(path)))
    CSV.write(path, DataFrame(Date=data.dates, Cases=data.cases, Observed=data.observed))
end

embedded_gedaref_data(; kwargs...) =
    complete_daily_data(GEDAREF_OBSERVED_DATES, GEDAREF_OBSERVED_CASES; kwargs...)

function load_daily_cases(path; date_col=:Date, cases_col=:Cases,
                          dateformat=dateformat"m/d/y", kwargs...)
    raw = CSV.read(path, DataFrame)
    date_col in propertynames(raw) || error("Missing date column: $date_col")
    cases_col in propertynames(raw) || error("Missing cases column: $cases_col")
    dates, cases = Date[], Int[]
    for row in eachrow(raw)
        ismissing(row[date_col]) && error("A source row has a missing date")
        ismissing(row[cases_col]) && error("A source row has a missing case count")
        push!(dates, row[date_col] isa Date ? row[date_col] :
                     Date(strip(String(row[date_col])), dateformat))
        push!(cases, Int(row[cases_col]))
    end
    return complete_daily_data(dates, cases; kwargs...)
end

function observed_cases(y)
    indices = findall(!ismissing, y)
    return indices, Int[y[i] for i in indices]
end

function first_observed_case(y)
    index = findfirst(!ismissing, y)
    index === nothing && error("No observed daily case count is available")
    return Int(y[index])
end

function dengue_ode!(du, u, p, _t)
    Sh, Eh, Id, Iu, Rh, Sv, Ev, Iv, _Cd, _Cu = u
    βh, βv, q, γ, fixed = p
    Nv = fixed.mosquito_human_ratio * fixed.Nh
    bite = 1 - fixed.u1
    μvc = fixed.μv + fixed.cv * fixed.u2
    λh = βh * bite * Iv / fixed.Nh
    λv = βv * bite * (Id + fixed.θ * Iu) / fixed.Nh
    du[1] = fixed.μh * fixed.Nh - λh * Sh - fixed.μh * Sh
    du[2] = λh * Sh - (fixed.σ + fixed.μh) * Eh
    du[3] = q * fixed.σ * Eh - (γ + fixed.μh) * Id
    du[4] = (1 - q) * fixed.σ * Eh - (γ + fixed.μh) * Iu
    du[5] = γ * (Id + Iu) - fixed.μh * Rh
    du[6] = μvc * Nv - λv * Sv - μvc * Sv
    du[7] = λv * Sv - (fixed.κ + μvc) * Ev
    du[8] = fixed.κ * Ev - μvc * Iv
    du[9] = q * fixed.σ * Eh
    du[10] = (1 - q) * fixed.σ * Eh
end

function build_initial_state(y1, kE, kU, piIv, fixed)
    Nv = fixed.mosquito_human_ratio * fixed.Nh
    Id = max(Float64(y1), 1.0)
    Eh, Iu, Iv = kE * Id, kU * Id, piIv * Nv
    Ev = fixed.exposed_vector_ratio * Iv
    return [fixed.Nh - Eh - Id - Iu, Eh, Id, Iu, 0.0,
            Nv - Ev - Iv, Ev, Iv, 0.0, 0.0]
end

function negbin_mean_dispersion(mu, phi)
    # Preserve automatic-differentiation number types used by NUTS.
    μ, ϕ = max(mu, oftype(mu, 1e-9)), max(phi, oftype(phi, 1e-9))
    return NegativeBinomial(ϕ, ϕ / (ϕ + μ))
end

@model function fit_dengue(y, fixed)
    n = length(y)
    n > 2 || error("At least three calendar days are required")
    count(!ismissing, y) > 2 || error("At least three observed counts are required")
    βh ~ LogNormal(log(0.20), 0.75)
    βv ~ LogNormal(log(0.20), 0.75)
    q ~ Beta(2, 5)
    Dinf ~ truncated(LogNormal(log(5), 0.25), 2, 10)
    phi ~ Exponential(0.10)
    kE ~ truncated(LogNormal(log(2), 0.75), 0.05, 30)
    kU ~ truncated(LogNormal(log(2), 0.90), 0.05, 100)
    piIv ~ truncated(LogNormal(log(1e-4), 1), 1e-8, 1e-2)
    u0 = build_initial_state(first_observed_case(y), kE, kU, piIv, fixed)
    if any(!isfinite, u0) || minimum(u0[1:8]) < 0
        Turing.@addlogprob! -Inf
        return
    end
    prob = ODEProblem(dengue_ode!, u0, (0.0, Float64(n)),
                      (βh, βv, q, inv(Dinf), fixed))
    sol = solve(prob, Tsit5(); saveat=0.0:1.0:n, abstol=1e-8,
                reltol=1e-6, maxiters=1_000_000)
    if !SciMLBase.successful_retcode(sol.retcode) || length(sol.t) != n + 1
        Turing.@addlogprob! -Inf
        return
    end
    expected = diff(Array(sol)[9, :])
    if any(x -> !isfinite(x) || x < 0, expected)
        Turing.@addlogprob! -Inf
        return
    end
    indices, values = observed_cases(y)
    for (index, value) in zip(indices, values)
        value ~ negbin_mean_dispersion(expected[index], phi)
    end
end

function simulate_model(y, fixed; βh, βv, q, Dinf, kE, kU, piIv)
    n = length(y)
    u0 = build_initial_state(first_observed_case(y), kE, kU, piIv, fixed)
    minimum(u0[1:8]) >= 0 || error("Invalid initial conditions")
    prob = ODEProblem(dengue_ode!, u0, (0.0, Float64(n)),
                      (βh, βv, q, inv(Dinf), fixed))
    sol = solve(prob, Tsit5(); saveat=0.0:1.0:n, abstol=1e-8, reltol=1e-6)
    SciMLBase.successful_retcode(sol.retcode) || error("ODE solver failed")
    return sol
end

function compute_R0(βh, βv, q, γ, fixed)
    μvc = fixed.μv + fixed.cv * fixed.u2
    numerator = βh * βv * fixed.mosquito_human_ratio * (1 - fixed.u1)^2 *
                fixed.σ * fixed.κ * (q + fixed.θ * (1 - q))
    denominator = (fixed.σ + fixed.μh) * (γ + fixed.μh) *
                  (fixed.κ + μvc) * μvc
    return sqrt(max(numerator / denominator, 0))
end

function posterior_parameter_table(chain)
    df = DataFrame(chain)
    return DataFrame([(; parameter=String(par), median=quantile(df[!, par], 0.5),
                        lower_95=quantile(df[!, par], 0.025),
                        upper_95=quantile(df[!, par], 0.975),
                        mean=mean(df[!, par]), sd=std(df[!, par]))
                      for par in (:βh, :βv, :q, :Dinf, :phi, :kE, :kU, :piIv)])
end

function posterior_R0(chain, fixed)
    df = DataFrame(chain)
    return [compute_R0(row.βh, row.βv, row.q, inv(row.Dinf), fixed)
            for row in eachrow(df)]
end

function posterior_predictive_means(chain, y, fixed; ndraws=500)
    df, n = DataFrame(chain), length(y)
    rows = sample(1:nrow(df), min(ndraws, nrow(df)); replace=false)
    detected, undetected = fill(NaN, length(rows), n), fill(NaN, length(rows), n)
    for (j, i) in pairs(rows)
        try
            row = df[i, :]
            solution = simulate_model(y, fixed; βh=row.βh, βv=row.βv, q=row.q,
                Dinf=row.Dinf, kE=row.kE, kU=row.kU, piIv=row.piIv)
            detected[j, :] .= diff(Array(solution)[9, :])
            undetected[j, :] .= diff(Array(solution)[10, :])
        catch error
            @warn "Posterior predictive draw failed" exception=(error, catch_backtrace())
        end
    end
    column_quantile(matrix, probability) =
        [quantile(filter(isfinite, matrix[:, j]), probability) for j in axes(matrix, 2)]
    return (; detected_median=column_quantile(detected, 0.5),
            detected_lower=column_quantile(detected, 0.025),
            detected_upper=column_quantile(detected, 0.975),
            undetected_median=column_quantile(undetected, 0.5),
            undetected_lower=column_quantile(undetected, 0.025),
            undetected_upper=column_quantile(undetected, 0.975))
end

function run_analysis(data; fixed=FixedParams(), n_adapt=1_000, n_samples=2_000,
                      n_chains=4, output_dir="results")
    mkpath(output_dir)
    write_daily_data(joinpath(output_dir, "analysis_daily_series.csv"), data)
    chain = sample(fit_dengue(data.cases, fixed), NUTS(n_adapt, 0.85),
                   MCMCThreads(), n_samples, n_chains; discard_adapt=true)
    serialize(joinpath(output_dir, "dengue_chain.jls"), chain)
    summary = posterior_parameter_table(chain)
    r0 = posterior_R0(chain, fixed)
    CSV.write(joinpath(output_dir, "posterior_parameter_summary.csv"), summary)
    CSV.write(joinpath(output_dir, "posterior_R0.csv"), DataFrame(R0=r0))
    savefig(plot(chain), joinpath(output_dir, "mcmc_trace_density.png"))
    predictive = posterior_predictive_means(chain, data.cases, fixed)
    indices, values = observed_cases(data.cases)
    fit = scatter(data.dates[indices], values; label="Observed daily cases",
                  xlabel="Date", ylabel="New detected cases", xrotation=45)
    plot!(fit, data.dates, predictive.detected_median;
          ribbon=(predictive.detected_median .- predictive.detected_lower,
                  predictive.detected_upper .- predictive.detected_median),
          label="Posterior median (95% CrI)")
    savefig(fit, joinpath(output_dir, "posterior_predictive_detected.png"))
    return chain, summary, r0, predictive
end

function run_gedaref_analysis(; missing_day=:missing, output_dir="results_gedaref",
                              fixed=FixedParams(), kwargs...)
    data = embedded_gedaref_data(; missing_day,
        cleaned_output=joinpath(output_dir, "cleaned_daily_cases.csv"))
    return run_analysis(data; fixed, output_dir, kwargs...)
end

function run_gedaref_analysis_from_csv(path; missing_day=:missing,
        output_dir="results_gedaref_csv", fixed=FixedParams(), kwargs...)
    data = load_daily_cases(path; missing_day,
        cleaned_output=joinpath(output_dir, "cleaned_daily_cases.csv"))
    return run_analysis(data; fixed, output_dir, kwargs...)
end
