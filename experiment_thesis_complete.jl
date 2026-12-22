using Random
using LinearAlgebra
using Serialization
using Statistics
using Plots
using PGFPlotsX
using LaTeXStrings

include("sbm.jl")
include("efrm.jl")
include("natural_numbers_pmfs.jl")

# IBM Design Library color-blind-safe palette (color-hex.com/color-palette/1044488)
const IBM_COLORBLIND = ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"]

function train_test_split(
    Xs::Vector,
    Ys::Vector{Int},
    rng::AbstractRNG;
    test_fraction::Float64 = 0.1,
)
    n = length(Xs)
    @assert length(Ys) == n
    @assert 0 < test_fraction < 1
    n_test = max(1, round(Int, test_fraction * n))
    n_train = n - n_test
    perm = randperm(rng, n)
    train_idx = perm[1:n_train]
    test_idx = perm[(n_train + 1):end]
    return Xs[train_idx], Ys[train_idx], Xs[test_idx], Ys[test_idx]
end

function configure_plotting!()
    if !any(occursin("amsmath", s) for s in PGFPlotsX.CUSTOM_PREAMBLE)
        push!(PGFPlotsX.CUSTOM_PREAMBLE, raw"\usepackage{amsmath}")
    end
    if !any(occursin("amssymb", s) for s in PGFPlotsX.CUSTOM_PREAMBLE)
        push!(PGFPlotsX.CUSTOM_PREAMBLE, raw"\usepackage{amssymb}")
    end
    pgfplotsx()
    default(
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        legendfontfamily = "Computer Modern",
        titlefontfamily = "Computer Modern",
        legend = :topleft,
        legendfonthalign = :left,
        legendfontsize = 13,
        guidefontsize = 15,
        tickfontsize = 13,
        linewidth = 1.5,
        dpi = 300,
    )
end

function plot_square_step!(plt, x, y; label, color)
    Plots.plot!(
        plt, collect(x), Float64.(collect(y));
        seriestype = :steppost,
        label = label,
        color = color,
        linewidth = 1.5,
    )
    return plt
end

function extend_map_to_size(v::AbstractVector, d_max::Int)
    k = length(v)
    d_max <= k && return Float64.(v[1:d_max])
    return vcat(Float64.(v), fill(Float64(v[end]), d_max - k))
end

function add_q_cutoff!(plt, k::Real)
    Plots.vline!(
        plt, [k];
        label = false,
        linestyle = :dot,
        linecolor = IBM_COLORBLIND[3],
        linewidth = 1.5,
    )
    return plt
end

function empirical_pmf(xs::AbstractVector{<:Real}, support::AbstractVector{<:Integer})
    n = length(xs)
    n == 0 && return zeros(Float64, length(support))
    counts = zeros(Float64, length(support))
    offset = first(support) - 1
    for x in xs
        j = round(Int, x) - offset
        if 1 <= j <= length(support)
            counts[j] += 1
        end
    end
    return counts ./ n
end

function summarize(xs::AbstractVector{<:Real})
    return (
        mean = mean(xs),
        median = median(xs),
        maximum = maximum(xs),
        minimum = minimum(xs),
    )
end

function print_error_summary(label::AbstractString, s)
    println(label)
    println("  mean    = ", s.mean)
    println("  median  = ", s.median)
    println("  maximum = ", s.maximum)
    println("  minimum = ", s.minimum)
end

"""
Run one seed of the thesis experiment for fixed (p, q).
"""
function run_one_seed(
    seed::Int;
    p::Float64,
    q::Float64,
    n_samples::Int,
    test_fraction::Float64,
    N::Int,
    P_N,
    ϵ::Float64,
    blocks_1,
    blocks_2,
)
    rng = MersenneTwister(seed)
    Xs = Vector{Matrix{Float64}}(undef, n_samples)
    Ys = Vector{Int}(undef, n_samples)
    for i in 1:n_samples
        G, Y = sample_D(blocks_1, blocks_2, p, q, P_N; rng = rng)
        Xs[i] = G
        Ys[i] = Y
    end

    X_train, Y_train, X_test, Y_test = train_test_split(Xs, Ys, rng; test_fraction = test_fraction)
    k = q_est(X_train, 2 * ϵ / 5)
    rho_H, tau_H, _ = erm_H(X_train, Y_train, k)
    train_err = misclassification_error(rho_H, tau_H, k, X_train, Y_train)
    test_err = misclassification_error(rho_H, tau_H, k, X_test, Y_test)

    sizes_y0 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 0]
    sizes_y1 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 1]

    return (
        seed = seed,
        k = k,
        rho_H = rho_H,
        tau_H = tau_H,
        train_err = Float64(train_err),
        test_err = Float64(test_err),
        sizes_y0 = sizes_y0,
        sizes_y1 = sizes_y1,
        d_max = maximum(sample_dimension(X) for X in Xs),
    )
end

# --- parameters (same as experiment_thesis.jl, except p and q) ---

n_samples = 2000
# n_samples = 100
test_fraction = 0.1
N = 100  # N = κ
λ = 0.01
P_N = shifted_exponential_pmf(N, λ)
ϵ = 0.1
δ = 0.01
block_separation = 2
blocks_1(n) = ceil(Int, n^(1 / 2 - δ))
blocks_2(n) = max(0, ceil(Int, n^(1 / 2 - δ)) - block_separation)

n_seeds = 30
seeds = 42:(42 + n_seeds - 1)

cases = (
    (name = "good", label = "Good conditioning", p = 0.95, q = 0.05),
    (name = "medium", label = "Medium conditioning", p = 0.9, q = 0.1),
    (name = "bad", label = "Bad conditioning", p = 0.85, q = 0.15),
)

fig_size = (400, 325)
blocks_color = IBM_COLORBLIND[4]
band_color = IBM_COLORBLIND[1]

configure_plotting!()

results_dir = joinpath(@__DIR__, "results")
mkpath(results_dir)
all_case_results = Dict{String,Any}()

t0 = time()

for case in cases
    println("="^60)
    println(case.label, "  (p = ", case.p, ", q = ", case.q, ")")
    println("="^60)

    runs = Vector{Any}(undef, n_seeds)
    for (i, seed) in enumerate(seeds)
        print("  seed ", seed, " (", i, "/", n_seeds, ") ... ")
        flush(stdout)
        t_seed = time()
        runs[i] = run_one_seed(
            seed;
            p = case.p,
            q = case.q,
            n_samples = n_samples,
            test_fraction = test_fraction,
            N = N,
            P_N = P_N,
            ϵ = ϵ,
            blocks_1 = blocks_1,
            blocks_2 = blocks_2,
        )
        println(round(time() - t_seed; digits = 1), " s  ",
            "train_err=", round(runs[i].train_err; digits = 4),
            "  test_err=", round(runs[i].test_err; digits = 4),
            "  k=", runs[i].k)
    end

    train_errs = [r.train_err for r in runs]
    test_errs = [r.test_err for r in runs]
    ks = [r.k for r in runs]
    train_summary = summarize(train_errs)
    test_summary = summarize(test_errs)

    println()
    print_error_summary("Training error:", train_summary)
    print_error_summary("Test error:", test_summary)
    println("k across seeds: mean=", mean(ks), "  min=", minimum(ks), "  max=", maximum(ks))
    println()

    # Align rho / tau on a common dimension grid
    d_max = maximum(r.d_max for r in runs)
    d = collect(1:d_max)
    rho_mat = hcat((extend_map_to_size(r.rho_H, d_max) for r in runs)...)
    tau_mat = hcat((extend_map_to_size(r.tau_H, d_max) for r in runs)...)
    rho_mean = vec(mean(rho_mat; dims = 2))
    rho_min = vec(minimum(rho_mat; dims = 2))
    rho_max = vec(maximum(rho_mat; dims = 2))
    tau_mean = vec(mean(tau_mat; dims = 2))
    tau_min = vec(minimum(tau_mat; dims = 2))
    tau_max = vec(maximum(tau_mat; dims = 2))
    k_mean = mean(ks)

    b1 = Float64.(blocks_1.(d))
    b2 = Float64.(blocks_2.(d))
    d_post = N:d_max

    # --- rho plot ---
    p_rho = Plots.plot(;
        xlabel = L"$d$",
        size = fig_size,
    )
    Plots.plot!(
        p_rho, d, rho_max;
        fillrange = rho_min,
        fillalpha = 0.25,
        fillcolor = band_color,
        linealpha = 0,
        label = false,
        extra_kwargs = Dict(:series => Dict("/pgfplots/on layer" => "background")),
    )
    plot_square_step!(p_rho, d, rho_mean; label = L"$\boldsymbol{\rho}(d)$", color = band_color)
    Plots.plot!(p_rho, d, b1; label = false, color = blocks_color, linestyle = :dot, seriestype = :steppost)
    Plots.plot!(p_rho, d, b2; label = false, color = blocks_color, linestyle = :dot, seriestype = :steppost)
    Plots.plot!(
        p_rho, d_post, b1[d_post];
        fillrange = b2[d_post],
        fillalpha = 0.1,
        fillcolor = blocks_color,
        linealpha = 0,
        label = false,
        extra_kwargs = Dict(:series => Dict("/pgfplots/on layer" => "background")),
    )
    add_q_cutoff!(p_rho, k_mean)
    rho_path = "$(case.name)_rho.pdf"
    savefig(p_rho, rho_path)

    # --- tau plot ---
    p_tau = Plots.plot(;
        xlabel = L"$d$",
        size = fig_size,
    )
    Plots.plot!(
        p_tau, d, tau_max;
        fillrange = tau_min,
        fillalpha = 0.25,
        fillcolor = band_color,
        linealpha = 0,
        label = false,
        extra_kwargs = Dict(:series => Dict("/pgfplots/on layer" => "background")),
    )
    plot_square_step!(p_tau, d, tau_mean; label = L"$\boldsymbol{\tau}(d)$", color = band_color)
    add_q_cutoff!(p_tau, k_mean)
    tau_path = "$(case.name)_tau.pdf"
    savefig(p_tau, tau_path)

    # --- empirical distribution of d_X (PMF), with pointwise min / mean / max ---
    all_sizes = vcat((r.sizes_y0 for r in runs)..., (r.sizes_y1 for r in runs)...)
    size_lo, size_hi = extrema(all_sizes)
    size_support = collect(round(Int, size_lo):round(Int, size_hi))

    pmf0 = hcat((empirical_pmf(r.sizes_y0, size_support) for r in runs)...)
    pmf1 = hcat((empirical_pmf(r.sizes_y1, size_support) for r in runs)...)
    mean0 = vec(mean(pmf0; dims = 2))
    min0 = vec(minimum(pmf0; dims = 2))
    max0 = vec(maximum(pmf0; dims = 2))
    mean1 = vec(mean(pmf1; dims = 2))
    min1 = vec(minimum(pmf1; dims = 2))
    max1 = vec(maximum(pmf1; dims = 2))

    p_sizes = Plots.plot(;
        xlabel = L"$d_X$",
        legend = :topright,
        size = fig_size,
    )
    Plots.plot!(
        p_sizes, size_support, mean0;
        ribbon = (mean0 .- min0, max0 .- mean0),
        fillalpha = 0.25,
        fillcolor = IBM_COLORBLIND[1],
        color = IBM_COLORBLIND[1],
        marker = :circle,
        markersize = 2.5,
        markerstrokewidth = 0,
        linewidth = 1.5,
        label = L"$Y = 0$",
    )
    Plots.plot!(
        p_sizes, size_support, mean1;
        ribbon = (mean1 .- min1, max1 .- mean1),
        fillalpha = 0.25,
        fillcolor = IBM_COLORBLIND[5],
        color = IBM_COLORBLIND[5],
        marker = :circle,
        markersize = 2.5,
        markerstrokewidth = 0,
        linewidth = 1.5,
        label = L"$Y = 1$",
    )
    add_q_cutoff!(p_sizes, k_mean)
    sizes_path = "$(case.name)_sizes.pdf"
    savefig(p_sizes, sizes_path)

    println("Saved ", rho_path, ", ", tau_path, ", ", sizes_path)

    all_case_results[case.name] = (
        case = case,
        seeds = collect(seeds),
        train_errs = train_errs,
        test_errs = test_errs,
        train_summary = train_summary,
        test_summary = test_summary,
        ks = ks,
        k_mean = k_mean,
        d = d,
        rho_mean = rho_mean,
        rho_min = rho_min,
        rho_max = rho_max,
        tau_mean = tau_mean,
        tau_min = tau_min,
        tau_max = tau_max,
        size_support = size_support,
        sizes_mean0 = mean0,
        sizes_min0 = min0,
        sizes_max0 = max0,
        sizes_mean1 = mean1,
        sizes_min1 = min1,
        sizes_max1 = max1,
    )
end

results_path = joinpath(results_dir, "experiment_tesis_complete_results.jls")
open(results_path, "w") do io
    serialize(
        io,
        (
            n_samples = n_samples,
            test_fraction = test_fraction,
            N = N,
            λ = λ,
            ϵ = ϵ,
            δ = δ,
            block_separation = block_separation,
            n_seeds = n_seeds,
            seeds = collect(seeds),
            cases = cases,
            results = all_case_results,
        ),
    )
end

println()
println("="^60)
println("Summary of train / test errors across ", n_seeds, " seeds")
println("="^60)
for case in cases
    r = all_case_results[case.name]
    println()
    println(case.label, "  (p = ", case.p, ", q = ", case.q, ")")
    print_error_summary("  Training error:", r.train_summary)
    print_error_summary("  Test error:", r.test_summary)
end

println()
println("Saved results to ", results_path)
println("Total time elapsed: ", round(time() - t0; digits = 1), " seconds")
