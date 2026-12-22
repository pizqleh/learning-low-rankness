using Random
using LinearAlgebra
using Serialization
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
        push!(PGFPlotsX.CUSTOM_PREAMBLE, raw"\usepackage{amsmath}")  # defines \boldsymbol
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

function add_q_cutoff!(plt, k::Int)
    Plots.vline!(
        plt, [k];
        label = false,
        linestyle = :dot,
        linecolor = IBM_COLORBLIND[3],
        linewidth = 1.5,
    )
    return plt
end



# --- experiment ---
t0 = time()
seed = 42
rng = MersenneTwister(seed)

n_samples = 2000
test_fraction = 0.1

N = 100  # N = κ
λ = 0.01
P_N = shifted_exponential_pmf(N, λ)

ϵ = 0.1
δ = 0.01
block_separation = 2
blocks_1(n) = ceil(Int, n^(1 / 2 - δ))
blocks_2(n) = max(0, ceil(Int, n^(1 / 2 - δ)) - block_separation)

p = 0.95
q = 0.05
Xs = Vector{Matrix{Float64}}(undef, n_samples)
Ys = Vector{Int}(undef, n_samples)
for i in 1:n_samples
    G, Y = sample_D(blocks_1, blocks_2, p, q, P_N; rng = rng)
    Xs[i] = G
    Ys[i] = Y
end

X_train, Y_train, X_test, Y_test = train_test_split(Xs, Ys, rng; test_fraction = test_fraction)
n_train = length(Y_train)
n_test = length(Y_test)
println("Train / test split: ", n_train, " / ", n_test, " samples")

k = q_est(X_train, 2 * ϵ / 5)
println("k = ", k, "  (q̂_{2ϵ/5} with ϵ = ", ϵ, ")")

rho_H, tau_H, _ = erm_H(X_train, Y_train, k)
train_acc_H = 1 - misclassification_error(rho_H, tau_H, k, X_train, Y_train)
test_acc_H = 1 - misclassification_error(rho_H, tau_H, k, X_test, Y_test)
println("Train accuracy (erm_H): ", train_acc_H)
println("Test accuracy (erm_H):  ", test_acc_H)
println("Time elapsed: ", time() - t0, " seconds")


# --- plots ---

configure_plotting!()

sizes_y0 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 0]
sizes_y1 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 1]
d_max = maximum(sample_dimension(X) for X in Xs)
d = collect(1:d_max)
rho_H_plot = extend_map_to_size(rho_H, d_max)
tau_H_plot = extend_map_to_size(tau_H, d_max)
b1 = Float64.(blocks_1.(d))
b2 = Float64.(blocks_2.(d))
d_post = N:d_max
blocks_color = IBM_COLORBLIND[4]
fig_size = (400, 325)

p_rho = Plots.plot(;
    xlabel = L"$d$",
    ylabel = L"$\boldsymbol{\rho}(d)$",
    size = fig_size,
)
plot_square_step!(
    p_rho, d, rho_H_plot;
    label = false,
    color = IBM_COLORBLIND[1],
)
Plots.plot!(p_rho, d, b1; label = false, color = blocks_color, linestyle = :dot, seriestype = :steppost)
Plots.plot!(p_rho, d, b2; label = false, color = blocks_color, linestyle = :dot, seriestype = :steppost)
Plots.plot!(
    p_rho,
    d_post,
    b1[d_post];
    fillrange = b2[d_post],
    fillalpha = 0.1,
    fillcolor = blocks_color,
    linealpha = 0,
    label = false,
    extra_kwargs = Dict(:series => Dict("/pgfplots/on layer" => "background")),
)
add_q_cutoff!(p_rho, k)
savefig(p_rho, "experiment_thesis_rho.pdf")

p_tau = Plots.plot(;
    xlabel = L"$d$",
    ylabel = L"$\boldsymbol{\tau}(d)$",
    size = fig_size,
)
plot_square_step!(
    p_tau, d, tau_H_plot;
    label = false,
    color = IBM_COLORBLIND[1],
)
add_q_cutoff!(p_tau, k)
savefig(p_tau, "experiment_thesis_tau.pdf")

all_sizes = vcat(sizes_y0, sizes_y1)
size_lo, size_hi = extrema(all_sizes)
size_nbins = 3 * max(1, ceil(Int, log2(length(all_sizes)) + 1))
size_bins = collect(range(size_lo, size_hi; length = size_nbins + 1))

p_sizes = Plots.histogram(
    sizes_y0;
    bins = size_bins,
    label = L"$Y = 0$",
    color = IBM_COLORBLIND[1],
    alpha = 0.55,
    xlabel = L"$d_X$",
    ylabel = L"",
    legend = :topright,
    size = fig_size,
)
Plots.histogram!(
    p_sizes, sizes_y1;
    bins = size_bins,
    label = L"$Y = 1$",
    color = IBM_COLORBLIND[5],
    alpha = 0.55,
)
add_q_cutoff!(p_sizes, k)
savefig(p_sizes, "experiment_thesis_sizes.pdf")

println("k = ", k, "  (q̂_{2 * ϵ/5} with ϵ =", ϵ, ")")
println("Saved plots to experiment_thesis_rho.pdf, experiment_thesis_tau.pdf, experiment_thesis_sizes.pdf")
