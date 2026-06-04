using Random
using LinearAlgebra
using Serialization
using Plots
using PGFPlotsX
using LaTeXStrings

include("sbm.jl")
include("efrm.jl")
include("natural_numbers_pmfs.jl")


function main(; seed::Int = 42, n_samples::Int = 10000, eps::Float64 = 0.05)
    t0 = time()
    rng = MersenneTwister(seed)

    N = 200
    p = 0.9
    q = 0.1
    P_N = shifted_exponential_pmf(N, 0.01)

    blocks_1(n) = ceil(Int, sqrt(n))
    blocks_2(n) = max(0, ceil(Int, sqrt(n)) - 5)

    Xs = Vector{Matrix{Float64}}(undef, n_samples)
    Ys = Vector{Int}(undef, n_samples)

    for i in 1:n_samples
        G, Y = sample_D(blocks_1, blocks_2, p, q, P_N; rng = rng)
        Xs[i] = G
        Ys[i] = Y
    end

    k = q_est(Xs, eps / 4)
    println("k = ", k)
    rho_H, tau_H, _ = erm_H(Xs, Ys, k)
    rho_up, tau_up, _ = erm_H_up(Xs, Ys, k)
    rho_const, tau_const, _ = erm_H_constant_tau(Xs, Ys, k)

    println("Time elapsed (main): ", time() - t0, " s")

    results_dir = joinpath(@__DIR__, "results")
    mkpath(results_dir)
    results_path = joinpath(results_dir, "experiment_results.jls")
    open(results_path, "w") do io
        serialize(
            io,
            (
                n_samples = n_samples,
                eps = eps,
                N = N,
                k = k,
                blocks_1 = blocks_1,
                blocks_2 = blocks_2,
                rho_H = rho_H,
                tau_H = tau_H,
                rho_up = rho_up,
                tau_up = tau_up,
                rho_const = rho_const,
                tau_const = tau_const,
            ),
        )
    end
    println("Saved results to ", results_path)

    return (
        Xs = Xs,
        Ys = Ys,
        N = N,
        k = k,
        blocks_1 = blocks_1,
        blocks_2 = blocks_2,
        rho_H = rho_H,
        tau_H = tau_H,
        rho_up = rho_up,
        tau_up = tau_up,
        rho_const = rho_const,
        tau_const = tau_const,
    )
end

# IBM Design Library color-blind-safe palette (color-hex.com/color-palette/1044488)
const IBM_COLORBLIND = ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"]

function configure_plotting!()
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

function plot_square_step!(plt, x, y; label, color, markersize::Real = 1.8)
    x = collect(x)
    y = Float64.(collect(y))
    Plots.plot!(
        plt,
        x,
        y;
        seriestype = :steppost,
        label = label,
        color = color,
        linewidth = 1.5,
    )
    # Plots.scatter!(
    #     plt,
    #     x,
    #     y;
    #     label = false,
    #     color = color,
    #     marker = :circle,
    #     markersize = markersize,
    #     markerstrokewidth = 0,
    #     markerstrokecolor = color,
    # )
    return plt
end

function extend_map_to_size(v::AbstractVector, s_max::Int)
    k = length(v)
    s_max <= k && return Float64.(v[1:s_max])
    return vcat(Float64.(v), fill(Float64(v[end]), s_max - k))
end

function add_q_cutoff!(plt, k::Int)
    Plots.vline!(
        plt,
        [k];
        label = false,
        linestyle = :dot,
        linecolor = IBM_COLORBLIND[3],
        linewidth = 1.5,
    )
    return plt
end

const SINGULAR_VALUE_INDEX = 13

function mth_singular_value(X::AbstractMatrix, m::Int = SINGULAR_VALUE_INDEX)
    σ = svdvals(X)
    length(σ) >= m || throw(ArgumentError("matrix has fewer than $m singular values"))
    return σ[m]
end

if abspath(PROGRAM_FILE) == @__FILE__
    results = main()
    t_setup = time()
    configure_plotting!()

    N = results.N
    k = results.k
    blocks_1 = results.blocks_1
    blocks_2 = results.blocks_2
    rho_H = results.rho_H
    tau_H = results.tau_H
    rho_up = results.rho_up
    tau_up = results.tau_up
    rho_const = results.rho_const
    tau_const = results.tau_const
    Xs = results.Xs
    Ys = results.Ys
    m_singular_value_y0 = [mth_singular_value(X) for (X, y) in zip(Xs, Ys) if y == 0]
    m_singular_value_y1 = [mth_singular_value(X) for (X, y) in zip(Xs, Ys) if y == 1]
    sizes_y0 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 0]
    sizes_y1 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 1]
    s_max = maximum(sample_dimension(X) for X in Xs)
    s = collect(1:s_max)
    rho_H_plot = extend_map_to_size(rho_H, s_max)
    tau_H_plot = extend_map_to_size(tau_H, s_max)
    rho_up_plot = extend_map_to_size(rho_up, s_max)
    tau_up_plot = extend_map_to_size(tau_up, s_max)
    rho_const_plot = extend_map_to_size(rho_const, s_max)
    tau_const_plot = tau_const .* sqrt.(Float64.(s))
    b1 = Float64.(blocks_1.(s))
    b2 = Float64.(blocks_2.(s))
    s_post = N:s_max
    blocks_color = IBM_COLORBLIND[4]

    const_tau_error_fn = X -> best_approximation_error(X; normalized = true)
    tau_const_vec = fill(Float64(tau_const), k)
    err_H = misclassification_error(rho_H, tau_H, k, Xs, Ys)
    err_up = misclassification_error(rho_up, tau_up, k, Xs, Ys)
    err_const = misclassification_error(
        rho_const,
        tau_const_vec,
        k,
        Xs,
        Ys;
        error_function = const_tau_error_fn,
    )
    println("Misclassification error (erm_H):              ", err_H)
    println("Misclassification error (erm_H_up):           ", err_up)
    println("Misclassification error (erm_H_constant_tau): ", err_const)
    println("Time elapsed (setup through misclassification): ", time() - t_setup, " s")

    t_plots = time()
    p1 = Plots.plot(;
        xlabel = L"$s$",
        ylabel = L"$\mathbf{\rho}(s)$",
        # title = L"Rank map $\rho$",
    )
    plot_square_step!(
        p1,
        s,
        rho_H_plot;
        label = L"$\mathbf{\rho}\textrm{-EfRM for } \mathcal{H}$",
        color = IBM_COLORBLIND[1],
    )
    plot_square_step!(
        p1,
        s,
        rho_up_plot;
        label = L"$\mathbf{\rho}\textrm{-EfRM for } \mathcal{H}^{\uparrow}$",
        color = IBM_COLORBLIND[2],
    )
    plot_square_step!(
        p1,
        s,
        rho_const_plot;
        label = L"$\mathbf{\rho}\textrm{-EfRM for } \mathcal{H}^{-}$",
        color = IBM_COLORBLIND[5],
    )
    Plots.plot!(
        p1,
        s,
        b1;
        #label = L"$\textrm{Rank}(\mathbb{E}[X\mid Y=0])$",
        label = false,
        color = blocks_color,
        linestyle = :dot,
        seriestype = :steppost,
    )
    Plots.plot!(
        p1,
        s,
        b2;
        # label = L"$\textrm{Rank}(\mathbb{E}[X\mid Y = 1])$",
        label = false,
        color = blocks_color,
        linestyle = :dot,
        seriestype = :steppost,
    )
    Plots.plot!(
        p1,
        s_post,
        b1[s_post];
        fillrange = b2[s_post],
        fillalpha = 0.1,
        fillcolor = blocks_color,
        linealpha = 0,
        label = false,
        extra_kwargs = Dict(:series => Dict("/pgfplots/on layer" => "background")),
    )
    add_q_cutoff!(p1, k)

    p2 = Plots.plot(;
        xlabel = L"$s$",
        ylabel = L"$\mathbf{\tau}(s)$",
        # title = L"Threshold map $\tau$",
    )
    plot_square_step!(
        p2,
        s,
        tau_H_plot;
        label = L"$\mathbf{\tau}\textrm{-EfRM for } \mathcal{H}$",
        color = IBM_COLORBLIND[1],
    )
    plot_square_step!(
        p2,
        s,
        tau_up_plot;
        label = L"$\mathbf{\tau}\textrm{-EfRM for } \mathcal{H}^{\uparrow}$",
        color = IBM_COLORBLIND[2],
    )
    plot_square_step!(
        p2,
        s,
        tau_const_plot;
        label = L"$\mathbf{\tau}\textrm{-EfRM for } \mathcal{H}^{-}$",
        color = IBM_COLORBLIND[5],
    )
    add_q_cutoff!(p2, k)

    all_m_singular_value = vcat(m_singular_value_y0, m_singular_value_y1)
    m_singular_value_lo, m_singular_value_hi = extrema(all_m_singular_value)
    nbins = 3 * max(1, ceil(Int, log2(length(all_m_singular_value)) + 1))
    m_singular_value_bins = collect(range(m_singular_value_lo, m_singular_value_hi; length = nbins + 1))

    p3 = Plots.histogram(
        m_singular_value_y0;
        bins = m_singular_value_bins,
        label = L"$Y = 0$",
        color = IBM_COLORBLIND[1],
        alpha = 0.55,
        xlabel = L"$\sigma_{13}(X)$",
        ylabel = L"",
        # title = L"$\sigma_{13}$",
        legend = :topright,
    )
    Plots.histogram!(
        p3,
        m_singular_value_y1;
        bins = m_singular_value_bins,
        label = L"$Y = 1$",
        color = IBM_COLORBLIND[5],
        alpha = 0.55,
    )

    all_sizes = vcat(sizes_y0, sizes_y1)
    size_lo, size_hi = extrema(all_sizes)
    size_nbins = 3 * max(1, ceil(Int, log2(length(all_sizes)) + 1))
    size_bins = collect(range(size_lo, size_hi; length = size_nbins + 1))

    p4 = Plots.histogram(
        sizes_y0;
        bins = size_bins,
        label = L"$Y = 0$",
        color = IBM_COLORBLIND[1],
        alpha = 0.55,
        xlabel = L"$d_X$",
        ylabel = L"",
        # title = L"$n$",
        legend = :topright,
    )
    Plots.histogram!(
        p4,
        sizes_y1;
        bins = size_bins,
        label = L"$Y = 1$",
        color = IBM_COLORBLIND[5],
        alpha = 0.55,
    )
    add_q_cutoff!(p4, k)

    plt = Plots.plot(p1, p2, p3, p4; layout = (2, 2), size = (800, 650))
    savefig(plt, "experiment_rho_tau.pdf")
    try
        display(plt)
    catch
    end

    println("k = ", k, "  (q̂_{eps/4} with eps = 0.05)")
    println("Saved plot to experiment_rho_tau.pdf")
    println("Time elapsed (plotting): ", time() - t_plots, " s")
end
