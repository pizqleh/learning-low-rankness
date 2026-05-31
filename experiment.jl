using Random
using LinearAlgebra
using Plots
using PGFPlotsX
using LaTeXStrings

include("sbm.jl")
include("efrm.jl")
include("natural_numbers_pmfs.jl")

# IBM Design Library color-blind-safe palette (color-hex.com/color-palette/1044488)
const IBM_COLORBLIND = ["#648FFF", "#785EF0", "#DC267F", "#FE6100", "#FFB000"]

function configure_plotting!()
    pgfplotsx()
    default(
        fontfamily = "Computer Modern",
        guidefontfamily = "Computer Modern",
        tickfontfamily = "Computer Modern",
        legendfontfamily = "Computer Modern",
        titlefontfamily = "Computer Modern",
        legend = :topleft,
        linewidth = 1.5,
        dpi = 300,
    )
end

const SINGULAR_VALUE_INDEX = 7

function mth_singular_value(X::AbstractMatrix, m::Int = SINGULAR_VALUE_INDEX)
    σ = svdvals(X)
    length(σ) >= m || throw(ArgumentError("matrix has fewer than $m singular values"))
    return σ[m]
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

function main(; seed::Int = 42, n_samples::Int = 10000, eps::Float64 = 0.05)
    rng = MersenneTwister(seed)

    N = 200
    p = 0.9
    q = 0.1
    P_N = shifted_exponential_pmf(N, 0.1)

    blocks_1(n) = ceil(Int, sqrt(n))
    blocks_2(n) = max(0, ceil(Int, sqrt(n)) - 7)

    Xs = Vector{Matrix{Float64}}(undef, n_samples)
    Ys = Vector{Int}(undef, n_samples)

    for i in 1:n_samples
        G, Y = sample_D(blocks_1, blocks_2, p, q, P_N; rng = rng)
        Xs[i] = G
        Ys[i] = Y
    end

    k = q_est(Xs, eps / 4)
    rho_H, tau_H, _ = erm_H(Xs, Ys, k)
    rho_up, tau_up, _ = erm_H_up(Xs, Ys, k)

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
    )
end

if abspath(PROGRAM_FILE) == @__FILE__
    results = main()
    configure_plotting!()

    N = results.N
    k = results.k
    blocks_1 = results.blocks_1
    blocks_2 = results.blocks_2
    rho_H = results.rho_H
    tau_H = results.tau_H
    rho_up = results.rho_up
    tau_up = results.tau_up
    Xs = results.Xs
    Ys = results.Ys
    m_singular_value_y0 = [mth_singular_value(X) for (X, y) in zip(Xs, Ys) if y == 0]
    m_singular_value_y1 = [mth_singular_value(X) for (X, y) in zip(Xs, Ys) if y == 1]
    sizes_y0 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 0]
    sizes_y1 = [sample_dimension(X) for (X, y) in zip(Xs, Ys) if y == 1]
    s = collect(1:k)
    b1 = Float64.(blocks_1.(s))
    b2 = Float64.(blocks_2.(s))
    s_post = N:k
    blocks_color = IBM_COLORBLIND[3]

    err_H = misclassification_error(rho_H, tau_H, k, Xs, Ys)
    err_up = misclassification_error(rho_up, tau_up, k, Xs, Ys)
    println("Misclassification error (erm_H):    ", err_H)
    println("Misclassification error (erm_H_up): ", err_up)

    p1 = Plots.plot(
        s_post,
        b1[s_post];
        fillrange = b2[s_post],
        fillalpha = 0.1,
        fillcolor = blocks_color,
        linealpha = 0,
        label = "Target region",
        xlabel = L"$s$",
        ylabel = L"$\rho(s)$",
        title = L"Rank map $\rho$",
    )
    plot_square_step!(
        p1,
        s,
        rho_H;
        label = L"\texttt{erm\_H}",
        color = IBM_COLORBLIND[1],
    )
    plot_square_step!(
        p1,
        s,
        rho_up;
        label = L"\texttt{erm\_H\_up}",
        color = IBM_COLORBLIND[2],
    )
    Plots.plot!(
        p1,
        s,
        b1;
        label = L"\texttt{blocks\_1}",
        color = blocks_color,
        linestyle = :dot,
        seriestype = :steppost,
    )
    Plots.plot!(
        p1,
        s,
        b2;
        label = L"\texttt{blocks\_2}",
        color = blocks_color,
        linestyle = :dash,
        seriestype = :steppost,
    )

    p2 = Plots.plot(;
        xlabel = L"$s$",
        ylabel = L"$\tau(s)$",
        title = L"Threshold map $\tau$",
    )
    plot_square_step!(
        p2,
        s,
        tau_H;
        label = L"\texttt{erm\_H}",
        color = IBM_COLORBLIND[1],
    )
    plot_square_step!(
        p2,
        s,
        tau_up;
        label = L"\texttt{erm\_H\_up}",
        color = IBM_COLORBLIND[2],
    )

    all_m_singular_value = vcat(m_singular_value_y0, m_singular_value_y1)
    m_singular_value_lo, m_singular_value_hi = extrema(all_m_singular_value)
    nbins = 3 * max(1, ceil(Int, log2(length(all_m_singular_value)) + 1))
    m_singular_value_bins = collect(range(m_singular_value_lo, m_singular_value_hi; length = nbins + 1))

    p3 = Plots.histogram(
        m_singular_value_y0;
        bins = m_singular_value_bins,
        label = false,
        color = IBM_COLORBLIND[1],
        alpha = 0.85,
        xlabel = L"$\sigma_7(X)$",
        ylabel = L"count",
        title = L"$\sigma_7$, $Y = 0$",
    )

    p4 = Plots.histogram(
        m_singular_value_y1;
        bins = m_singular_value_bins,
        label = false,
        color = IBM_COLORBLIND[2],
        alpha = 0.85,
        xlabel = L"$\sigma_7(X)$",
        ylabel = L"count",
        title = L"$\sigma_7$, $Y = 1$",
    )

    all_sizes = vcat(sizes_y0, sizes_y1)
    size_lo, size_hi = extrema(all_sizes)
    size_nbins = 3 * max(1, ceil(Int, log2(length(all_sizes)) + 1))
    size_bins = collect(range(size_lo, size_hi; length = size_nbins + 1))

    p5 = Plots.histogram(
        sizes_y0;
        bins = size_bins,
        label = false,
        color = IBM_COLORBLIND[1],
        alpha = 0.85,
        xlabel = L"$n$",
        ylabel = L"count",
        title = L"$n$, $Y = 0$",
    )

    p6 = Plots.histogram(
        sizes_y1;
        bins = size_bins,
        label = false,
        color = IBM_COLORBLIND[2],
        alpha = 0.85,
        xlabel = L"$n$",
        ylabel = L"count",
        title = L"$n$, $Y = 1$",
    )

    plt = Plots.plot(p1, p2, p3, p4, p5, p6; layout = (3, 2), size = (800, 950))
    savefig(plt, "experiment_rho_tau.pdf")
    try
        display(plt)
    catch
    end

    println("k = ", k, "  (q̂_{eps/4} with eps = 0.05)")
    println("Saved plot to experiment_rho_tau.pdf")
end
