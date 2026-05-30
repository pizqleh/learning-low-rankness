using Random
using Plots
using PGFPlotsX
using LaTeXStrings

include("sbm.jl")
include("efrm.jl")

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

"""
    harmonic_pmf(N::Int; n_max::Int=N + 500)

Build a `DiscretePMF` with support `{N, …, n_max}` and
``P_N(n) \\propto 1/(n - N + 1)``, renormalized on the finite support.
"""
function harmonic_pmf(N::Int; n_max::Int = N + 500)
    support = collect(N:n_max)
    raw = [1.0 / (n - N + 1) for n in support]
    probs = raw ./ sum(raw)
    return DiscretePMF(support, probs)
end

function main(; seed::Int = 42, n_samples::Int = 100, eps::Float64 = 0.05)
    rng = MersenneTwister(seed)

    N = 100
    p = 0.9
    q = 0.1
    P_N = harmonic_pmf(N)

    blocks_1(n) = ceil(Int, sqrt(n))
    blocks_2(n) = ceil(Int, sqrt(n)) - 5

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
    s = collect(1:k)
    b1 = Float64.(blocks_1.(s))
    b2 = Float64.(blocks_2.(s))
    s_post = N:k
    blocks_color = IBM_COLORBLIND[3]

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
    Plots.plot!(
        p1,
        s,
        Float64.(rho_H);
        label = L"\texttt{erm\_H}",
        color = IBM_COLORBLIND[1],
    )
    Plots.plot!(
        p1,
        s,
        Float64.(rho_up);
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
    )
    Plots.plot!(
        p1,
        s,
        b2;
        label = L"\texttt{blocks\_2}",
        color = blocks_color,
        linestyle = :dash,
    )

    p2 = Plots.plot(
        s,
        tau_H;
        label = L"\texttt{erm\_H}",
        color = IBM_COLORBLIND[1],
        xlabel = L"$s$",
        ylabel = L"$\tau(s)$",
        title = L"Threshold map $\tau$",
    )
    Plots.plot!(
        p2,
        s,
        tau_up;
        label = L"\texttt{erm\_H\_up}",
        color = IBM_COLORBLIND[2],
    )

    plt = Plots.plot(p1, p2; layout = (2, 1), size = (700, 600))
    savefig(plt, "experiment_rho_tau.pdf")
    try
        display(plt)
    catch
    end

    println("k = ", k, "  (q̂_{eps/4} with eps = 0.05)")
    println("Saved plot to experiment_rho_tau.pdf")
end
