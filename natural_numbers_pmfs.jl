function _log_factorial(k::Integer)
    k < 0 && return -Inf
    k < 2 && return 0.0
    s = 0.0
    for i in 2:k
        s += log(i)
    end
    return s
end

"""
    harmonic_pmf(N::Int; n_max::Int=N + 500)

Build a finite `DiscretePMF` for a harmonic law on graph sizes.

On ``\\{N, \\ldots, n_{\\max}\\}`` assign unnormalized mass
``P_N(n) \\propto 1/(n - N + 1)``, then renormalize so the probabilities
sum to one. Sizes below `N` have probability zero; with
[`sample_D`](@ref), this sets ``N = \\min(\\mathrm{support}(P_N))``.

# Arguments
- `N::Int`: minimum graph size (smallest value in the support).
- `n_max::Int`: largest size in the truncated support (default `N + 500`).

# Returns
A [`DiscretePMF`](@ref) with support `N:n_max`.

See also: [`poisson_pmf`](@ref), [`shifted_exponential_pmf`](@ref), [`sample_D`](@ref).
"""
function harmonic_pmf(N::Int; n_max::Int = N + 500)
    support = collect(N:n_max)
    raw = [1.0 / (n - N + 1) for n in support]
    probs = raw ./ sum(raw)
    return DiscretePMF(support, probs)
end


"""
    poisson_pmf(N::Int, λ::Real; n_max::Int=N + 500)

Build a finite `DiscretePMF` for a shifted Poisson law on graph sizes.

The ideal law on ``\\NN`` is
``\\mathbb{P}_N(n; \\lambda) =
\\frac{\\lambda^{n-N} e^{-\\lambda}}{(n-N)!}\\mathbf{1}_{n \\geq N}``,
i.e. ``n - N \\sim \\mathrm{Poisson}(\\lambda)``. Restrict to
``\\{N, \\ldots, n_{\\max}\\}``, evaluate the formula in log space, and
renormalize so the probabilities sum to one.

# Arguments
- `N::Int`: shift (minimum graph size; smallest value in the support).
- `λ::Real`: Poisson rate parameter (`λ > 0`).
- `n_max::Int`: largest size in the truncated support (default `N + 500`).

# Returns
A [`DiscretePMF`](@ref) with support `N:n_max`.

See also: [`harmonic_pmf`](@ref), [`shifted_exponential_pmf`](@ref), [`sample_D`](@ref).
"""
function poisson_pmf(N::Int, λ::Real; n_max::Int = N + 500)
    λ = float(λ)
    support = collect(N:n_max)
    raw = Float64[
        exp((n - N) * log(λ) - λ - _log_factorial(n - N)) for n in support
    ]
    probs = raw ./ sum(raw)
    return DiscretePMF(support, probs)
end


"""
    shifted_exponential_pmf(N::Int, λ::Real; n_max::Int=N + 500)

Build a finite `DiscretePMF` for a shifted exponential law on graph sizes.

The ideal law on ``\\NN`` is
``\\mathbb{P}_N(n; \\lambda) =
\\lambda e^{-\\lambda (n-N)} \\mathbf{1}_{n \\geq N}``,
i.e. the density of ``\\mathrm{Exp}(\\lambda)`` evaluated at ``n - N``
for integer sizes. Restrict to ``\\{N, \\ldots, n_{\\max}\\}``, evaluate
in log space, and renormalize so the probabilities sum to one.

# Arguments
- `N::Int`: shift (minimum graph size; smallest value in the support).
- `λ::Real`: exponential rate parameter (`λ > 0`).
- `n_max::Int`: largest size in the truncated support (default `N + 500`).

# Returns
A [`DiscretePMF`](@ref) with support `N:n_max`.

See also: [`harmonic_pmf`](@ref), [`poisson_pmf`](@ref), [`sample_D`](@ref).
"""
function shifted_exponential_pmf(N::Int, λ::Real; n_max::Int = N + 500)
    λ = float(λ)
    support = collect(N:n_max)
    raw = Float64[exp(log(λ) - λ * (n - N)) for n in support]
    probs = raw ./ sum(raw)
    return DiscretePMF(support, probs)
end
