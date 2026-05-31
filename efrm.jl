include("solver.jl")

"""
    sample_dimension(X::AbstractMatrix)

Return `d_X = \\min(\\mathrm{size}(X))`, the feature dimension of a sample.
"""
function sample_dimension(X::AbstractMatrix)
    return min(size(X)...)
end


"""
    q_est(Xs, eps)

Empirical ``\\eps``-quantile of the distribution of `d_X = \\min(\\mathrm{size}(X))`.

Compute
``\\widehat{q}_\\eps = \\min\\{k \\in \\NN :
\\frac{1}{n}\\sum_{i=1}^n \\mathbf{1}\\{d_{X_i} \\le k\\} \\ge 1-\\eps\\}``.
If `d_{X_{(1)}} \\le \\cdots \\le d_{X_{(n)}}` are the order statistics, then
``\\widehat{q}_\\eps = d_{X_{(\\lceil n(1-\\eps)\\rceil)}}``.

# Arguments
- `Xs::Vector`: training inputs.
- `eps::Real`: quantile level in `(0, 1)`.

# Returns
The integer ``\\widehat{q}_\\eps``.

See also: [`efrm_H`](@ref), [`efrm_H_up`](@ref).
"""
function q_est(Xs::Vector, eps::Real)
    n = length(Xs)
    @assert n >= 1 "Need at least one sample."
    @assert 0 < eps < 1 "eps must lie in (0, 1)."

    ds = sort([sample_dimension(X) for X in Xs])
    idx = clamp(ceil(Int, n * (1 - eps)), 1, n)
    return ds[idx]
end


"""
    efrm_H(Xs, Ys, eps; error_function=best_approximation_error)

Efficient risk minimization (EfRM) over ``\\mathcal{H}``.

Estimate the truncation level ``\\widehat{k}_{\\mathrm{EfRM}} =
\\widehat{q}_{\\eps/4}`` with [`q_est`](@ref), then solve ERM over
``\\mathcal{H}_{\\widehat{k}_{\\mathrm{EfRM}}}`` via [`erm_H`](@ref).

# Arguments
- `Xs::Vector`: training inputs.
- `Ys::Vector{Int}`: binary labels in `{0, 1}`.
- `eps::Real`: EfRM parameter in `(0, 1)`.
- `error_function`: see [`preprocess_samples`](@ref).

# Returns
A tuple `(rho, tau, k, observed_sizes)` where `k` is
``\\widehat{k}_{\\mathrm{EfRM}}`` and the remaining entries are as in
[`erm_H`](@ref).

See also: [`efrm_H_up`](@ref), [`q_est`](@ref).
"""
function efrm_H(
    Xs::Vector,
    Ys::Vector{Int},
    eps::Real;
    error_function = best_approximation_error,
)
    k = q_est(Xs, eps / 4)
    rho, tau, observed_sizes = erm_H(Xs, Ys, k; error_function = error_function)
    return rho, tau, k, observed_sizes
end


"""
    efrm_H_up(Xs, Ys, eps; error_function=best_approximation_error)

Efficient risk minimization (EfRM) over ``\\mathcal{H}^{\\uparrow}``.

Estimate ``\\widehat{k}_{\\mathrm{EfRM}} = \\widehat{q}_{\\eps/4}`` with
[`q_est`](@ref), then solve ERM over
``\\mathcal{H}^{\\uparrow}_{\\widehat{k}_{\\mathrm{EfRM}}}`` via
[`erm_H_up`](@ref).

# Arguments
- `Xs::Vector`: training inputs.
- `Ys::Vector{Int}`: binary labels in `{0, 1}`.
- `eps::Real`: EfRM parameter in `(0, 1)`.
- `error_function`: see [`preprocess_samples`](@ref).

# Returns
A tuple `(rho, tau, k, observed_sizes)` where `k` is
``\\widehat{k}_{\\mathrm{EfRM}}`` and the remaining entries are as in
[`erm_H_up`](@ref).

See also: [`efrm_H`](@ref), [`q_est`](@ref).
"""
function efrm_H_up(
    Xs::Vector,
    Ys::Vector{Int},
    eps::Real;
    error_function = best_approximation_error,
)
    k = q_est(Xs, eps / 4)
    rho, tau, observed_sizes = erm_H_up(Xs, Ys, k; error_function = error_function)
    return rho, tau, k, observed_sizes
end


"""
    predict_label(X, rho, tau, k; error_function=best_approximation_error)

Predict the binary label for one matrix under rank map `ρ` and threshold map `τ`.

Let `d_X = \\min(\\mathrm{size}(X))` ([`sample_dimension`](@ref)). If `d_X = 0`,
return `0`. Otherwise set `s = \\min(d_X, k)`, `r = ρ[s]`, and `τ_s = τ[s]`.
If `r = 0`, return `0`. Let `δ = (δ_1, …, δ_{d_X})` be the approximation-error
vector from `error_function` (default [`best_approximation_error`](@ref)), put
`γ = δ_r`, and return `𝟙{γ ≤ τ_s}` — the same threshold rule as in
[`best_threshold_cost`](@ref). When `d_X > k`, the maps at index `k` are used.

# Arguments
- `X::AbstractMatrix`: input matrix.
- `rho::AbstractVector{Int}`: rank map `ρ` on sizes `1, …, k`.
- `tau::AbstractVector`: threshold map `τ` on sizes `1, …, k`.
- `k::Int`: truncation level (`length(rho) = length(tau) = k`).
- `error_function`: maps each `X` to approximation errors by rank; see [`preprocess_samples`](@ref).

# Returns
`0` or `1`.

See also: [`misclassification_error`](@ref).
"""
function predict_label(
    X::AbstractMatrix,
    rho::AbstractVector{Int},
    tau::AbstractVector{<:Real},
    k::Int;
    error_function = best_approximation_error,
)
    d_X = sample_dimension(X)
    d_X == 0 && return 0

    s = min(d_X, k)
    r = rho[s]
    r == 0 && return 0

    δ = Float64.(error_function(X))
    @assert r <= length(δ) "Rank ρ[$s] = $r exceeds dimension $d_X of X."
    return δ[r] <= tau[s] ? 1 : 0
end


"""
    misclassification_error(rho, tau, k, Xs, Ys; error_function=best_approximation_error)

Empirical misclassification count on a labeled sample.

For each pair `(X_i, Y_i)`, predict with [`predict_label`](@ref) and count indices
`i` where the prediction differs from `Y_i ∈ {0, 1}`.

# Arguments
- `rho::AbstractVector{Int}`: rank map on sizes `1, …, k`.
- `tau::AbstractVector`: threshold map on sizes `1, …, k`.
- `k::Int`: maximum feature dimension.
- `Xs::Vector`: inputs `X_i`.
- `Ys::Vector{Int}`: labels `Y_i`.
- `error_function`: see [`preprocess_samples`](@ref).

# Returns
The number of misclassified samples (integer count, not rate).

See also: [`predict_label`](@ref), [`efrm_H`](@ref).
"""
function misclassification_error(
    rho::AbstractVector{Int},
    tau::AbstractVector{<:Real},
    k::Int,
    Xs::Vector,
    Ys::Vector{Int};
    error_function = best_approximation_error,
)
    n = length(Xs)
    @assert length(Ys) == n "Xs and Ys must have the same length."
    @assert length(rho) == k "rho must have length k."
    @assert length(tau) == k "tau must have length k."
    @assert all(y -> y == 0 || y == 1, Ys) "Labels must be 0 or 1."

    error_count = 0
    for i in 1:n
        pred = predict_label(Xs[i], rho, tau, k; error_function = error_function)
        if pred != Ys[i]
            error_count += 1
        end
    end

    return error_count / n
end


