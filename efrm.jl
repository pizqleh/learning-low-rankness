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
