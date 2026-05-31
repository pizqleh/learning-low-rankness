using LinearAlgebra

"""
    best_approximation_error(X::AbstractMatrix)

Return operator-norm best approximation errors by rank for a matrix.

For `size(X) = (d_1, d_2)` and `d = \\min(d_1, d_2)`, return
``[\\delta_1, \\ldots, \\delta_d]`` with
``\\delta_i = \\inf_{\\operatorname{rank}(Z) \\le i} \\|X - Z\\|_{\\mathrm{op}}``.
Equivalently, with singular values `σ_1 ≥ σ_2 ≥ …` of `X`,
``\\delta_i = σ_{i+1}`` for `i < d` and ``\\delta_d = 0``.

# Arguments
- `X::AbstractMatrix`: input matrix.

# Returns
A vector of length `d = \\min(d_1, d_2)` containing the best
operator-norm approximation errors at ranks `1, …, d`.

See also: [`preprocess_samples`](@ref).
"""
function best_approximation_error(X::AbstractMatrix)
    d1, d2 = size(X)
    d = min(d1, d2)
    σ = svdvals(X)

    δ = Vector{eltype(X)}(undef, d)
    for i in 1:(d - 1)
        δ[i] = σ[i + 1]
    end
    if d > 0
        δ[d] = zero(eltype(X))
    end

    return δ
end


"""
    preprocess_samples(Xs, Ys, k; error_function=best_approximation_error)

Group samples by feature dimension and compute per-sample approximation errors.

# Arguments
- `Xs::Vector`: training inputs.
- `Ys::Vector{Int}`: binary labels in `{0, 1}`.
- `k::Int`: maximum feature dimension to retain in groups.
- `error_function`: callable mapping each `X` to a vector
  `[δ_1, …, δ_{d_X}]` of best approximation errors by rank.

# Returns
A tuple `(groups, deltas, observed_sizes)` where `groups[s]` lists sample
indices with `d_{X_i} = s`, `deltas[i]` holds the error vector for sample `i`,
and `observed_sizes` is the sorted list of observed dimensions in
`{1, …, k}`.

See also: [`compute_local_costs`](@ref), [`erm_H`](@ref).
"""
function preprocess_samples(
    Xs::Vector,
    Ys::Vector{Int},
    k::Int;
    error_function = best_approximation_error,
)
    n = length(Xs)
    @assert length(Ys) == n "Xs and Ys must have the same length."
    @assert all(y -> y == 0 || y == 1, Ys) "Labels must be 0 or 1."

    groups = Dict{Int, Vector{Int}}()
    deltas = Vector{Vector{Float64}}(undef, n)

    for i in 1:n
        δ = Float64.(error_function(Xs[i]))
        deltas[i] = δ

        d = length(δ)
        if 1 <= d <= k
            push!(get!(groups, d, Int[]), i)
        end
    end

    observed_sizes = sort!(collect(keys(groups)))

    return groups, deltas, observed_sizes
end

"""
    best_threshold_cost(values, labels)

Find the threshold that minimizes classification error on scalar scores.

Compute
``\\min_\\tau \\sum_i \\mathbf{1}\\{\\mathbf{1}\\{\\gamma_i \\le \\tau\\} \\ne Y_i\\}``
for binary labels `Y_i ∈ {0, 1}` and scores `γ_i`. The sweep is exact,
including ties.

# Arguments
- `values::Vector{Float64}`: scores `γ_i`.
- `labels::Vector{Int}`: binary labels `Y_i`.

# Returns
A tuple `(best_error, best_tau)` with the optimal misclassification count
and an achieving threshold `τ`.

See also: [`compute_local_costs`](@ref).
"""
function best_threshold_cost(values::Vector{Float64}, labels::Vector{Int})
    p = sortperm(values)
    values = values[p]
    labels = labels[p]

    m = length(values)

    # For τ < minimum(values), all predictions are 0.
    error_count = count(==(1), labels)
    best_error = error_count
    best_tau = prevfloat(values[1])

    for j in 1:m
        if labels[j] == 1
            error_count -= 1
        else
            error_count += 1
        end

        # Only evaluate a threshold after all equal values have been crossed.
        if j == m || values[j] < values[j + 1]
            if error_count < best_error
                best_error = error_count
                best_tau = values[j]
            end
        end
    end

    return best_error, best_tau
end

"""
    compute_local_costs(groups, deltas, Ys, observed_sizes)

Compute local threshold costs and optimal thresholds for each size and rank.

# Arguments
- `groups::Dict{Int, Vector{Int}}`: sample indices grouped by dimension
  (from [`preprocess_samples`](@ref)).
- `deltas::Vector{Vector{Float64}}`: per-sample approximation-error vectors.
- `Ys::Vector{Int}`: binary labels.
- `observed_sizes::Vector{Int}`: sorted observed feature dimensions.

# Returns
A tuple `(R, tau_star)` where `R[s][r]` is the local cost `R(s, r)` and
`tau_star[s][r]` is the corresponding optimal threshold `τ^*(s, r)`, for
each observed size `s` and `r = 1, …, s`.

See also: [`best_threshold_cost`](@ref), [`erm_H`](@ref).
"""
function compute_local_costs(
    groups::Dict{Int, Vector{Int}},
    deltas::Vector{Vector{Float64}},
    Ys::Vector{Int},
    observed_sizes::Vector{Int},
)
    R = Dict{Int, Vector{Int}}()
    tau_star = Dict{Int, Vector{Float64}}()

    for s in observed_sizes
        inds = groups[s]

        R_s = Vector{Int}(undef, s)
        tau_s = Vector{Float64}(undef, s)

        for r in 1:s
            values = [deltas[i][r] for i in inds]
            labels = [Ys[i] for i in inds]

            R_s[r], tau_s[r] = best_threshold_cost(values, labels)
        end

        R[s] = R_s
        tau_star[s] = tau_s
    end

    return R, tau_star
end


"""
    erm_H(Xs, Ys, k; error_function=best_approximation_error)

Solve efficient risk minimization (EfRM) over the hypothesis class ``\\mathcal{H}``,
with unrestricted rank map `ρ` and threshold map `τ`.

# Arguments
- `Xs::Vector`: training inputs.
- `Ys::Vector{Int}`: binary labels in `{0, 1}`.
- `k::Int`: maximum feature dimension.
- `error_function`: see [`preprocess_samples`](@ref).

# Returns
A tuple `(rho, tau, observed_sizes)` where `rho[s]` and `tau[s]` are the
learned maps on `s = 1, …, k`, and `observed_sizes` is the observed size set
`S`.

See also: [`erm_H_up`](@ref), [`extend_monotone!`](@ref).
"""
function erm_H(
    Xs::Vector,
    Ys::Vector{Int},
    k::Int;
    error_function = best_approximation_error,
)
    groups, deltas, observed_sizes =
        preprocess_samples(Xs, Ys, k; error_function = error_function)

    # Arbitrary default extension for unobserved sizes.
    rho = ones(Int, k)
    tau = zeros(Float64, k)

    isempty(observed_sizes) && return rho, tau, observed_sizes

    R, tau_star = compute_local_costs(groups, deltas, Ys, observed_sizes)

    for s in observed_sizes
        r_best = argmin(R[s])
        rho[s] = r_best
        tau[s] = tau_star[s][r_best]
    end

    extend_monotone!(rho, tau, observed_sizes)
    
    return rho, tau, observed_sizes
end


"""
    extend_monotone!(rho, tau, observed_sizes)

Extend rank and threshold maps from observed sizes to all `s = 1, …, k`.

Fill unobserved indices so `ρ` is nondecreasing and `ρ[s] ≤ s`. Mutates
`rho` and `tau` in place.

# Arguments
- `rho::Vector{Int}`: rank map (length `k`).
- `tau::Vector{Float64}`: threshold map (length `k`).
- `observed_sizes::Vector{Int}`: sorted observed feature dimensions.

# Returns
The same vectors `(rho, tau)` after in-place extension.

See also: [`erm_H_up`](@ref).
"""
function extend_monotone!(
    rho::Vector{Int},
    tau::Vector{Float64},
    observed_sizes::Vector{Int},
)
    k = length(rho)
    isempty(observed_sizes) && return rho, tau

    s_min = first(observed_sizes)
    s_max = last(observed_sizes)

    # Before the first observed size.
    for s in 1:(s_min - 1)
        rho[s] = 0.0
        tau[s] = 0.0
    end

    # Between observed sizes and after the last observed size.
    for j in 1:(length(observed_sizes) - 1)
        s_left = observed_sizes[j]
        s_right = observed_sizes[j + 1]

        for s in (s_left + 1):(s_right - 1)
            rho[s] = rho[s_left]
            tau[s] = tau[s_left]
        end
    end

    for s in (s_max + 1):k
        rho[s] = rho[s_max]
        tau[s] = tau[s_max]
    end

    return rho, tau
end


"""
    erm_H_up(Xs, Ys, k; error_function=best_approximation_error)

Solve efficient risk minimization (EfRM) over ``\\mathcal{H}^{\\uparrow}``, where `ρ`
is nondecreasing and `τ` is unrestricted.

# Arguments
- `Xs::Vector`: training inputs.
- `Ys::Vector{Int}`: binary labels in `{0, 1}`.
- `k::Int`: maximum feature dimension.
- `error_function`: see [`preprocess_samples`](@ref).

# Returns
A tuple `(rho, tau, observed_sizes)` where `rho[s]` is a nondecreasing rank
map, `tau[s]` is the threshold map, and `observed_sizes` is the observed
size set `S`, all on `s = 1, …, k`.

See also: [`erm_H`](@ref), [`extend_monotone!`](@ref).
"""
function erm_H_up(
    Xs::Vector,
    Ys::Vector{Int},
    k::Int;
    error_function = best_approximation_error,
)
    groups, deltas, observed_sizes =
        preprocess_samples(Xs, Ys, k; error_function = error_function)

    # Arbitrary default extension.
    rho = ones(Int, k)
    tau = zeros(Float64, k)

    isempty(observed_sizes) && return rho, tau, observed_sizes

    R, tau_star = compute_local_costs(groups, deltas, Ys, observed_sizes)

    V = Dict{Int, Vector{Int}}()
    P = Dict{Int, Vector{Int}}()

    s_min = first(observed_sizes)
    s_max = last(observed_sizes)

    # Initialization.
    V[s_min] = copy(R[s_min])

    # Dynamic program over observed sizes only.
    for j in 2:length(observed_sizes)
        s_prev = observed_sizes[j - 1]
        s = observed_sizes[j]

        V_prev = V[s_prev]
        V_s = Vector{Int}(undef, s)
        P_s = Vector{Int}(undef, s)

        for r in 1:s
            if r == 1
                P_s[r] = 1
            else
                P_s[r] = P_s[r - 1]
            end

            if r <= s_prev && V_prev[r] <= V_prev[P_s[r]]
                P_s[r] = r
            end

            V_s[r] = R[s][r] + V_prev[P_s[r]]
        end

        V[s] = V_s
        P[s] = P_s
    end

    # Backtracking.
    rho[s_max] = argmin(V[s_max])

    for j in (length(observed_sizes) - 1):-1:1
        s = observed_sizes[j]
        s_next = observed_sizes[j + 1]

        rho[s] = P[s_next][rho[s_next]]
    end

    # Recover thresholds on observed sizes.
    for s in observed_sizes
        tau[s] = tau_star[s][rho[s]]
    end

    # Extend to all unobserved sizes while preserving monotonicity of rho.
    extend_monotone!(rho, tau, observed_sizes)

    return rho, tau, observed_sizes
end
