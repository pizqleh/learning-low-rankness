using Random

"""
    balanced_block_sizes(n::Int, k::Int)

Compute block sizes for a balanced partition of `n` vertices into `k` blocks.

When `n` is divisible by `k`, every block has size `n / k`. Otherwise,
`n \\bmod k` blocks have size `\\lfloor n/k \\rfloor + 1` and the rest
have size `\\lfloor n/k \\rfloor`.

# Arguments
- `n::Int`: number of vertices.
- `k::Int`: number of blocks.

# Returns
A length-`k` vector of block sizes summing to `n`, differing by at most one.

See also: [`balanced_block_labels`](@ref), [`bsbm`](@ref).
"""
function balanced_block_sizes(n::Int, k::Int)
    @assert n >= 0 && k >= 1
    base, rem = divrem(n, k)
    return [base + (b <= rem ? 1 : 0) for b in 1:k]
end


"""
    balanced_block_labels(n::Int, k::Int)

Assign block membership labels as evenly across blocks as possible.

# Arguments
- `n::Int`: number of vertices.
- `k::Int`: number of blocks.

# Returns
A length-`n` vector `labels` with `labels[i] \\in \\{1, \\ldots, k\\}`,
using the partition from [`balanced_block_sizes`](@ref).

See also: [`bsbm`](@ref).
"""
function balanced_block_labels(n::Int, k::Int)
    sizes = balanced_block_sizes(n, k)
    labels = Vector{Int}(undef, n)
    idx = 1
    for b in 1:k
        for _ in 1:sizes[b]
            labels[idx] = b
            idx += 1
        end
    end
    return labels
end


"""
    bsbm(n::Int, k::Int, p::Real, q::Real; rng=Random.default_rng())

Sample an undirected labeled graph from the balanced stochastic block model.

Connect each unordered pair of distinct vertices independently with
probability `p` within the same block and `q` across blocks. Block sizes
are as equal as possible; when `n` is divisible by `k`, this is
``\\texttt{BSBM}(n, k; p, q)``.

# Arguments
- `n::Int`: number of vertices.
- `k::Int`: number of blocks.
- `p::Real`: within-block edge probability (`0 < q < p < 1`).
- `q::Real`: between-block edge probability.
- `rng::AbstractRNG`: random number generator.

# Returns
The adjacency matrix `G` (`n \\times n`, symmetric, zero diagonal, entries
in `{0, 1}`).

See also: [`sample_D`](@ref), [`balanced_block_sizes`](@ref).
"""
function bsbm(
    n::Int,
    k::Int,
    p::Real,
    q::Real;
    rng::AbstractRNG = Random.default_rng(),
)
    @assert n >= 0 && k >= 1
    @assert 0 < q < p < 1

    labels = balanced_block_labels(n, k)
    G = zeros(Float64, n, n)

    for i in 1:n, j in (i + 1):n
        prob = labels[i] == labels[j] ? p : q
        if rand(rng) < prob
            G[i, j] = G[j, i] = 1.0
        end
    end

    return G
end


"""
    DiscretePMF(support, probs)

Store a finite probability mass function ``P_N`` over graph sizes.

`support` lists every `n` with `P_N(n) > 0`; sizes below `minimum(support)`
have probability zero, so `N = \\min(\\mathrm{support})` in
``\\mathcal{D}(k_0, k_1, p, q, N)``.

# Arguments
- `support::Vector{Int}`: values of `n` with positive probability.
- `probs`: probabilities aligned with `support` (must sum to one).

See also: [`sample_n`](@ref), [`sample_D`](@ref).
"""
struct DiscretePMF{T<:Real}
    support::Vector{Int}
    probs::Vector{T}
end


"""
    sample_n(rng::AbstractRNG, P_N::DiscretePMF)

Draw the graph size `n` once from ``P_N``.

# Arguments
- `rng::AbstractRNG`: random number generator.
- `P_N::DiscretePMF`: discrete law over `n`.

# Returns
One integer `n` in `P_N.support`.

See also: [`sample_D`](@ref), [`DiscretePMF`](@ref).
"""
function sample_n(rng::AbstractRNG, P_N::DiscretePMF)
    length(P_N.support) == length(P_N.probs) ||
        throw(ArgumentError("Support and probs must have the same length."))
    isapprox(sum(P_N.probs), 1; atol=1e-8) ||
        throw(ArgumentError("Probs must sum to 1."))

    u = rand(rng)
    c = 0.0
    for (n, π) in zip(P_N.support, P_N.probs)
        c += π
        u <= c && return n
    end
    return P_N.support[end]
end


"""
    sample_D(k0, k1, p, q, P_N; rng=Random.default_rng())

Sample a labeled graph and binary label from ``\\mathcal{D}(k_0, k_1, p, q, N)``.

Let `N = \\min(\\mathrm{support}(P_N))`. Draw `n \\sim P_N`, then
`Y \\sim \\mathrm{Bernoulli}(1/2)`, and
`G \\sim \\texttt{BSBM}(n, k_Y(n); p, q)` where `k_Y(n) = k_0(n)` if `Y = 0`
and `k_Y(n) = k_1(n)` if `Y = 1`.

# Arguments
- `k0::Function`: block count `k_0(n)` when `Y = 0`.
- `k1::Function`: block count `k_1(n)` when `Y = 1`.
- `p::Real`: within-block edge probability (`0 < q < p < 1`).
- `q::Real`: between-block edge probability.
- `P_N::DiscretePMF`: law over `n` (see [`sample_n`](@ref)).
- `rng::AbstractRNG`: random number generator.

# Returns
A tuple `(G, Y)` with adjacency matrix `G` and label `Y \\in \\{0, 1\\}`.

See also: [`bsbm`](@ref), [`sample_n`](@ref), [`DiscretePMF`](@ref).
"""
function sample_D(
    k0::Function,
    k1::Function,
    p::Real,
    q::Real,
    P_N::DiscretePMF;
    rng::AbstractRNG = Random.default_rng(),
)
    n = sample_n(rng, P_N)
    Y = rand(rng, Bool) ? 1 : 0
    k = Y == 0 ? k0(n) : k1(n)
    G = bsbm(n, k, p, q; rng = rng)
    return G, Y
end
