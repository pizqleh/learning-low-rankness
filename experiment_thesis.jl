include("pipeline.jl")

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

rho_H, tau_H, k = run_experiment(Xs, Ys, rng)

# --- plots ---

configure_plotting!()
plot_experiment(Xs, Ys, rho_H, tau_H, k)
