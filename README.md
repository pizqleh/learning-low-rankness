# Learning Low Rankness

Empirical risk minimization over rank and threshold maps on
variable-size samples.

## Environment
A LaTeX compiler is required for plotting code

```sh
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

Execute code with `julia --project=. file.jl`

## Solver (`solver.jl`)

Main entry points:

- `erm_H` — unrestricted rank map ρ and threshold map τ.
- `erm_H_up` — nondecreasing ρ (class ``\mathcal{H}^{\uparrow}``).

Pass a custom loss through the `error_function` keyword (default:
`best_approximation_error`, singular-value errors for matrices).

## Data (`sbm.jl`)

- `bsbm(n, k, p, q)` — balanced stochastic block model (even block sizes
  when `n` is not divisible by `k`).
- `sample_D(k0, k1, p, q, P_N)` — sample `(G, Y)` from
  ``\mathcal{D}(k_0, k_1, p, q, N)`` with `N = min(support(P_N))`.

In the Julia REPL, run `include("solver.jl")` or `include("sbm.jl")` and
use `?erm_H` / `?sample_D` to read docstrings.
