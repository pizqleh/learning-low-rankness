# Learning Low Rankness

Empirical risk minimization over rank and threshold maps on
variable-size samples.

## Solver (`solver.jl`)

Main entry points:

- `erm_H` — unrestricted rank map ρ and threshold map τ.
- `erm_H_up` — nondecreasing ρ (class ``\mathcal{H}^{\uparrow}``).

Pass a custom loss through the `error_function` keyword (default:
`best_approximation_error`, singular-value errors for matrices).

In the Julia REPL, run `include("solver.jl")` and use `?erm_H` to read
docstrings.
