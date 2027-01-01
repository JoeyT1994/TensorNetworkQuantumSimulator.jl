# A disordered Heisenberg quench in 3D

We evolve a Néel state on a cube under the Heisenberg Hamiltonian with a random field
on each site,

```math
H = J\sum_{\langle i,j\rangle} \mathbf S_i\cdot\mathbf S_j
    +\sum_i h_i S_i^z, \qquad h_i\in[-W,W],
```

and measure how much of the initial order survives, using the imbalance

```math
\mathcal I(t) = \frac{1}{N}\sum_i \eta_i\langle Z_i(t)\rangle,
```

where ``\eta_i=\pm1`` is the initial direction of spin ``i``. The full script is
[`examples/heisenberg_quench.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/heisenberg_quench.jl).

## Initial state

```@example quench
using TensorNetworkQuantumSimulator
using Random: Xoshiro
using Statistics: mean, std

L = 2
g = grid((L, L, L))
sublattice(v) = iseven(sum(v)) ? 1 : -1
ψ = tensornetworkstate(ComplexF64, v -> sublattice(v) == 1 ? "↑" : "↓", g, "S=1/2")
signs = sublattice.(vertices(g))
nothing # hide
```

## Hamiltonian

```@example quench
W = 6.0
rng = Xoshiro(1234)
fields = W .* (2 .* rand(rng, nvertices(g)) .- 1)
H = Hamiltonian("Heisenberg", g; J = 1.0)
for (v, h) in zip(vertices(g), fields)
    push!(H, ("Sz", v, h))
end
nothing # hide
```

## One time step

```@example quench
dt = 0.1
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
z = real.(expect(cache, [("Z", v) for v in vertices(g)]))
(; imbalance = mean(signs .* z), total_Sz = sum(z) / 2)
```

The example script repeats this for six steps.

```@example quench
include("examples/heisenberg_quench.jl")
```

## Dependence on the field strength

```@example quench
function imbalance_curve(; W, seed, L = 2, steps = 6, maxdim = 4)
    model = heisenberg_quench(; W, seed, L, maxdim)
    cache = model.initial
    curve = [1.0]
    for _ in 1:steps
        cache = model.evolve(cache)
        push!(curve, imbalance(model.measure(cache), model.signs))
    end
    return curve
end

curves = ["W = $w" => imbalance_curve(; W = w, seed = 1234) for w in (0, 3, 6)]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:dt:6dt, curves; xlabel = "Time", ylabel = "Néel imbalance", ymax = 1.0) # hide
```

Stronger fields slow the decay. Averaging the final imbalance over eight sets of
fields at ``W=6`` gives

```@example quench
finals = [last(imbalance_curve(; W = 6, seed)) for seed in 1:8]
(; average = mean(finals), standard_error = std(finals) / sqrt(length(finals)))
```

## Comparison with the exact solution

```@example quench
include("docs/references.jl")
model = heisenberg_quench()
exact = exact_magnetization(model, 6)

function final_magnetization(model, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return model.measure(cache)
end

z = final_magnetization(model, 6)
(; imbalance_error = abs(imbalance(z - exact, model.signs)), site_error = maximum(abs, z - exact))
```
