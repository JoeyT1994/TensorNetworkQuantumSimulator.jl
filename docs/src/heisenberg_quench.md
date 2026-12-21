# A disordered Heisenberg quench in 3D

Prepare a cube of alternating up and down spins. Nearest-neighbour exchange
can swap opposite spins, erasing that pattern. How much longer does the
pattern survive if each site has its own magnetic field?

We'll run two quenches with the same initial state, compare their staggered
magnetizations, then repeat over several field realizations. Start Julia
with `julia --project=.` at the repository root. The complete example is
[`examples/heisenberg_quench.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/heisenberg_quench.jl).

## Make a Néel state

On an open cubic lattice, moving along an edge changes the parity of
``x+y+z``. Use that parity both to assign the initial spins and to remember
what each spin was when we measure it later.

```@example quench
using TensorNetworkQuantumSimulator
using Random: Xoshiro
using Statistics: mean, std

L = 2
g = grid((L, L, L))
sublattice(v) = iseven(sum(v)) ? 1 : -1
spin(v) = sublattice(v) == 1 ? "↑" : "↓"
ψ = tensornetworkstate(ComplexF64, spin, g, "S=1/2")
signs = sublattice.(vertices(g))
reshape(signs, L, L, L)
```

Let ``\eta_i=\pm 1`` denote those initial signs. The **imbalance**

```math
\mathcal I(t) = \frac{1}{N}\sum_i \eta_i\langle Z_i(t)\rangle
```

starts at one. Every reversed spin reduces it by ``2/N``. The uniform sum
``\sum_i\langle Z_i\rangle/2`` measures total ``S^z`` instead. Exchange
conserves this sum even as it destroys the staggered pattern.

## Draw the field once

The model has isotropic exchange and independent longitudinal fields drawn
uniformly from ``[-W,W]``.

```math
H = J\sum_{\langle i,j\rangle} \mathbf S_i\cdot\mathbf S_j
    +\sum_i h_i S_i^z.
```

`Hamiltonian("Heisenberg", g)` supplies the exchange. Add a separate
`"Sz"` term for each site. On a spin-½ site, `"Sz"` has eigenvalues
``\pm 1/2`` and `"Z"` has eigenvalues ``\pm 1``. Substituting `"Z"` in
the field term would double every field.

```@example quench
W = 6.0
rng = Xoshiro(1234)
fields = W .* (2 .* rand(rng, nvertices(g)) .- 1)
H = Hamiltonian("Heisenberg", g; J = 1.0)
for (v, h) in zip(vertices(g), fields)
    push!(H, ("Sz", v, h))
end
round.(fields; digits = 3)
```

These fields remain fixed throughout the quench. Redrawing them at each
step would introduce time-dependent noise. A local random number generator
lets us reproduce a particular sample without changing the global seed.

## Evolve and read out both magnetizations

Generate one second-order Trotter step. The gate builder sums the three
exchange terms on each edge before exponentiation and groups disjoint
edges into layers. Pass the updated cache along from step to step.

```@example quench
dt = 0.1
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, errors = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
z = real.(expect(cache, [("Z", v) for v in vertices(g)]))
(; imbalance = mean(signs .* z), total_Sz = sum(z) / 2)
```

Here is the same calculation for six steps. The script's `imbalance`
function pairs the measurements and initial signs in `vertices(g)` order.

```@example quench
include("examples/heisenberg_quench.jl")
show_quench()
```

An odd cube has one extra spin on one sublattice. With our convention the
initial total ``S^z`` on a ``3\times3\times3`` cube is ``-1/2``. Always
subtract the initial value when checking conservation.

## Separate disorder strength from sample variation

Keep the seed fixed and vary ``W``. This scales every field by the same
factor. When the field difference on a bond is large compared with the
exchange, swapping opposite spins costs energy and mixing is suppressed.

```@example quench
function imbalance_curve(; W, seed, L = 2, steps = 6, maxdim = 4)
    model = heisenberg_quench(; W, seed, L, maxdim)
    c = model.initial
    curve = [1.0]
    for _ in 1:steps
        c = model.evolve(c)
        push!(curve, imbalance(model.measure(c), model.signs))
    end
    return curve
end

curves = ["W = $w" => imbalance_curve(; W = w, seed = 1234) for w in (0, 3, 6)]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:dt:6dt, curves; xlabel = "Time", ylabel = "Néel imbalance", ymax = 1.0) # hide
```

For this sample, at ``t=0.6`` the clean cube retains about 0.58 of the
initial imbalance. With ``W=6`` it retains about 0.70. A second question is
how much that final value varies between samples. Draw a fresh field pattern
for each trajectory and report the standard error of the sample mean.

```@example quench
values_at_t = [last(imbalance_curve(; W = 6, seed)) for seed in 1:8]
(; average = mean(values_at_t), standard_error = std(values_at_t) / sqrt(length(values_at_t)))
```

This uncertainty covers variation across disorder samples only. Eight sites
and a short evolution can show a change in relaxation rate. Establishing
persistent memory would require studying longer times and larger systems.

## Compare with the eight-spin wavefunction

There are only ``2^8=256`` basis states here. The dense reference constructs
the Hamiltonian directly in the spin basis and evolves the Néel state with
``e^{-itH}``. Check the imbalance and the worst local discrepancy separately.
Averages can hide errors of opposite signs.

```@example quench
include("benchmarks/references.jl")
model = heisenberg_quench()
exact = exact_magnetization(model, 6)
function compare_quench(model, exact, steps)
    c = model.initial
    for _ in 1:steps
        c = model.evolve(c)
    end
    z = model.measure(c)
    return (; imbalance_error = abs(imbalance(z - exact, model.signs)),
            site_error = maximum(abs, z - exact))
end
compare_quench(model, exact, 6)
```

Try `imbalance_curve(; W = 6, seed = 1234, L = 3)` to go from eight spins
to 27. The central spin now has six neighbours. At bond dimension ``\chi``
its site tensor can contain ``2\chi^6`` entries, so increasing `maxdim`
gets expensive quickly. The performance suite fixes it at four for all
three cube sizes and uses a single seed for reproducible timings.

Run `julia --project=. benchmarks/run.jl small heisenberg` for this case.
Next, [follow the spread of an operator](scrambling.md) through a circuit.
