# Two bosons expanding in 2D

Does repulsion make a cloud expand faster? Put **both particles on the same
site**, release them, and measure how far they travel. The answer depends on
the energy of the initial pair. Here we can check our calculation against
exact dynamics at very little cost.

Run the code blocks in order from a checkout of the repository with
`julia --project=.`. The complete simulation is in
[`examples/bose_hubbard_expansion.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/bose_hubbard_expansion.jl).

## Prepare a pair

Take a square with open edges and lattice spacing one. A site can be empty,
singly occupied or doubly occupied. Since the Hamiltonian conserves particle
number, these three states span every local configuration the two particles
can reach.

```@example bosons
using TensorNetworkQuantumSimulator

L = 3
g = grid((L, L))
origin = (2, 2)
occupation(v) = v == origin ? "2" : "0"
ψ = tensornetworkstate(ComplexF64, occupation, g, "Boson"; nmax = 2)
nothing # hide
```

`nmax` sets the largest allowed **local occupation**. Later, `maxdim` will
control the dimension of the **bonds between sites**. Increasing `maxdim`
lets the state carry more correlations without changing the local basis.

## Release the particles

We use the Bose–Hubbard Hamiltonian with hopping amplitude ``J`` and on-site
repulsion ``U``, in units where ``\hbar=1``.

```math
H=-J\sum_{\langle i,j\rangle}(a_i^\dagger a_j+a_j^\dagger a_i)
  +\frac{U}{2}\sum_i n_i(n_i-1).
```

The hopping term moves a particle to a neighbour. The interaction costs
``U`` when the particles coincide and zero when they are apart. Build a
second-order Trotter step once and reuse it.

```@example bosons
dt = 0.08
H = Hamiltonian("BoseHubbard", g; J = 1.0, U = 4.0)
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, errors = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
observables = [("N", v) for v in vertices(g)]
n = real.(expect(cache, observables))
round.(reshape(n, L, L); digits = 6)
```

The centre is losing particles to its four neighbours. Reading out all nine
occupations from one cache also lets us check that their sum stays close to two.

## Measure the expansion

A particle can leave the centre and remain nearby. To distinguish a hop to
a neighbour from a longer journey, weight each occupation by its squared
distance from the starting point.

```math
R^2(t) = \frac{\sum_i |\mathbf r_i-\mathbf r_0|^2 \langle n_i(t)\rangle}
                    {\sum_i\langle n_i(t)\rangle}.
```

```@example bosons
r² = [sum(abs2, v .- origin) for v in vertices(g)]
sum(r² .* n) / sum(n)
```

The example wraps those steps in `bose_hubbard_expansion`. Each call to
`model.evolve` returns the next cache. Passing that cache on retains the
updated belief propagation (BP) messages.

```@example bosons
include("examples/bose_hubbard_expansion.jl")
show_expansion()
```

## Vary the repulsion

Start afresh for each value of ``U``. Keep the graph, hopping, time step
and bond dimension fixed.

```@example bosons
function expansion_curve(U, steps)
    model = bose_hubbard_expansion(; U)
    c = model.initial
    curve = [0.0]
    for _ in 1:steps
        c = model.evolve(c)
        density = model.measure(c)
        push!(curve, sum(model.r² .* density) / sum(density))
    end
    return curve
end

curves = ["U = $U" => expansion_curve(U, 4) for U in (0, 4, 8)]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:dt:4dt, curves; xlabel = "Time", ylabel = "Mean squared radius", ymax = 0.4) # hide
```

At ``t=0.32`` the mean squared radius is about 0.37 for ``U=0`` and 0.23
for ``U=8``. The initially doubly occupied site carries interaction energy.
Separating the pair requires converting that energy into motion, and the
lattice has a finite kinetic bandwidth. In the large-``U`` limit a pair can
still move together through two successive hops via a virtual intermediate
state. This short run shows slower expansion. It cannot establish the
long-time fate of the pair.

## Check the whole density profile

With just two particles we can label an amplitude by their positions,
``\psi_{ij}``. This gives an ``81\times81`` Hamiltonian on the small grid.
Each coordinate hops independently and the diagonal gets an extra ``U``
for ``i=j``. Exchange symmetry gives
``\langle n_i\rangle=2\sum_j|\psi_{ij}|^2``. The benchmark exponentiates
this Hamiltonian directly.

```@example bosons
include("benchmarks/references.jl")
model = bose_hubbard_expansion()
reference = exact_density(model, 4)
function evolve_pair(model, steps)
    c = model.initial
    for _ in 1:steps
        c = model.evolve(c)
    end
    return c
end
final_cache = evolve_pair(model, 4)
density = model.measure(final_cache)
(; number_error = abs(sum(density) - 2), site_error = maximum(abs, density - reference))
```

The total is accurate to about seven decimal places even though a single
occupation can be off by about 0.012. How much of that difference comes
from using BP to **measure** the state? Keep the tensors fixed and contract
the central occupation exactly.

```@example bosons
i = vertex_index(g, origin)
centre = real(expect(network(final_cache), ("N", origin); alg = "exact"))
(; bp = density[i], exact_contraction = centre, exact_evolution = reference[i])
```

The centre rises from about 1.3748 to 1.3803. The remaining gap to 1.3862
was already present in the evolved state. Exact contraction cannot undo
Trotter error or the truncations made with approximate environments.

## Improve the measurement with boundary MPS

On a larger square, exact contraction quickly becomes expensive. A
[boundary MPS](caches.md) sweeps through the rows and keeps correlations
along the boundary between them. Its bond dimension, `env_maxdim`, is
independent of the state's `maxdim`. We can change it **after** evolution.

Keep the final tensors and build one boundary environment for all nine
occupations. The first error below isolates the contraction of the centre.
The second includes the entire evolution and checks every site.

```@example bosons
for D in (2, 4, 8, 16)
    boundary = update(BoundaryMPSCache(network(final_cache), D))
    n_mps = model.measure(boundary)
    contraction_error = abs(n_mps[i] - centre)
    site_error = maximum(abs, n_mps - reference)
    println("D = $D, centre contraction error = ", round(contraction_error; sigdigits = 3),
            ", largest site error = ", round(site_error; sigdigits = 3))
end
```

At `D = 16` the central occupation agrees with exact contraction to
roundoff. The largest site error has dropped from about 0.012 with BP to
0.006. No gates were reapplied.

## Check the evolution

Return to BP measurements so that the readout stays fixed. Halve the time
step at fixed final time, then raise the state bond dimension.

```@example bosons
for (δt, steps, χ) in ((0.08, 4, 4), (0.04, 8, 4), (0.04, 8, 8))
    trial = bose_hubbard_expansion(; dt = δt, maxdim = χ)
    err = maximum(abs, trial.measure(evolve_pair(trial, steps)) - reference)
    println("dt = $δt, maxdim = $χ, largest site error = ", round(err; sigdigits = 4))
end
```

Time both measurements with `julia --project=. benchmarks/run.jl small bosons`.
Next, [quench a disordered 3D magnet](heisenberg_quench.md) and compare
different realizations of the same disorder distribution.
