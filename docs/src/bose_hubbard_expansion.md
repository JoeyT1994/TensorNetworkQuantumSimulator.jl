# Two bosons expanding in 2D

Put two bosons on the same site and let them hop. If we make them repel
each other, will they spread out faster?

Let's try it in the middle of a ``3\times3`` square. We can solve this
little problem exactly, which comes in handy when we want to know how
much to trust the tensor network.

Start Julia with `julia --project=.` at the repository root. You can also
run the [example](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/bose_hubbard_expansion.jl)
directly with `julia --project=. examples/bose_hubbard_expansion.jl`.

## Put both particles in the middle

```@example bosons
using TensorNetworkQuantumSimulator

L = 3
g = grid((L, L))
origin = (2, 2)
occupation(v) = v == origin ? "2" : "0"
ψ = tensornetworkstate(ComplexF64, occupation, g, "Boson"; nmax = 2)
nothing # hide
```

Here `nmax = 2` means a site can hold zero, one or two bosons. That's
all we'll ever need. We only have two bosons in the whole system and
the Hamiltonian conserves particle number.

We'll also use `maxdim` below. That sets how many states we keep on a
bond between neighbouring sites. We can vary it to see how well we
capture correlations between the particles.

## Take one time step

We'll set the hopping amplitude `J = 1` and start with an on-site
repulsion `U = 4`. In units where ``\hbar=1`` the Bose–Hubbard Hamiltonian is

```math
H=-J\sum_{\langle i,j\rangle}(a_i^\dagger a_j+a_j^\dagger a_i)
  +\frac{U}{2}\sum_i n_i(n_i-1).
```

The first term lets either boson hop to a neighbouring site. The second
gives the pair an energy ``U`` when they're together and zero when they're
apart. Let's take a short step in time and print the occupation of each site.

```@example bosons
dt = 0.08
H = Hamiltonian("BoseHubbard", g; J = 1.0, U = 4.0)
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
observables = [("N", v) for v in vertices(g)]
n = real.(expect(cache, observables))
round.(reshape(n, L, L); digits = 6)
```

The centre still holds about 1.95 particles on average. Almost everything
that left it is on the four nearest neighbours. Look closely and you'll
see those four occupations differ slightly, even though symmetry says
they should be identical. That's our first hint of numerical error.

## How far did they get?

Take the lattice spacing to be one. A particle on a neighbouring site
contributes one to the squared distance, a particle in a corner contributes
two, and a particle in the middle contributes zero. Average over both bosons.

```math
R^2(t) = \frac{\sum_i |\mathbf r_i-\mathbf r_0|^2 \langle n_i(t)\rangle}
                    {\sum_i\langle n_i(t)\rangle}.
```

```@example bosons
r² = [sum(abs2, v .- origin) for v in vertices(g)]
sum(r² .* n) / sum(n)
```

The example script puts the setup in `bose_hubbard_expansion`. Each call
to `model.evolve` applies the same second-order Trotter step and returns a
cache with updated belief propagation (BP) messages. Here's what happens
over four steps.

```@example bosons
include("examples/bose_hubbard_expansion.jl")
show_expansion()
```

## Turn up the repulsion

Let's release the pair three times, changing only ``U``.

```@example bosons
function expansion_curve(U, steps)
    model = bose_hubbard_expansion(; U)
    cache = model.initial
    curve = [0.0]
    for _ in 1:steps
        cache = model.evolve(cache)
        density = model.measure(cache)
        push!(curve, sum(model.r² .* density) / sum(density))
    end
    return curve
end

curves = ["U = $U" => expansion_curve(U, 4) for U in (0, 4, 8)]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:dt:4dt, curves; xlabel = "Time", ylabel = "Mean squared radius", ymax = 0.4) # hide
```

The **more strongly repelling pair spreads more slowly**. At ``t=0.32``
the mean squared radius is about 0.37 for ``U=0`` and 0.23 for ``U=8``.

The crucial detail is that we put the particles on the *same* site.
If they separate, where does the interaction energy go? The lattice puts
an upper limit on how much kinetic energy they can carry away. For very
large ``U`` the two can still move together, but that takes two hops
through a virtual state with one particle on each site.

## We still have two particles. Are they in the right places?

Look back at the last column of the table. Our total particle number
is within ``10^{-7}`` of two. Let's see how well we did on each site.

With two particles on nine sites we can store a wavefunction ``\psi_{ij}``
indexed by their positions. The Hamiltonian is just ``81\times81``.
Either coordinate can hop, and the diagonal gets an extra ``U`` when
``i=j``. The [reference calculation](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/benchmarks/references.jl)
evolves this state directly. By exchange symmetry the density on site
``i`` is ``2\sum_j|\psi_{ij}|^2``.

```@example bosons
include("benchmarks/references.jl")
model = bose_hubbard_expansion()
reference = exact_density(model, 4)

function evolve_pair(model, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return cache
end

final_cache = evolve_pair(model, 4)
density = model.measure(final_cache)
(; number_error = abs(sum(density) - 2), site_error = maximum(abs, density - reference))
```

An individual occupation is off by almost 0.012! We made approximations
both when we evolved the state and when we measured it. On this small
grid we can separate the two. Keep the final tensors exactly as they are
and contract the network for the central occupation exactly.

```@example bosons
i = vertex_index(g, origin)
centre = real(expect(network(final_cache), ("N", origin); alg = "exact"))
(; bp = density[i], exact_contraction = centre, exact_evolution = reference[i])
```

Changing how we measure the centre takes us from 1.3748 to 1.3803,
about halfway to the exact answer of 1.3862. To close the rest of the
gap we'd have to change how we evolved the state.

## A better measurement without rerunning the simulation

On a larger square we can use a [boundary MPS](caches.md) to contract
the network one row at a time. Its bond dimension, `env_maxdim`, controls
how much information survives from one row to the next. We can choose it
long after we've finished applying gates.

Let's build one environment for each dimension `D` and reuse it for all
nine measurements. We have two useful comparisons here. At the centre
we know the exact contraction of our tensors. At every site we also know
the result of exact time evolution.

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

By `D = 16` we have the central occupation of our tensor network to
machine precision. The largest error against exact evolution is still
about 0.006, just as we'd expect from the comparison above.

## Would a smaller time step help?

Go back to BP measurements for a fair comparison with the original run.
Take twice as many steps of half the length, then double the bond dimension.

```@example bosons
for (δt, steps, χ) in ((0.08, 4, 4), (0.04, 8, 4), (0.04, 8, 8))
    trial = bose_hubbard_expansion(; dt = δt, maxdim = χ)
    err = maximum(abs, trial.measure(evolve_pair(trial, steps)) - reference)
    println("dt = $δt, maxdim = $χ, largest site error = ", round(err; sigdigits = 4))
end
```

Halving the time step helps a little. Doubling `maxdim` barely changes
the answer here. For this particular calculation we gained more by
changing the measurement, and we didn't have to apply a single extra gate.

To time the two measurements, run `julia --project=. benchmarks/run.jl small bosons`.
