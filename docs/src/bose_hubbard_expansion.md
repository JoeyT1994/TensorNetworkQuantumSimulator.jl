# Two bosons expanding in 2D

Two bosons start on the central site of a ``3\times3`` square and hop under the
Bose–Hubbard Hamiltonian

```math
H=-J\sum_{\langle i,j\rangle}(a_i^\dagger a_j+a_j^\dagger a_i)
  +\frac{U}{2}\sum_i n_i(n_i-1).
```

This system is small enough to solve exactly, so we can compare with the tensor
network calculation. The full script is
[`examples/bose_hubbard_expansion.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/bose_hubbard_expansion.jl).

## Initial state

```@example bosons
using TensorNetworkQuantumSimulator

L = 3
g = grid((L, L))
origin = (2, 2)
occupation(v) = v == origin ? "2" : "0"
ψ = tensornetworkstate(ComplexF64, occupation, g, "Boson"; nmax = 2)
nothing # hide
```

Here `nmax = 2` means a site can hold zero, one or two bosons.

## One time step

```@example bosons
dt = 0.08
H = Hamiltonian("BoseHubbard", g; J = 1.0, U = 4.0)
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
n = real.(expect(cache, [("N", v) for v in vertices(g)]))
round.(reshape(n, L, L); digits = 6)
```

## Expansion for different interactions

We track the mean squared distance from the centre,

```math
R^2(t) = \frac{\sum_i |\mathbf r_i-\mathbf r_0|^2 \langle n_i(t)\rangle}
                    {\sum_i\langle n_i(t)\rangle}.
```

The example script wraps the setup above in `bose_hubbard_expansion`.

```@example bosons
include("examples/bose_hubbard_expansion.jl")
```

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

Stronger repulsion slows the expansion. The interaction energy of the pair has to
become kinetic energy when the bosons separate, and the lattice bandwidth limits this.

## Comparison with the exact solution

We compare the density on each site with the exact solution, measuring the same final
state with belief propagation (BP) and with a [boundary MPS](caches.md).

```@example bosons
include("docs/references.jl")
model = bose_hubbard_expansion()
exact = exact_density(model, 4)

function evolve_pair(model, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return cache
end

final_cache = evolve_pair(model, 4)
boundary = update(BoundaryMPSCache(network(final_cache), 16))
largest_error(cache) = maximum(abs, model.measure(cache) - exact)
(; bp = largest_error(final_cache), boundary_mps = largest_error(boundary))
```

There are two sources of error:

- **Measurement.** BP ignores loops in the lattice. Boundary MPS or CTMRG with a sufficiently large MPS dimension can be used to diagnose and remove this error.
- **Evolution.** The Trotter step and the BP approximation used when applying gates. This error remains. Lowering the Trotter step and increasing the state dimension can be used to lower it.
