# Quantum scrambling on a tree

We evolve a Pauli operator ``O(0)=X_0`` in the Heisenberg picture under a kicked Ising
circuit on a tree, and measure how fast it spreads with the infinite-temperature
out-of-time-order correlator (OTOC) [[Xu2020]](index.md#references)

```math
F_j(t)=2^{-N}\operatorname{Tr}[O(t)X_jO(t)X_j],\qquad
C_j(t)=\frac{1-\operatorname{Re}F_j(t)}{2}.
```

``C_j`` is the weight of ``O(t)`` on Pauli strings that anticommute with ``X_j``. It is
zero until the operator reaches site ``j``. A tree tensor network [[Shi2006]](index.md#references)
has no loops, so belief propagation is exact and truncation is the only error. The full script is
[`examples/scrambling.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/scrambling.jl).

## Operators as tensor networks

An operator has two physical indices per site, one for its rows and one for its columns.
`branching_tree`, from the example script, gives every site three neighbours except the leaves.

```@example scrambling
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: noprime, scalar, setindex_preserve!

include("examples/scrambling.jl")
g = branching_tree(2)    # 10 sites
origin = 1
s = siteinds("S=1/2", g; inds_per_site = 2)
O = identity_tensornetworkstate(ComplexF64, g, s)
X = op("X", s[origin][1])
setindex_preserve!(O, noprime(X * O[origin]), origin)
maxvirtualdim(O)
```

## The circuit

```math
U = \left(\prod_{\langle i,j\rangle} e^{-i\phi Z_i Z_j/2}\right)
    \left(\prod_i e^{-i\theta X_i/2}\right).
```

In ``U^\dagger O U`` the ``ZZ`` gates act first. Each gate acts on the row indices with
the opposite angle and on the column indices with the original one.

```@example scrambling
θ, ϕ = π / 3, π / 4
a, b = 1, 2
row_gate = op("Rzz", s[a][1], s[b][1]; θ = -ϕ)
col_gate = op("Rzz", s[a][2], s[b][2]; θ = ϕ)
gate = row_gate * col_gate
nothing # hide
```

`scrambling_gates` in the example script builds one full period.

```@example scrambling
gates = scrambling_gates(g, s, θ, ϕ)
cache, _ = apply_gates(gates, BeliefPropagationCache(O);
                       apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
nothing # hide
```

## Measuring the OTOC

We get ``C_j`` from the [reduced density matrix](expectation_values.md) of the operator
on site ``j``.

```@example scrambling
function otoc_signal(cache, s, v)
    row, col = s[v]
    F = real(scalar(rdm(cache, v) * op("X", row) * op("X", col)))
    return (1 - F) / 2
end

C = [otoc_signal(cache, s, v) for v in vertices(g)]
round.(C; digits = 6)
```

Site 1 is the centre and sites 2 to 4 are its neighbours. After one period the exact signal
is ``\sin^2\phi=1/2`` on the neighbours and zero on the leaves.

## Spreading on 46 sites

We average ``C_j`` over sites at the same distance ``d`` from the centre.

```@example scrambling
function spreading_profile(model, steps)
    cache = model.initial
    profile = [shell_means(model.measure(cache), model.distances)]
    for _ in 1:steps
        cache = model.evolve(cache)
        push!(profile, shell_means(model.measure(cache), model.distances))
    end
    return reduce(hcat, profile)
end

profile = spreading_profile(scrambling(branching_tree(4); maxdim = 16), 6)
curves = ["d = $d" => profile[d + 1, :] for d in 1:4]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:6, curves; xlabel = "Period", ylabel = "Mean signal", ymax = 0.6) # hide
```

The operator spreads by one site per period, so it reaches the leaves (``d=4``) after
four.

## Comparison with the exact solution

```@example scrambling
include("docs/references.jl")
exact = exact_scrambling(scrambling(), 4)

function evolved_operator(model, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return cache
end

for χ in (4, 16, 64)
    model = scrambling(; maxdim = χ)
    err = maximum(abs, model.measure(evolved_operator(model, 4)) - exact)
    println("maxdim = $χ, largest site error = ", round(err; sigdigits = 3))
end
```

At `maxdim = 64` nothing is truncated and the result is exact to machine precision.

## Next: a square lattice

`scrambling` takes any graph and starting site:

```julia
model = scrambling(grid((5, 5)), (3, 3); maxdim = 16)
```

The square lattice has loops, so belief propagation is now approximate and increasing
`maxdim` alone no longer gives the exact answer.
