# Quantum scrambling in 2D

How many kicks does it take for a perturbation at the centre of a square
to affect a corner? Evolve one Pauli operator and use it to probe **every
site at once**. The result is a spatial map of an infinite-temperature
out-of-time-order correlator (OTOC).

Start with `julia --project=.` in the repository root. The complete example
is [`examples/scrambling.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/scrambling.jl).
It uses the same rotations as the [kicked Ising circuit](kicked_ising.md),
with different angles and a square lattice.

## Choose the observable

One period acts on a state with an ``X`` kick followed by commuting
nearest-neighbour ``ZZ`` gates. The rightmost factor acts first.

```math
U = \left(\prod_{\langle i,j\rangle} e^{-i\phi Z_i Z_j/2}\right)
    \left(\prod_i e^{-i\theta X_i/2}\right).
```

Start with ``O(0)=X_0`` at the centre and evolve in the Heisenberg picture,
``O(t+1)=U^\dagger O(t)U``. At each site ``j`` we ask how much of the
operator anticommutes with ``X_j``. We plot ``C_j`` in the convention

```math
F_j(t)=2^{-N}\operatorname{Tr}[O(t)X_jO(t)X_j],\qquad
C_j(t)=\frac{1-\operatorname{Re}F_j(t)}{2}
      =\frac{\Vert[O(t),X_j]\Vert_F^2}{4\,2^N}.
```

At time zero every probe commutes with the initial operator, including
the probe at the centre. A Pauli string carrying ``Z`` or ``Y`` at site
``j`` anticommutes with the probe and contributes its full squared weight
to ``C_j``. A string carrying ``I`` or ``X`` contributes zero. A single
choice of probe therefore detects only part of the operator's support.

## Represent an operator as a tensor network state

A matrix has a row and a column index. Give every site two physical indices
and start with the identity. Acting on the row index at the centre inserts
``X_0``. The multiplication leaves a primed output index, which `noprime`
restores to its original label.

```@example scrambling
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: noprime, scalar, setindex_preserve!

g = grid((3, 3))
origin = (2, 2)
s = siteinds("S=1/2", g; inds_per_site = 2)
O = identity_tensornetworkstate(ComplexF64, g, s)
X = op("X", s[origin][1])
setindex_preserve!(O, noprime(X * O[origin]), origin)
maxvirtualdim(O)
```

The initial bond dimension is one. Even though the full matrix has
``512\times512`` entries, the initial operator is a product of local matrices.

## Reverse the order of the gates

Conjugating by one period acts with the ``ZZ`` gates first, then the
``X`` rotations. For a gate ``G``, left multiplication by ``G^\dagger``
acts on the row indices. Right multiplication by ``G`` acts as
``G^{\mathsf T}`` on the column indices. Both rotations here are symmetric,
so the row and column gates have opposite angles. For a general gate,
remember the transpose on the column indices.

Here is the doubled gate on one edge. Multiplication combines tensors
on disjoint index sets. Both halves act in the same bond update.

```@example scrambling
θ, ϕ = π / 3, π / 4
a, b = (2, 2), (2, 3)
row_gate = op("Rzz", s[a][1], s[b][1]; θ = -ϕ)
col_gate = op("Rzz", s[a][2], s[b][2]; θ = ϕ)
doubled_gate = row_gate * col_gate
nothing # hide
```

The example's `scrambling_gates` repeats this construction for each edge
in [colour order](graphs.md#Edge-Coloring), then appends the doubled
`Rx` gates. One call to `apply_gates` now advances one complete period.

```@example scrambling
include("examples/scrambling.jl")
gates = scrambling_gates(g, s, θ, ϕ)
cache, errors = apply_gates(gates, BeliefPropagationCache(O);
                            apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
nothing # hide
```

## Measure one probe

The [one-site reduced density matrix](expectation_values.md) of the
vectorized operator gives a local way to evaluate the OTOC. Contract it
with ``X\otimes X^{\mathsf T}``. Since ``X`` is symmetric we use the
same matrix twice.

```@example scrambling
function probe_signal(cache, s, v)
    row, col = s[v]
    probe = op("X", row) * op("X", col)
    F = real(scalar(rdm(cache, v) * probe))
    return (1 - F) / 2
end

C = [probe_signal(cache, s, v) for v in vertices(g)]
round.(reshape(C, 3, 3); digits = 6)
```

`rdm` normalizes the local matrix to unit trace. This divides the correlator
by ``\operatorname{Tr}(O^\dagger O)``, equal to ``2^N`` under exact unitary
evolution. For a truncated operator we obtain a normalized estimate of the
anticommuting weight, insensitive to overall rescaling.

There is a quick check on the first period. Conjugating ``X_0`` by
one incident bond gives
``X_0\cos\phi - Y_0 Z_j\sin\phi``. The local kick commutes with the
probe. Each nearest neighbour therefore has ``C_j(1)=\sin^2\phi=1/2``.
The new ``Z_j`` commutes with the remaining ``ZZ`` gates, so the corners
still have zero signal.

## Follow the front

Each period can extend support by at most one edge. Group sites by their
Manhattan distance from the centre and average **within** each group.
On a ``5\times5`` grid the corners are four edges away.

```@example scrambling
show_scrambling(; L = 5, steps = 6, maxdim = 6)
```

```@example scrambling
function spreading_profile(model, steps)
    c = model.initial
    profile = [shell_means(model.measure(c), model.distances)]
    for _ in 1:steps
        c = model.evolve(c)
        push!(profile, shell_means(model.measure(c), model.distances))
    end
    return reduce(hcat, profile)
end

model = scrambling(; L = 5, maxdim = 6)
profile = spreading_profile(model, 6)
curves = ["d = $d" => profile[d + 1, :] for d in 1:4]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:6, curves; xlabel = "Period", ylabel = "Mean signal", ymax = 0.6) # hide
```

The earliest nonzero signal moves out one shell per period. Its amplitude
at first arrival decreases with distance. Now turn off the kick. Without
it, the new ``Z`` factors commute with every subsequent ``ZZ`` gate.
The operator should stay within one edge of the centre for all six periods.

```@example scrambling
no_kick = spreading_profile(scrambling(; L = 5, maxdim = 6, θ = 0), 6)
maximum(abs, no_kick[3:end, :])  # Row 1 is the centre, row 2 its neighbours.
```

## Measure the error inside the front

A calculation can respect the light cone and still give inaccurate
amplitudes. Return to nine spins, form the full unitary and evaluate
the trace directly. Compare each site before taking shell averages.

```@example scrambling
include("benchmarks/references.jl")
reference = exact_scrambling(scrambling(), 4)
function evolved_operator(model, steps)
    c = model.initial
    for _ in 1:steps
        c = model.evolve(c)
    end
    return c
end
for χ in (4, 8, 12)
    trial = scrambling(; maxdim = χ)
    signal = trial.measure(evolved_operator(trial, 4))
    err = maximum(abs, signal - reference)
    println("maxdim = $χ, largest site error = ", round(err; sigdigits = 4))
end
```

Raising `maxdim` from 8 to 12 changes the largest error only slightly,
yet the error is still around 0.07. The circuit specifies the dynamics
directly, so there is no Trotter error here. Both truncation and BP on the
short loops of the square lattice can affect the result.

## Change the contraction while keeping the operator fixed

Use a [boundary MPS](caches.md) to compute the same reduced density
matrices. Construct it **once per boundary dimension** and reuse it for
every probe. The doubled physical legs stay the same, so the function
that inserts the probes works with either cache.

```@example scrambling
trial = scrambling(; maxdim = 4)
final_cache = evolved_operator(trial, 4)
bp = trial.measure(final_cache)
println("BP error = ", maximum(abs, bp - reference))
for D in (4, 8, 16)
    boundary = update(BoundaryMPSCache(network(final_cache), D))
    signal = trial.measure(boundary)
    println("D = $D, largest site error = ", round(maximum(abs, signal - reference); digits = 5))
end
```

Here the largest discrepancy with the exact circuit grows from about
0.086 to 0.122. Improving the contraction of an already truncated operator
can remove a cancellation between measurement and evolution errors.
Compare this with the [two-boson example](bose_hubbard_expansion.md),
where the same change helped. For a convergence study, vary both
`env_maxdim` and `maxdim` and keep an independent reference where possible.

Use `julia --project=. benchmarks/run.jl small scrambling` to time the
nine-site simulation. The dense comparison runs outside the timers.
