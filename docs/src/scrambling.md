# Quantum scrambling in 2D

Put a Pauli ``X`` at the centre of a ``5\times5`` square. How many kicks
before we can detect it in a corner?

The shortest path takes four hops. That's a good guess, but whether
anything makes it that far depends on what happens *between* hops.
We'll run the circuit twice. In the second run we'll switch off just
the single-qubit rotations.

Start Julia with `julia --project=.` at the repository root. The
[example](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/scrambling.jl)
uses the same two gates as the [IBM experiment](kicked_ising.md), with
different angles and a square lattice.

## What can a corner spin tell us?

We'll evolve the operator at the centre, ``O(0)=X_0``, in the Heisenberg
picture. After each period we'll ask whether it still commutes with an
``X_j`` at the corner. We might as well ask the same question at every
other site, since we only have to evolve ``O`` once.

A useful way to quantify the answer is to expand ``O(t)`` in Pauli
strings. At site ``j`` there are just four possibilities.

| Local factor | What happens when we commute it past ``X_j``? |
| --- | --- |
| ``I`` or ``X`` | The string stays the same. |
| ``Y`` or ``Z`` | The string picks up a minus sign. |

Call the fraction of the squared weight in the second row ``C_j(t)``.
We can measure it without ever listing the strings, using the
infinite-temperature out-of-time-order correlator (OTOC) ``F_j(t)``.

```math
F_j(t)=2^{-N}\operatorname{Tr}[O(t)X_jO(t)X_j],\qquad
C_j(t)=\frac{1-\operatorname{Re}F_j(t)}{2}
      =\frac{\Vert[O(t),X_j]\Vert_F^2}{4\,2^N}.
```

The signal starts at zero everywhere, **even at the centre**. That's
worth remembering when you interpret a zero in a plot. An ``X`` probe
can't tell the difference between an ``I`` and an ``X`` at its site.

## Put a matrix on each site

Let's start on a ``3\times3`` square so we can print the whole answer.
A matrix needs two physical indices per site, one for the row and one
for the column. Start with the identity everywhere and multiply the
centre by ``X`` on the row index. The multiplication leaves a primed
output index, so we use `noprime` to restore the original label.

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

Written out in full this operator is a ``512\times512`` matrix. As a
product of nine local matrices it has bond dimension one.

## Which gate comes first?

One period of the circuit rotates each spin about ``X`` and then applies
a ``ZZ`` rotation to each pair of neighbours.

```math
U = \left(\prod_{\langle i,j\rangle} e^{-i\phi Z_i Z_j/2}\right)
    \left(\prod_i e^{-i\theta X_i/2}\right).
```

For a state we'd start on the right with the ``X`` rotations. But we're
computing ``U^\dagger O U``. The ``ZZ`` gates sit closest to ``O`` on
both sides, so they go first.

Here's how to apply one of them. For a gate ``G``, we multiply on the
left by ``G^\dagger`` and on the right by ``G``. Written as an action on
the column indices, right multiplication is ``G^{\mathsf T}``. Both
`Rx` and `Rzz` happen to be symmetric, so we just need opposite angles
on the two sets of indices.

```@example scrambling
θ, ϕ = π / 3, π / 4
a, b = (2, 2), (2, 3)
row_gate = op("Rzz", s[a][1], s[b][1]; θ = -ϕ)
col_gate = op("Rzz", s[a][2], s[b][2]; θ = ϕ)
doubled_gate = row_gate * col_gate
nothing # hide
```

The two gates have no indices in common. Their product lets us update
the bond just once. The script repeats this for all the edges in
[colour order](graphs.md#Edge-Coloring), then adds the single-site kicks.
Run it to see the average signal at the centre, its four neighbours
and the four corners, in that order.

```@example scrambling
include("examples/scrambling.jl")
```

Let's take apart the first period. Reuse the gate list from the script
and apply it to our original operator.

```@example scrambling
gates = scrambling_gates(g, s, θ, ϕ)
cache, _ = apply_gates(gates, BeliefPropagationCache(O);
                       apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
nothing # hide
```

## Predict the first signal by hand

Conjugating the central ``X_0`` by one of its incident ``ZZ`` gates gives

```math
X_0\cos\phi - Y_0 Z_j\sin\phi.
```

Only the second term anticommutes with ``X_j``. The other ``ZZ`` gates
commute with the new ``Z_j``, and the final kick about ``X`` commutes
with the probe. So each nearest neighbour should give
``C_j(1)=\sin^2\phi=1/2``. The corners should still be quiet.

To check this, take the [one-site reduced density matrix](expectation_values.md)
of the operator and contract it with ``X\otimes X^{\mathsf T}``. As before,
the transpose leaves ``X`` unchanged.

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

There's the cross of five sites. The centre now has a signal too.
`rdm` normalizes the reduced matrix to unit trace, so we're dividing
by ``\operatorname{Tr}(O^\dagger O)``. For exact evolution this equals
``2^N``. After truncation, the normalization still lets us interpret the
result as a fraction of the operator's weight.

## When does the signal reach a corner?

Now go up to ``5\times5``. Average over sites at the same distance ``d``
from the centre, counting distance along edges. The last row of the
result contains just the average over the four corners.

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

model = scrambling(; L = 5, maxdim = 6)
profile = spreading_profile(model, 6)
round.(profile[end, :]; digits = 5)  # Periods 0 through 6
```

```@example scrambling
curves = ["d = $d" => profile[d + 1, :] for d in 1:4]
include("docs/tutorial_plot.jl") # hide
tutorial_plot(0:6, curves; xlabel = "Period", ylabel = "Mean signal", ymax = 0.6) # hide
```

**Four kicks.** The corner signal first reaches about 0.09, then climbs
to about 0.49 by the sixth kick.

Why did we need the kicks at all? After the first ``ZZ`` layer the
operator has picked up a ``Z`` on a neighbour. The next ``ZZ`` gate
can't spread it any further unless something rotates that ``Z`` into
a direction that doesn't commute with the gate. That's what the ``X``
kick does. Set its angle to zero and check every site beyond the first
neighbours.

```@example scrambling
no_kick = spreading_profile(scrambling(; L = 5, maxdim = 6, θ = 0), 6)
maximum(abs, no_kick[3:end, :])  # Row 1 is the centre, row 2 its neighbours.
```

The signal stays at zero to roundoff, even though we kept every
two-qubit gate.

## We got the arrival time right. What about the size of the signal?

Back on nine spins we can form the full unitary and evaluate the trace
directly. Compare each site with that answer after four kicks, before
averaging over sites at the same distance.

```@example scrambling
include("benchmarks/references.jl")
reference = exact_scrambling(scrambling(), 4)

function evolved_operator(model, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return cache
end

for χ in (4, 8, 12)
    trial = scrambling(; maxdim = χ)
    signal = trial.measure(evolved_operator(trial, 4))
    err = maximum(abs, signal - reference)
    println("maxdim = $χ, largest site error = ", round(err; sigdigits = 4))
end
```

Going from `maxdim = 8` to `12` changes the largest error by less than
0.001. Yet we're still off by about 0.07. Where can that error come from?
We've applied the same circuit in both calculations, so there's no
Trotter error. We did truncate the operator, and we used belief propagation
(BP) on a lattice full of short loops.

## Measure the same operator two ways

Let's keep the operator from the cheapest run and measure it again
with a [boundary MPS](caches.md). We can pass either cache to the same
measurement function.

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

The largest error goes **up**, from 0.086 to 0.122. In the
[two-boson example](bose_hubbard_expansion.md) the same trick cut the
error in half. Here the approximate measurement can partly cancel an
error we made while evolving the operator. A more accurate contraction
can expose that error.

To time both measurements on nine sites, run
`julia --project=. benchmarks/run.jl small scrambling`.
