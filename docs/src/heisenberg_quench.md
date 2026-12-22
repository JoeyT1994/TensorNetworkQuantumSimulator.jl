# A disordered Heisenberg quench in 3D

Pick two neighbouring spins, one up and one down, and swap them. The
total magnetization hasn't changed at all. Do this often enough and you
can lose all trace of the pattern you started with.

We'll start with a perfect checkerboard of spins and let the Heisenberg
interaction do the swapping. Then we'll give each spin a different magnetic
field and see how much of the checkerboard survives.

Run `julia --project=.` from the repository root to follow along. The
[example script](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/heisenberg_quench.jl)
runs one quench with a fixed set of fields.

## What should we measure?

Start with eight spins, one on each corner of a cube. Moving along any
edge changes the parity of ``x+y+z``, so we can use that to put opposite
spins on neighbouring sites. This is the Néel state.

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

Keep those signs, ``\eta_i=\pm1``. Later we'll multiply each measured
spin by its initial sign. A spin that agrees with its starting orientation
scores ``+1`` and a spin that flipped scores ``-1``. The average score is the
**imbalance**,

```math
\mathcal I(t) = \frac{1}{N}\sum_i \eta_i\langle Z_i(t)\rangle.
```

For our eight spins a single swap takes the imbalance from 1 to 0.5.
The total ``S^z=\sum_i Z_i/2`` stays at zero.

## Give each spin a field

Suppose two neighbours have fields ``h_i`` and ``h_j`` along ``z``. Swapping
opposite spins changes their field energy by ``\pm(h_i-h_j)``. A large
mismatch makes it harder for exchange to mix the two configurations.
Two neighbours with nearly equal fields can still swap quite readily,
even if both fields are large.

We'll draw the fields independently and uniformly from ``[-W,W]`` and
hold them fixed throughout the evolution. The Hamiltonian is

```math
H = J\sum_{\langle i,j\rangle} \mathbf S_i\cdot\mathbf S_j
    +\sum_i h_i S_i^z.
```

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

It's easy to miss a factor of two here. We use `"Sz"` in the Hamiltonian
because a spin-½ has ``S^z=\pm1/2``. We measure `"Z"` below because we want
the initial imbalance to be one.

## Watch the pattern fade

Build one second-order Trotter step and apply it. We can get both
magnetizations from the same eight measurements by changing the signs
in the sum.

```@example quench
dt = 0.1
gates = trotter_gates(H, siteinds(ψ), -im * dt)
cache = BeliefPropagationCache(ψ)
cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
z = real.(expect(cache, [("Z", v) for v in vertices(g)]))
(; imbalance = mean(signs .* z), total_Sz = sum(z) / 2)
```

The example follows the same cube for six steps. Look at the last two
columns together.

```@example quench
include("examples/heisenberg_quench.jl")
show_quench()
```

By ``t=0.6`` the imbalance has dropped to about 0.70 while the total
magnetization has barely moved. In a measurement along ``z`` we'd expect
about ``(1+0.70)/2=85\%`` of the spins to agree with their starting values.

## How much difference did the fields make?

Try the same quench at three field strengths. Using the same seed each
time keeps the pattern of fields fixed. Going from `W = 3` to `W = 6`
just doubles every field.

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

With the fields switched off, the imbalance falls to about 0.58 in the
same time. But we only drew eight random numbers. Did we happen to pick
a particularly favourable set of fields?

```@example quench
values_at_t = [last(imbalance_curve(; W = 6, seed)) for seed in 1:8]
(; average = mean(values_at_t), standard_error = std(values_at_t) / sqrt(length(values_at_t)))
```

The mean over eight new samples is about 0.72, with a standard error of
0.016. So the slower decay survives a change of sample. Whether the
system remembers its initial state indefinitely is a much harder question.
We'd need larger cubes and much longer runs to tackle it.

## How accurate is the imbalance?

That standard error tells us about the random fields. We can check the
simulation error separately. Eight spins have just ``2^8=256`` basis
states, so we can evolve the initial wavefunction directly with ``e^{-itH}``.
Let's go back to seed 1234 and compare both the imbalance and each spin
with that exact calculation.

```@example quench
include("benchmarks/references.jl")
model = heisenberg_quench()
exact = exact_magnetization(model, 6)

function compare_quench(model, exact, steps)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    z = model.measure(cache)
    return (; imbalance_error = abs(imbalance(z - exact, model.signs)),
            site_error = maximum(abs, z - exact))
end
compare_quench(model, exact, 6)
```

The imbalance is off by about 0.007. The largest error on a single spin
is more than twice that. If you care about a particular site, check it
before averaging over the cube.

## Go up to 27 spins

Try `imbalance_curve(; W = 6, seed = 1234, L = 3)`. Two things change
that are easy to overlook.

- One sublattice has an extra spin. The conserved total ``S^z`` is now
  ``-1/2`` with our choice of starting pattern.
- For the first time there's a spin with six neighbours. Its tensor can
  have ``2\chi^6`` entries at bond dimension ``\chi``. Doubling `maxdim`
  can make that one tensor 64 times larger.

The [performance suite](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/main/benchmarks)
keeps `maxdim = 4` as we grow the cube. To time the eight-spin run,
use `julia --project=. benchmarks/run.jl small heisenberg`.
