# Simulating IBM's 127-qubit experiment

There's one point in [Figure 4b of Kim et al.](https://doi.org/10.1038/s41586-023-06096-3)
that we can work out in our heads. Look at the far left of the plot,
where the rotation angle is zero. All 127 qubits start in ``|0\rangle``.
Every gate left in the circuit just adds a phase, so after 20 steps
we should still get ``\langle Z_{62}\rangle=1``.

IBM's Eagle processor gave about **0.57**. After error mitigation the
estimate was **1.02**. How well does the same correction work once we
turn on the rotations and the answer gets harder to predict?

![Magnetization of qubit 62 after 20 steps. Four simulations at bond dimensions 8, 16, 32 and 64 are compared with IBM's raw and mitigated measurements.](ibm_eagle.svg)

The grey dots show IBM's raw measurements. The orange circles show
the estimates after extrapolating to zero noise. An extrapolation can
land slightly above one. The bars span the 15.9th to 84.1st percentiles of
the bootstrap samples in [IBM's notebook](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance/blob/main/Fig4b.ipynb).

Each line connects eleven simulations of the ideal circuit. We've
run the sweep at four different bond dimensions. Each time we double
the number of states ``\chi`` we allow on each bond. Look at 0.6 and
0.8 radians. In both cases the orange circle lies well below the darkest
line. At which angle would you trust the simulation more?

## Run the experiment on your laptop

From the repository root, try the smallest bond dimension first. The
[script](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/ibm_eagle.jl)
prints the eleven magnetizations and plots them alongside IBM's data.
You don't need an IBM account or a plotting package.

```sh
julia --project=. examples/ibm_eagle.jl 8 eagle.svg
```

To reproduce the full figure above, pass all four bond dimensions.
This runs 44 circuits. Most of the time goes into the ``\chi=64`` curve.

```sh
julia --project=. examples/ibm_eagle.jl 8,16,32,64 eagle.svg
```

If you'd like to see how it works, start `julia --project=.` in the same
directory and follow along for one angle.

## Where is qubit 62?

Start with the wiring of the processor. A qubit gets a tensor and a
coupler gets a bond. That way every two-qubit gate in the experiment
acts on a pair of neighbouring tensors.

```@example eagle
include("examples/ibm_eagle.jl")
g = eagle_graph()
(; qubits = nvertices(g), couplers = nedges(g), adjacent_to_62 = neighbors(g, 62))
```

Qubit 62 sits between 61 and 63 in one of the seven horizontal rows.
Its third neighbour, 72, is a bridge to the row below. We kept IBM's
labels, 0 through 126, so we can ask for `("Z", 62)` directly.

This heavy-hex lattice is particularly friendly to [belief propagation](caches.md)
(BP). BP estimates the surroundings of a qubit by treating the branches
coming in from its neighbours as independent. On a tree that would be
exact. Here the shortest route around a loop takes twelve edges.

## What counts as one step?

First rotate every qubit about ``X`` by ``\theta_h``. Then apply a
``ZZ`` rotation of angle ``-\pi/2`` on each coupler. With the package's
[rotation convention](gates.md) the unitary for one step is

```math
U(\theta_h) =
\left(\prod_{\langle i,j\rangle}e^{+i\pi Z_iZ_j/4}\right)
\left(\prod_{i=0}^{126}e^{-i\theta_h X_i/2}\right).
```

All the ``ZZ`` gates commute. We can use [edge colouring](graphs.md#Edge-Coloring)
to put them into three layers. Within a layer each qubit takes part in
at most one gate.

```@example eagle
θh = 0.6
groups = edge_coloring(g, 3)
layer = [("Rx", [q], θh) for q in vertices(g)]
for group in groups
    append!(layer, ("Rzz", [src(e), dst(e)], -π / 2) for e in group)
end
(; one_qubit_gates = nvertices(g), two_qubit_gates = sum(length, groups),
   entangling_layers = length(groups))
```

So the paper's 20 Trotter steps mean 60 layers of entangling gates,
with ``20\times144=2880`` two-qubit gates in all.

## Check the first step

There's a useful check at *any* angle. All the ``ZZ`` gates commute
with ``Z_{62}``, so for the first measurement we could leave all 144
of them out. A single ``X`` rotation gives ``\cos\theta_h``.

```@example eagle
ψ = tensornetworkstate(ComplexF64, q -> "↑", g, "S=1/2")
initial = BeliefPropagationCache(ψ)
apply_kwargs = (; maxdim = 8, cutoff = 1e-12)
first_step, _ = apply_gates(layer, initial; apply_kwargs)
(; measured = real(expect(first_step, ("Z", 62))), predicted = cos(θh))
```

The gates still matter for the *next* step. We've already applied them,
so let's pass the updated state and BP messages straight into step two.

```@example eagle
function finish_circuit(cache, layer, apply_kwargs)
    for _ in 2:20
        cache, _ = apply_gates(layer, cache; apply_kwargs)
    end
    return real(expect(cache, ("Z", 62)))
end
finish_circuit(first_step, layer, apply_kwargs)
```

## How much of the disagreement is ours?

At 0.6 radians, our first attempt gives 0.758. IBM's mitigated result
is 0.546. Before blaming the hardware, we'd better find out how much
of that difference comes from keeping only eight states on each bond.

The example wraps all twenty steps in `eagle_z62`. Each call starts
from a fresh all-up state. Let's run the eleven angles from IBM's data
file, including their last value of 1.5707 radians.

```@example eagle
angles = EAGLE_ANGLES
z8 = [eagle_z62(θ; maxdim = 8) for θ in angles]
hcat(angles, z8)
```

If you're short on time, try increasing `maxdim` at just one angle.

```julia
for χ in (8, 16, 32, 64)
    println(χ, "  ", eagle_z62(0.6; maxdim = χ))
end
```

Here are the numbers around the steep part of the curve.

| Angle (rad) | χ = 8 | χ = 16 | χ = 32 | χ = 64 | IBM mitigated |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.8078 | 0.7944 | 0.7916 | 0.7913 | 0.8119 |
| 0.6 | 0.7582 | 0.6999 | 0.6776 | 0.6707 | 0.5464 |
| 0.7 | 0.7380 | 0.6320 | 0.5498 | 0.5113 | 0.4552 |
| 0.8 | 0.6362 | 0.5411 | 0.4081 | 0.3327 | 0.1947 |
| 1.0 | 0.3129 | 0.2721 | 0.2240 | 0.1731 | 0.0130 |

At **0.6 radians** the last doubling changes the answer by just 0.007.
The gap to IBM is 0.124, about eighteen times as large. Even the top of
the experimental error bar is only 0.581. This is where the mitigated
estimate looks low.

At **0.8 radians** the gap is almost the same, 0.138. But this time the
last doubling alone moved our answer by 0.075 towards IBM. We'd want to
push ``\chi`` further before drawing much of a conclusion at that angle.

The change on doubling ``\chi`` tells us how sensitive the answer is to
truncation. It can miss errors that all four runs share, since they all
use BP to approximate the environment. For a comparison at much larger
bond dimensions, see [Figure 4 of Tindall et al.](https://doi.org/10.1103/PRXQuantum.5.010308).

## What if we measured every qubit?

Figure 3a of the IBM paper asks for the mean magnetization after five
steps. We can measure all 127 spins from one cache. Each ``ZZ`` gate can
at most double the dimension of the bond it acts on, and each bond gets
one such gate per step. That makes ``2^5=32`` a natural choice here.

```@example eagle
using Statistics: mean
function mean_magnetization(θh)
    model = eagle_ising(; θh, maxdim = 32)
    cache = model.initial
    for _ in 1:5
        cache = model.evolve(cache)
    end
    return mean(real, expect(cache, [("Z", q) for q in vertices(model.g)]))
end
mean_magnetization(π / 8)
```

To time one 20-step simulation, run `julia --project=. benchmarks/run.jl medium eagle`.
The benchmark uses ``\theta_h=0.7`` and ``\chi=8`` and reports evolution and
measurement times separately.

## References

- Y. Kim et al., [Evidence for the utility of quantum computing before fault tolerance](https://doi.org/10.1038/s41586-023-06096-3), Nature **618**, 500–505 (2023). [Figure 4b data and analysis](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance).
- J. Tindall, M. Fishman, E. M. Stoudenmire and D. Sels, [Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment](https://doi.org/10.1103/PRXQuantum.5.010308), PRX Quantum **5**, 010308 (2024).
