# Simulating IBM's 127-qubit experiment

Can we predict the magnetization of one qubit after 2,880 entangling gates?
In [Figure 4b of their 2023 Nature paper](https://doi.org/10.1038/s41586-023-06096-3),
Kim and colleagues measured qubit 62 on IBM's Eagle processor as they varied a
rotation angle. We'll run the **20-step circuit** on a classical computer,
plot the same observable and compare it with IBM's measurements.

For the whole sweep, run this from a checkout of the repository. The
[example](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/ibm_eagle.jl)
prints the eleven results and saves the plot. It needs no IBM account or
plotting package.

```sh
julia --project=. examples/ibm_eagle.jl 8 eagle.svg
```

The first argument sets the maximum bond dimension. To follow the simulation
step by step, start `julia --project=.` in the same directory.

## Keep the device's qubit numbers

A full state vector would have ``2^{127}`` complex amplitudes. Instead, put
a tensor on each qubit and a bond on each physical coupler. This lets a
two-qubit gate act on neighbouring tensors without routing qubits along a chain.

```@example eagle
include("examples/ibm_eagle.jl")
g = eagle_graph()
(; qubits = nvertices(g), couplers = nedges(g), adjacent_to_62 = neighbors(g, 62))
```

`eagle_graph()` builds the seven horizontal rows of `ibm_kyiv` and the
24 bridge qubits between them. Its vertex labels run from 0 to 126.
`("Z", 62)` therefore refers directly to the hardware label.
The heavy-hex layout has at most three neighbours per qubit and its
shortest loops have length twelve. This is a useful geometry for
[belief propagation](caches.md) (BP), which treats incoming branches
as independent when estimating a local environment.

## Build a single step

Start in ``|0\rangle^{\otimes 127}``. First rotate every spin about ``X``
by ``\theta_h``, then apply a ``ZZ`` rotation of angle ``-\pi/2`` to every
coupled pair. With the package's [rotation convention](gates.md),

```math
U(\theta_h) =
\left(\prod_{\langle i,j\rangle}e^{+i\pi Z_iZ_j/4}\right)
\left(\prod_{i=0}^{126}e^{-i\theta_h X_i/2}\right).
```

All the ``ZZ`` rotations commute. Use [edge colouring](graphs.md#Edge-Coloring)
to schedule them in three groups so that no two gates in a group touch
the same qubit.

```@example eagle
θh = 0.7
groups = edge_coloring(g, 3)
layer = [("Rx", [q], θh) for q in vertices(g)]
for group in groups
    append!(layer, ("Rzz", [src(e), dst(e)], -π / 2) for e in group)
end
(; one_qubit_gates = nvertices(g), two_qubit_gates = sum(length, groups),
   entangling_layers = length(groups))
```

The paper counts **20 Trotter steps**, each with three entangling layers.
That gives a two-qubit depth of 60 and ``20\times144=2880`` two-qubit
gates. The circuit itself defines the dynamics here.

## Check the first step, then run all twenty

Create a product state and wrap it in a BP cache. The first step has a
simple check. The ``ZZ`` gates commute with ``Z_{62}``, so after a single
kick the answer must be ``\cos\theta_h``.

```@example eagle
ψ = tensornetworkstate(ComplexF64, q -> "↑", g, "S=1/2")
initial = BeliefPropagationCache(ψ)
apply_kwargs = (; maxdim = 8, cutoff = 1e-12)
first_step, errors = apply_gates(layer, initial; apply_kwargs)
(; measured = real(expect(first_step, ("Z", 62))), predicted = cos(θh))
```

Carry the updated state and messages into the next step. We have already
applied step one, so there are nineteen left.

```@example eagle
function finish_circuit(cache, layer, apply_kwargs)
    for _ in 2:20
        cache, errors = apply_gates(layer, cache; apply_kwargs)
    end
    return real(expect(cache, ("Z", 62)))
end
finish_circuit(first_step, layer, apply_kwargs)
```

The example wraps the same calculation in `eagle_z62(θh; maxdim)`. Every
angle starts from a fresh all-up state. Reusing the final state of the
previous run would simulate a changing field.

## Reproduce the Figure 4b sweep

Here are the angles in the [authors' data release](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance/blob/main/Fig4b.ipynb).
The last entry is 1.5707 radians, very close to ``\pi/2``. We keep the
value in the file.

```@example eagle
angles = EAGLE_ANGLES
z8 = [eagle_z62(θ; maxdim = 8) for θ in angles]
hcat(angles, z8)
```

To see where the bond dimension matters, repeat the sweep with four
times as many states per bond. The docs run the first sweep on every build.
The figure below was saved after running both sweeps, since the second
takes several minutes on a laptop. To regenerate the figure, run the
following after computing `z8`.

```julia
z32 = [eagle_z62(θ; maxdim = 32) for θ in angles]
include("docs/eagle_plot.jl")
fig = eagle_plot(angles, ["χ = 8" => z8, "χ = 32" => z32])
open("eagle.svg", "w") do io
    show(io, MIME"text/html"(), fig)
end
```

![Qubit 62 after twenty steps at eleven field angles, comparing TNQS at two bond dimensions with IBM measurements](ibm_eagle.svg)

**Lines** connect TNQS simulations of the ideal circuit at the sampled
angles. **Open circles** show IBM's unmitigated and error-mitigated
estimates. The error bars use the bootstrap widths from the authors'
Figure 4b notebook. They quantify experimental uncertainty. The two
simulation curves illustrate sensitivity to truncation.

## Read the discrepancy

At zero field the initial state only picks up a phase, so the ideal answer
is one. The raw device signal is about 0.57. The mitigated estimate is
slightly above one, which is possible for a statistical extrapolation.

At ``\theta_h=0.8`` the two simulations disagree substantially. Check a
third bond dimension at that angle before drawing a conclusion about the
hardware.

```@example eagle
i = findfirst(==(0.8), angles)
(; χ8 = z8[i], χ16 = eagle_z62(0.8; maxdim = 16), χ32 = eagle_z62(0.8; maxdim = 32))
```

The prediction is still moving at ``\chi=32``. In particular, the gap to
IBM's mitigated estimate of about 0.195 cannot by itself tell us the
error of the device. Increase `maxdim` and check the observable at the
angles you care about. BP also approximates the environment on this
loopy graph. See [Tindall et al.](https://doi.org/10.1103/PRXQuantum.5.010308)
for a larger bond-dimension study.

## Try a different measurement

Figure 3a uses the **mean magnetization after five steps**. The same
updated cache gives all 127 local measurements. At five steps each bond
dimension can grow to at most ``2^5=32`` because each ``ZZ`` gate has
operator Schmidt rank two and acts once per step on its bond.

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

To benchmark one point of Figure 4b, run
`julia --project=. benchmarks/run.jl medium eagle`. It keeps all 127 qubits
and 20 steps, fixes ``\theta_h=0.7`` and times evolution and readout
separately. To save the full second sweep, run
`julia --project=. examples/ibm_eagle.jl 32 eagle32.svg`.

## References

- Y. Kim et al., [Evidence for the utility of quantum computing before fault tolerance](https://doi.org/10.1038/s41586-023-06096-3), Nature **618**, 500–505 (2023). [Figure 4b data and analysis](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance).
- J. Tindall, M. Fishman, E. M. Stoudenmire and D. Sels, [Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment](https://doi.org/10.1103/PRXQuantum.5.010308), PRX Quantum **5**, 010308 (2024).
