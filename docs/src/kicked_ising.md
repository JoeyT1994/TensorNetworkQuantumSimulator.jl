# Simulating IBM's 127-qubit experiment

We simulate the kicked Ising circuit from
[Figure 4b of Kim et al.](https://doi.org/10.1038/s41586-023-06096-3): 20 steps on the
127 qubits of IBM's Eagle processor, measuring ``\langle Z_{62}\rangle`` as a function of
the rotation angle ``\theta_h``. The full script is
[`examples/ibm_eagle.jl`](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/examples/ibm_eagle.jl).

![Magnetization of qubit 62 after 20 steps. Four simulations at bond dimensions 8, 16, 32 and 64 are compared with IBM's raw and mitigated measurements.](ibm_eagle.svg)

Grey dots are IBM's raw measurements and orange circles are their error-mitigated
estimates, with error bars from [IBM's notebook](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance/blob/main/Fig4b.ipynb).
Each line connects eleven simulations of the ideal circuit. We've run the sweep at four
different bond dimensions. Each time we double the number of states ``\chi`` we allow on
each bond.

To reproduce the figure, run

```sh
julia --project=. examples/ibm_eagle.jl 8,16,32,64 eagle.svg
```

## The circuit

Each step rotates every qubit about ``X`` by ``\theta_h``, then applies a ``ZZ`` rotation
of angle ``-\pi/2`` on every edge of the heavy-hex lattice,

```math
U(\theta_h) =
\left(\prod_{\langle i,j\rangle}e^{+i\pi Z_iZ_j/4}\right)
\left(\prod_{i=0}^{126}e^{-i\theta_h X_i/2}\right).
```

The two-qubit gates split into three layers of disjoint gates with an
[edge colouring](graphs.md#Edge-Coloring).

```@example eagle
include("examples/ibm_eagle.jl")

θh = 0.6
g = eagle_graph()
layer = [("Rx", [q], θh) for q in vertices(g)]
for group in edge_coloring(g, 3)
    append!(layer, ("Rzz", [src(e), dst(e)], -π / 2) for e in group)
end
nothing # hide
```

## Running it

```@example eagle
function run_circuit(layer, steps; maxdim)
    cache = BeliefPropagationCache(tensornetworkstate(ComplexF64, q -> "↑", g, "S=1/2"))
    for _ in 1:steps
        cache, _ = apply_gates(layer, cache; apply_kwargs = (; maxdim, cutoff = 1e-12))
    end
    return real(expect(cache, ("Z", 62)))
end
run_circuit(layer, 20; maxdim = 8)
```

After a single step the exact answer is ``\cos\theta_h``.

```@example eagle
(; measured = run_circuit(layer, 1; maxdim = 8), exact = cos(θh))
```

## Convergence with bond dimension

| ``\theta_h`` | χ = 8 | χ = 16 | χ = 32 | χ = 64 | IBM mitigated |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0.5 | 0.8078 | 0.7944 | 0.7916 | 0.7913 | 0.8119 |
| 0.6 | 0.7582 | 0.6999 | 0.6776 | 0.6707 | 0.5464 |
| 0.7 | 0.7380 | 0.6320 | 0.5498 | 0.5113 | 0.4552 |
| 0.8 | 0.6362 | 0.5411 | 0.4081 | 0.3327 | 0.1947 |
| 1.0 | 0.3129 | 0.2721 | 0.2240 | 0.1731 | 0.0130 |

At ``\theta_h=0.6`` the simulation is close to converged. From 0.7 upwards it is not,
and needs a larger ``\chi``. See
[Tindall et al.](https://doi.org/10.1103/PRXQuantum.5.010308) for results at much larger
bond dimensions, and the
[benchmarks](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/main/benchmarks)
for timings.

## References

- Y. Kim et al., [Evidence for the utility of quantum computing before fault tolerance](https://doi.org/10.1038/s41586-023-06096-3), Nature **618**, 500–505 (2023). [Figure 4b data and analysis](https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance).
- J. Tindall, M. Fishman, E. M. Stoudenmire and D. Sels, [Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment](https://doi.org/10.1103/PRXQuantum.5.010308), PRX Quantum **5**, 010308 (2024).
