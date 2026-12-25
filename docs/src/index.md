```@meta
CurrentModule = TensorNetworkQuantumSimulator
```

# TensorNetworkQuantumSimulator.jl

A Julia package for simulating quantum circuits, quantum dynamics and equilibrium physics with tensor networks of near-arbitrary geometry. It uses LabelledTensors.jl for tensor operations and [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl) for graph operations.

![Overview of TensorNetworkQuantumSimulator.jl](mainfig.svg)

## Features

- **Tensor Networks of Arbitrary Geometry**: 2D and 3D lattices (square, hexagonal, heavy-hex, Lieb, triangular, kagome, Penrose tilings, cubic), trees, and custom graphs via [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl).
- **Local bases** include qubits, arbitrary spins, bosons and [custom site types](states.md#Defining-a-site-type). Different bases can coexist on the same graph.
- **Hamiltonians** for TFI, XYZ, XXZ, Heisenberg and Bose–Hubbard models can be [built on a graph](gates.md#Hamiltonians-and-time-evolution), extended with custom terms and used for both evolution and energy measurements.
- **Gate Application & Circuit Import**: Apply large circuits with full control over SVD truncation via the simple update algorithm with BP-computed environments, or full update with CTMRG environments on planar graphs. Import circuits directly from OpenQASM 2 (`circuit_from_qasm`) or [Qiskit.jl](https://github.com/Qiskit/Qiskit.jl) (`circuit_from_qiskit`). Both real-time and imaginary-time evolution are supported.
- **Expectation Values & Partition Functions**: Belief propagation, boundary MPS, corner transfer matrix (CTMRG), loop series expansion, and exact contraction backends for observables, norms, overlaps, and classical partition functions.
- **Entanglement Entropy**: Von Neumann and Rényi entropies from BP messages (per bond) or from reduced density matrices (per subsystem).
- **Sampling**: Sample from planar tensor network states using boundary MPS, with the MPS bond dimension controlling sample quality. Options to compute the importance-sampling ratio ``p(x)/q(x)`` for direct sample quality certification.
- **Operators**: Operator evolution in the Heisenberg picture and density matrix representation.
- **GPU Support**: GPU acceleration via CUDA.jl or Metal.jl. CUDA.jl is highly recommended for large bond dimension simulations, where it can provide dramatic speedups.
- **Arbitrary Precision**: `Float32`, `Float64`, `ComplexF32`, `ComplexF64`, and other numeric types.

## Algorithm Overview

| Algorithm | Keyword | Graph Requirement | Cost | Accuracy |
|-----------|---------|-------------------|------|----------|
| Belief propagation | `alg = "bp"` | Any | Low | Exact on trees, approximate on loopy graphs |
| Boundary MPS | `alg = "boundarymps"` | Planar | Variable (scales cubically in `env_maxdim`) | Controllably accurate, converges to exact with increasing MPS bond dimension |
| CTMRG | `alg = "ctmrg"` | Planar | Variable (scales cubically in `env_maxdim`) | Controllably accurate, converges to exact with increasing `env_maxdim` |
| Loop corrections | `alg = "loopcorrections"` | Any | Moderate | Systematic corrections to BP; accurate when correlations decay exponentially |
| Exact contraction | `alg = "exact"` | Any (small systems only) | Exponential in system size | Exact |

## Installation

For a registered release, run `pkg> add TensorNetworkQuantumSimulator` in Julia.

This branch uses a sibling checkout of the private LabelledTensors.jl
repository. With GitHub SSH access, run these commands from the TNQS
checkout on Julia 1.12 or later. Skip the clone if the sibling already exists.

```sh
git clone git@github.com:JoeyT1994/LabelledTensors.jl.git ../LabelledTensors.jl
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

On Julia 1.10 or 1.11, run `pkg> dev ../LabelledTensors.jl` in the active
TNQS environment before instantiating.

## Tutorials

After [Getting Started](getting_started.md), try a complete simulation.
The [performance suite](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/main/benchmarks)
covers all four tutorials and three algorithm examples. The
[CPU baseline](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/main/benchmarks/baseline.md)
records timings after warm-up, allocations and machine details.

| Tutorial | What you'll measure |
| --- | --- |
| [Simulating IBM's 127-qubit experiment](kicked_ising.md) | How much of the gap to IBM's measurements survives as we increase the bond dimension? |
| [2D Bose–Hubbard expansion](bose_hubbard_expansion.md) | Does repulsion make two bosons spread out faster? |
| [3D Heisenberg quench](heisenberg_quench.md) | How much of a checkerboard of spins survives in a random magnetic field? |
| [2D quantum scrambling](scrambling.md) | How many kicks does it take for a signal to reach the corner of a square? |

## Documentation Outline

- **[Getting Started](getting_started.md)**: A complete walkthrough from lattice definition to circuit construction, measurement, and sampling
- **[Graphs](graphs.md)**: Defining lattice geometries and graph operations
- **[Tensor Networks](states.md)**: `TensorNetwork` and `TensorNetworkState` types and their construction
- **[Gate Application](gates.md)**: Building circuits and applying gates
- **[Circuits from Qiskit](qiskit.md)**: Importing OpenQASM 2 and Qiskit.jl circuits
- **[Expectation Values](expectation_values.md)**: Computing observables, norms, and overlaps
- **[Entanglement Entropy](entanglement.md)**: Von Neumann and Rényi entropies via BP and boundary MPS
- **[Sampling](sampling.md)**: Drawing bitstring samples from a planar tensor network state with optional certification
- **[Caches](caches.md)**: How `BeliefPropagationCache`, `BoundaryMPSCache`, and `CTMRGCache` work and why they matter
- **[Advanced Topics](advanced.md)**: GPU support, loop corrections, and precision control
- **[API Reference](api.md)**: Complete list of documented functions

## References

- **[Jiang2008]** H. C. Jiang, Z. Y. Weng, and T. Xiang, "Accurate Determination of Tensor Network State of Quantum Lattice Models in Two Dimensions," Physical Review Letters **101**, 090603 (2008). [Link](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.101.090603)
- **[Alkabetz2021]** N. Alkabetz and I. Arad, "Tensor networks contraction and the belief propagation algorithm," Physical Review Research **3**, 023073 (2021). [Link](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.3.023073)
- **[Tindall2023]** J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)
- **[Tindall2024]** J. Tindall, M. Fishman, E. M. Stoudenmire, and D. Sels, "Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment," PRX Quantum **5**, 010308 (2024). [Link](https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.5.010308)
- **[Evenbly2026]** G. Evenbly, N. Pancotti, A. Milsted, J. Gray, and G. K.-L. Chan, "Loop series expansions for tensor networks," Physical Review Research **8**, 013245 (2026). [Link](https://doi.org/10.1103/vqks-cr6x)
- **[Tindall2026]** J. Tindall, A. F. Mello, M. Fishman, E. M. Stoudenmire, and D. Sels, "Dynamics of disordered quantum systems with two- and three-dimensional tensor networks," Science **392**, 868 (2026). [Link](https://doi.org/10.1126/science.adx2728)
- **[Rudolph2026]** M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)
- **[Woolls2026]** G. Woolls, S. Jahanbani, A. Pashikanti, M. T. Fishman, J. Tindall, and M. P. Zaletel, "Matrix Product Belief Propagation," arXiv:2609.05598 (2026). [Link](https://arxiv.org/abs/2609.05598)
- **[Vieijra2021]** T. Vieijra, J. Haegeman, F. Verstraete, and L. Vanderstraeten, "Direct sampling of projected entangled-pair states," Physical Review B **104**, 235141 (2021). [Link](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.104.235141)

If you use this library in your research, please cite at minimum either:
- M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)

or

- J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)
