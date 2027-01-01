```@meta
CurrentModule = TensorNetworkQuantumSimulator
```

# TensorNetworkQuantumSimulator.jl

A Julia package for simulating quantum circuits, quantum dynamics and equilibrium physics with tensor networks of near-arbitrary geometry. It uses TNQSTensors.jl for tensor operations and [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl) for graph operations.

![TNQS.jl is built on FastSimpleGraphs.jl and TNQSTensors.jl](packages.svg)

![Overview of TensorNetworkQuantumSimulator.jl](mainfig.svg)

## Features

- **Tensor Networks of Arbitrary Geometry**: 2D and 3D lattices (square, hexagonal, heavy-hex, Lieb, triangular, kagome, Penrose tilings, cubic), trees, and custom graphs via [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl).
- **Local bases** include qubits, arbitrary spins, bosons and [custom site types](states.md#Defining-a-site-type). Different bases can coexist on the same graph.
- **Symmetries and fermions**: Spins and bosons can [conserve a U(1) charge](states.md#Conserving-a-Charge), and there are [fermionic sites](states.md#Fermions) with and without spin.
- **Hamiltonians** for TFI, XYZ, XXZ, Heisenberg and Bose–Hubbard models can be [built on a graph](gates.md#Hamiltonians-and-time-evolution), extended with custom terms and used for both evolution and energy measurements.
- **Gate Application & Circuit Import**: Apply large circuits with full control over SVD truncation via the simple update algorithm with BP-computed environments, or full update with CTMRG environments on planar graphs. Import circuits directly from OpenQASM 2 (`circuit_from_qasm`) or [Qiskit.jl](https://github.com/Qiskit/Qiskit.jl) (`circuit_from_qiskit`). Both real-time and imaginary-time evolution are supported.
- **Expectation Values & Partition Functions**: Belief propagation, boundary MPS, corner transfer matrix (CTMRG), loop series expansion, and exact contraction backends for observables, norms, overlaps, and classical partition functions.
- **Entanglement Entropy**: Von Neumann and Rényi entropies from BP messages (per bond) or from reduced density matrices (per subsystem).
- **Sampling**: Sample from planar tensor network states using boundary MPS, with the MPS bond dimension controlling sample quality. Options to compute the importance-sampling ratio ``p(x)/q(x)`` for direct sample quality certification.
- **Operators**: Operator evolution in the Heisenberg picture and density matrix representation.
- **GPU Support**: GPU acceleration via CUDA.jl. It is highly recommended for large bond dimension simulations, where it can provide dramatic speedups.
- **CPU Threads**: Simulations use [all the Julia threads](advanced.md#Threads-on-the-CPU) you start.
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

```julia
using Pkg
Pkg.add("TensorNetworkQuantumSimulator")
```

## Tutorials

- [Simulating IBM's 127-qubit experiment](kicked_ising.md)
- [2D Bose–Hubbard expansion](bose_hubbard_expansion.md)
- [3D Heisenberg quench](heisenberg_quench.md)
- [Quantum scrambling on a tree](scrambling.md)

## Documentation Outline

- **[Getting Started](getting_started.md)**: A complete walkthrough from lattice definition to circuit construction, measurement, and sampling
- **[Graphs](graphs.md)**: Defining lattice geometries and graph operations
- **[Tensor Networks](states.md)**: `TensorNetwork` and `TensorNetworkState` types and their construction
- **[Gate Application](gates.md)**: Building circuits and applying gates
- **[Circuits from Qiskit](qiskit.md)**: Importing OpenQASM 2 and Qiskit.jl circuits
- **[Using from Python](python.md)**: Calling the package from Python with juliacall
- **[Expectation Values](expectation_values.md)**: Computing observables, norms, and overlaps
- **[Entanglement Entropy](entanglement.md)**: Von Neumann and Rényi entropies via BP and boundary MPS
- **[Sampling](sampling.md)**: Drawing bitstring samples from a planar tensor network state with optional certification
- **[Caches](caches.md)**: How `BeliefPropagationCache`, `BoundaryMPSCache`, and `CTMRGCache` work and why they matter
- **[Advanced Topics](advanced.md)**: GPU support, CPU threads, loop corrections, and precision control
- **[API Reference](api.md)**: Complete list of documented functions
- **[Tensor Interface](tensor_interface.md)**: Tensor operations and index conventions

## References

### Tensor network states

- **[Verstraete2004]** F. Verstraete and J. I. Cirac, "Renormalization algorithms for quantum-many body systems in two and higher dimensions," arXiv:cond-mat/0407066 (2004). [Link](https://arxiv.org/abs/cond-mat/0407066)
- **[Shi2006]** Y.-Y. Shi, L.-M. Duan, and G. Vidal, "Classical simulation of quantum many-body systems with a tree tensor network," Physical Review A **74**, 022320 (2006). [Link](https://doi.org/10.1103/PhysRevA.74.022320)
- **[Verstraete2008]** F. Verstraete, V. Murg, and J. I. Cirac, "Matrix product states, projected entangled pair states, and variational renormalization group methods for quantum spin systems," Advances in Physics **57**, 143 (2008). [Link](https://doi.org/10.1080/14789940801912366)

### Belief propagation and loop corrections

- **[Leifer2008]** M. S. Leifer and D. Poulin, "Quantum graphical models and belief propagation," Annals of Physics **323**, 1899 (2008). [Link](https://doi.org/10.1016/j.aop.2007.10.001)
- **[Alkabetz2021]** N. Alkabetz and I. Arad, "Tensor networks contraction and the belief propagation algorithm," Physical Review Research **3**, 023073 (2021). [Link](https://journals.aps.org/prresearch/abstract/10.1103/PhysRevResearch.3.023073)
- **[Tindall2023]** J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)
- **[Gray2025]** J. Gray, G. Park, G. Evenbly, N. Pancotti, E. F. Kjønstad, and G. K.-L. Chan, "Tensor network loop cluster expansions for quantum many-body problems," arXiv:2510.05647 (2025). [Link](https://arxiv.org/abs/2510.05647)
- **[Evenbly2026]** G. Evenbly, N. Pancotti, A. Milsted, J. Gray, and G. K.-L. Chan, "Loop series expansions for tensor networks," Physical Review Research **8**, 013245 (2026). [Link](https://doi.org/10.1103/vqks-cr6x)

### Corner transfer matrices

- **[Nishino1996]** T. Nishino and K. Okunishi, "Corner Transfer Matrix Renormalization Group Method," Journal of the Physical Society of Japan **65**, 891 (1996). [Link](https://doi.org/10.1143/JPSJ.65.891)
- **[Orus2009]** R. Orús and G. Vidal, "Simulation of two-dimensional quantum systems on an infinite lattice revisited: Corner transfer matrix for tensor contraction," Physical Review B **80**, 094403 (2009). [Link](https://doi.org/10.1103/PhysRevB.80.094403)
- **[Fishman2018]** M. T. Fishman, L. Vanderstraeten, V. Zauner-Stauber, J. Haegeman, and F. Verstraete, "Faster methods for contracting infinite two-dimensional tensor networks," Physical Review B **98**, 235148 (2018). [Link](https://doi.org/10.1103/PhysRevB.98.235148)
- **[Woolls2026]** G. Woolls, S. Jahanbani, A. Pashikanti, M. T. Fishman, J. Tindall, and M. P. Zaletel, "Matrix Product Belief Propagation," arXiv:2609.05598 (2026). [Link](https://arxiv.org/abs/2609.05598)

### Applying gates

- **[Jiang2008]** H. C. Jiang, Z. Y. Weng, and T. Xiang, "Accurate Determination of Tensor Network State of Quantum Lattice Models in Two Dimensions," Physical Review Letters **101**, 090603 (2008). [Link](https://journals.aps.org/prl/abstract/10.1103/PhysRevLett.101.090603)
- **[Jordan2008]** J. Jordan, R. Orús, G. Vidal, F. Verstraete, and J. I. Cirac, "Classical simulation of infinite-size quantum lattice systems in two spatial dimensions," Physical Review Letters **101**, 250602 (2008). [Link](https://doi.org/10.1103/PhysRevLett.101.250602)
- **[Lubasch2014]** M. Lubasch, J. I. Cirac, and M.-C. Bañuls, "Algorithms for finite projected entangled pair states," Physical Review B **90**, 064425 (2014). [Link](https://doi.org/10.1103/PhysRevB.90.064425)
- **[Phien2015]** H. N. Phien, J. A. Bengua, H. D. Tuan, P. Corboz, and R. Orús, "Infinite projected entangled pair states algorithm improved: Fast full update and gauge fixing," Physical Review B **92**, 035142 (2015). [Link](https://doi.org/10.1103/PhysRevB.92.035142)

### Sampling

- **[Vieijra2021]** T. Vieijra, J. Haegeman, F. Verstraete, and L. Vanderstraeten, "Direct sampling of projected entangled-pair states," Physical Review B **104**, 235141 (2021). [Link](https://journals.aps.org/prb/abstract/10.1103/PhysRevB.104.235141)
- **[Rudolph2026]** M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)

### Symmetries and fermions

- **[Corboz2010]** P. Corboz, R. Orús, B. Bauer, and G. Vidal, "Simulation of strongly correlated fermions in two spatial dimensions with fermionic projected entangled-pair states," Physical Review B **81**, 165104 (2010). [Link](https://doi.org/10.1103/PhysRevB.81.165104)
- **[Singh2011]** S. Singh, R. N. C. Pfeifer, and G. Vidal, "Tensor network states and algorithms in the presence of a global U(1) symmetry," Physical Review B **83**, 115125 (2011). [Link](https://doi.org/10.1103/PhysRevB.83.115125)
- **[Mortier2025]** Q. Mortier, L. Devos, L. Burgelman, B. Vanhecke, N. Bultinck, F. Verstraete, J. Haegeman, and L. Vanderstraeten, "Fermionic tensor network methods," SciPost Physics **18**, 012 (2025). [Link](https://doi.org/10.21468/SciPostPhys.18.1.012)

### Tensor operations

- **[Halko2011]** N. Halko, P. G. Martinsson, and J. A. Tropp, "Finding structure with randomness: Probabilistic algorithms for constructing approximate matrix decompositions," SIAM Review **53**, 217 (2011). [Link](https://doi.org/10.1137/090771806)
- **[Pfeifer2014]** R. N. C. Pfeifer, J. Haegeman, and F. Verstraete, "Faster identification of optimal contraction sequences for tensor networks," Physical Review E **90**, 033315 (2014). [Link](https://doi.org/10.1103/PhysRevE.90.033315)
- **[Fishman2022]** M. Fishman, S. R. White, and E. M. Stoudenmire, "The ITensor software library for tensor network calculations," SciPost Physics Codebases 4 (2022). [Link](https://doi.org/10.21468/SciPostPhysCodeb.4)

### Applications

- **[Xu2020]** S. Xu and B. Swingle, "Accessing scrambling using matrix product operators," Nature Physics **16**, 199 (2020). [Link](https://doi.org/10.1038/s41567-019-0712-4)
- **[Kim2023]** Y. Kim et al., "Evidence for the utility of quantum computing before fault tolerance," Nature **618**, 500 (2023). [Link](https://doi.org/10.1038/s41586-023-06096-3)
- **[Tindall2024]** J. Tindall, M. Fishman, E. M. Stoudenmire, and D. Sels, "Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment," PRX Quantum **5**, 010308 (2024). [Link](https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.5.010308)
- **[Begusic2024]** T. Begušić, J. Gray, and G. K.-L. Chan, "Fast and converged classical simulations of evidence for the utility of quantum computing before fault tolerance," Science Advances **10**, eadk4321 (2024). [Link](https://doi.org/10.1126/sciadv.adk4321)
- **[Tindall2026]** J. Tindall, A. F. Mello, M. Fishman, E. M. Stoudenmire, and D. Sels, "Dynamics of disordered quantum systems with two- and three-dimensional tensor networks," Science **392**, 868 (2026). [Link](https://doi.org/10.1126/science.adx2728)

### Citing this package

If you use this library in your research, please cite at minimum either:
- M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)

or

- J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)
