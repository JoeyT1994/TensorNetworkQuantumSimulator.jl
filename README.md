# TensorNetworkQuantumSimulator

[![Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23861352.svg)](https://doi.org/10.5281/zenodo.23861352)

![Overview of TensorNetworkQuantumSimulator.jl](docs/src/mainfig.svg)

A Julia package for simulating quantum circuits, quantum dynamics and equilibrium physics with tensor networks (TNs) of near-arbitrary geometry. It uses LabelledTensors.jl for tensor operations and [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl) for graph operations.

The main workhorses of the simulation are _belief propagation_ (BP) and the _singular value decomposition_ for applying gates, and _BP_, _boundary MPS_, or _CTMRG_ for estimating expectation values, partition functions, and sampling. Circuits can be built directly in Julia or imported from OpenQASM 2 and [Qiskit.jl](https://github.com/Qiskit/Qiskit.jl).

## Performance on 127 qubits

On the [IBM Eagle kicked Ising circuit](examples/ibm_eagle.jl), v0.7 ran up to
**13.95× faster on the GPU** and **2.28× faster on the CPU** than v0.6.2.
The CPU was still faster at χ = 8. At χ = 64, the GPU ran v0.7 **8.37× faster**
than the CPU, finishing in 40 seconds versus 5 minutes 35 seconds.

| χ | CPU v0.6.2 | CPU v0.7 | CPU speedup | GPU v0.6.2 | GPU v0.7 | GPU speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 5.16 s | **2.26 s** | 2.28× | 38.70 s | 2.77 s | 13.95× |
| 16 | 9.88 s | 5.24 s | 1.89× | 42.32 s | **3.65 s** | 11.59× |
| 32 | 46.01 s | 32.00 s | 1.44× | 49.13 s | **9.20 s** | 5.34× |
| 64 | 379.66 s | 335.19 s | 1.13× | 67.77 s | **40.04 s** | 1.69× |

χ is the maximum bond dimension. **Bold** marks the fastest time in each row.
The speedup columns compare releases on the same device, an Intel Xeon
Platinum 8362 (4 Julia threads, 1 BLAS thread) or an NVIDIA A100 PCIe 40 GB.
Each run covers 20 steps at θₕ = 0.7 in `ComplexF64`, measuring ⟨Z₆₂⟩ after
every step.

Times are medians of three runs after warm-up, except for one timed CPU run
per release at χ = 64. GPU batching in v0.7 changes the BP update order.
[See the accuracy checks and memory use](benchmarks/gpu/popeye.md) or
[reproduce the comparison](benchmarks/README.md#cpu-and-gpu-comparisons).

## Documentation

Full documentation is available at **https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/**, covering:

- [Getting Started](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/getting_started/) — complete tutorial from lattice definition to measurement
- [Graphs](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/graphs/) — lattice constructors and graph utilities
- [Tensor Networks](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/states/) — `TensorNetwork` and `TensorNetworkState` types
- [Gate Application](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/gates/) — Hamiltonians, Trotter steps, circuits and supported gates
- [Circuits from Qiskit](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/qiskit/) — importing OpenQASM 2 and Qiskit.jl circuits
- [Using from Python](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/python/) — calling the package from Python with juliacall
- [Expectation Values](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/expectation_values/) — observables, norms, and reduced density matrices
- [Entanglement Entropy](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/entanglement/) — von Neumann and Rényi entropies
- [Sampling](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/sampling/) — bitstring sampling with optional certification
- [Caches](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/caches/) — `BeliefPropagationCache`, `BoundaryMPSCache`, and `CTMRGCache` in depth
- [Advanced Topics](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/advanced/) — GPU support, loop corrections, precision control
- [2D Bose–Hubbard expansion](docs/src/bose_hubbard_expansion.md) — compare the expansion of a pair at different interaction strengths
- [3D Heisenberg quench](docs/src/heisenberg_quench.md) — measure Néel imbalance across disorder realizations
- [2D quantum scrambling](docs/src/scrambling.md) — follow the spread of a local operator using an out-of-time-order correlator
- [Simulating IBM's 127-qubit experiment](docs/src/kicked_ising.md) — plot the 20-step magnetization curve alongside IBM's raw and mitigated Eagle data
- [API Reference](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/api/) — complete function reference
- [Tensor Interface](docs/src/tensor_interface.md) — tensor operations and index conventions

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

Julia's package manager installs FastSimpleGraphs.jl automatically from
[General](https://github.com/JuliaRegistries/General/tree/master/F/FastSimpleGraphs).
LabelledTensors (LT) is the default. To try another tensor backend, add
`ITensors` or `TensorKit` to your simulation project and import it alongside TNQS.

## Choosing a tensor backend

Switch for one calculation with `with_tensor_backend`, or set a default for
the Julia session with `set_tensor_backend!`. Existing states work with all
three choices.

```julia
using TensorNetworkQuantumSimulator
import ITensors, TensorKit

ψ = zerostate(chain(3))
tensor_backend()                 # :labelledtensors
mz = with_tensor_backend(:tensorkit) do
    expect(ψ, ("Z", 2); alg = "exact")
end
tensor_backend()                 # :labelledtensors again
set_tensor_backend!(:itensors)
ϕ, errors = apply_gates([("Ry", 1, 0.4), ("CNOT", [1, 2])], ψ)
set_tensor_backend!(:labelledtensors)
```

TNQS uses the selected library for contractions, SVD and QR. LT supplies
the shared storage, index labels, charge bookkeeping and fermion signs.
Standalone LabelledTensors operations always use their own implementation.
Use `TensorNetworkQuantumSimulator.contract` to apply the TNQS choice to a
pair or list of tensors. Native batching requires `:labelledtensors`. See [backend details](docs/src/tensor_interface.md#choosing-a-tensor-backend)
for scope and device support, or [Using ITensors](#using-itensors) to convert
individual tensors.

## Quick Start

Evolve a 5×5 transverse-field Ising model for 50 time steps, then measure its
energy and the magnetization at the center of the lattice.

```julia
using TensorNetworkQuantumSimulator

g = grid((5, 5))
ψ = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")
H = Hamiltonian("TFI", g; J = 1.0, hx = 2.5)

dt = 0.01
gates = trotter_gates(H, siteinds(ψ), -im * dt)
ψ, errors = apply_gates(repeat(gates, 50), ψ; apply_kwargs = (; maxdim = 10))

energy = expect(ψ, H; alg = "bp")
mz = expect(ψ, ("Z", (3, 3)); alg = "bp")
```

The same [Hamiltonian interface](docs/src/gates.md#hamiltonians-and-time-evolution)
supports XYZ, XXZ, Heisenberg, Bose–Hubbard and custom terms. You can also build
a circuit gate by gate or import one from Qiskit.

## Usage Guide

### Defining the Geometry

![Built-in lattice geometries](docs/src/lattices.svg)

The starting point of most calculations is a `Graph` that encodes the geometry of your tensor network. Vertices correspond to qubits (or qutrits, bosonic sites, etc.) and edges correspond to pairs of sites that directly interact. Built-in constructors are provided for common lattices:

```julia
g = grid((5, 5))                          # 2D square lattice
g = grid((3, 3, 3); periodic = true)      # 3D periodic cubic lattice
g = hexagonal_lattice(4, 4)         # hexagonal lattice
g = heavy_hexagonal_lattice(5, 5)               # heavy-hexagonal lattice (IBM topology)
g = lieb_lattice(5, 5)                          # Lieb lattice
g = triangular_lattice(5, 5)        # triangular lattice
g = kagome_lattice(3, 3)                        # kagome lattice
g = penrose_tiling(3)                           # Penrose rhombus tiling
g = chain(10)                        # 1D chain (MPS)
g = comb_tree((4, 4))                     # comb tree
```

Custom graphs can also be built directly with [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl) or inferred from imported quantum circuits with `build_graph_from_circuit(circuit)`.

### Constructing Tensor Networks and States

![Tensor network types](docs/src/tensor_network_types.svg)

The library provides two core tensor network types:
- **`TensorNetwork`**: A network of tensors connected by virtual bond indices only, contracting to a scalar (e.g. classical partition functions).
- **`TensorNetworkState`**: Extends `TensorNetwork` with physical site indices per vertex, representing quantum states ``|\psi\rangle`` (1 index per site) or density matrices / Heisenberg operators (2 indices per site).

```julia
# Scalar TensorNetwork (e.g. classical Ising partition function Z(β))
Z_tn = ising_partitionfunction(g, 0.4)
Z = contract(Z_tn; alg = "bp")

# Product TensorNetworkState (all spins up, bond dimension 1)
ψ = tensornetworkstate(v -> "↑", g, "S=1/2")

# Bosons with occupations 0 through 5, and a spin-3/2 product state
ψ_b = tensornetworkstate(v -> "Vacuum", g, "Boson"; nmax = 5)
ψ_s = tensornetworkstate(v -> "Up", g, "Spin"; S = 3//2)

# Random TensorNetworkState with bond dimension 4 and ComplexF32 elements
ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension = 4)

# Exact bond-dimension-2 Toric Code ground state on a 4×4 periodic torus
ψ_tc = toriccode_groundstate(4)

# Multi-index TensorNetworkState (ket & bra legs per site for density matrices / operators)
s = siteinds("S=1/2", g; inds_per_site = 2)
ρ = identity_tensornetworkstate(ComplexF64, g, s)
```

The optional first argument sets the element type (`Float64` by default). Use `ComplexF32` or `ComplexF64` for complex-valued states.

### Using ITensors

Install ITensors once in your simulation project with `Pkg.add("ITensors")`.
Importing it enables conversions in both directions, even if you already have a state.

```julia
import TensorNetworkQuantumSimulator as TNQS
import ITensors as IT

ψ = TNQS.zerostate(TNQS.chain(2))
A = IT.ITensor(ψ[1])    # TNQS → ITensors
ψ[1] = TNQS.Tensor(A)   # ITensors → TNQS
```

Use `IT.Index(i)` and `TNQS.Index(j)` for individual indices. The conversions
copy the data and preserve shared bonds. They support dense tensors without
symmetry sectors. [See how to flip a spin in ITensors and return it to TNQS](docs/src/tensor_interface.md#using-itensors).

### Building Circuits

The quick start’s TFI step can also be written as gate tuples. Each `Rx`
applies half the field rotation, and each bond gets one `Rzz` gate.

```julia
J, hx, dt = 1.0, 2.5, 0.01
field = [("Rx", [v], hx * dt) for v in vertices(g)]
bonds = [("Rzz", e, 2 * J * dt) for group in edge_coloring(g) for e in group]
layer = [field; bonds; field]
```

Each group contains disjoint bonds, so `apply_gates` can reuse the BP environment
within a group. Use `edge_coloring(g, k)` to request a specific number of groups.

Circuits exported as OpenQASM 2 (e.g. via Python Qiskit's `qasm2.dumps`) or built with Qiskit.jl can also be imported directly with `circuit_from_qasm` and `circuit_from_qiskit`; see [Circuits from Qiskit](https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl/stable/qiskit/).

### Applying Gates

Apply gates to the TNS using `apply_gates`. The `apply_kwargs` control bond dimension truncation during the SVD:

```julia
circuit = repeat(layer, 50)
apply_kwargs = (; maxdim = 10, cutoff = 1e-10, normalize_tensors = true)
ψ, errors = apply_gates(circuit, ψ; apply_kwargs)
```

TNQS reduces a gate side by QR only when that shrinks its row dimension.
Square and wide sides use an identity isometry, including when the bond
will be truncated. The same rule applies per charge block, before padding
batches. Ordinary `qr` still returns a triangular factor.

**Optional randomized SVD.** The default uses the full SVD. With the
LabelledTensors backend, set `randomized = true` in `apply_kwargs` or
pass it to `truncate`, `apply_gates_full_update` or `update` on a CTMRG
cache. Only dense splits with both dimensions at least 192 and a rank cap
at most one eighth of the smaller dimension qualify. Ordinary gate updates
that keep half the rank still use the full SVD.

```julia
ψ, errors = apply_gates(circuit, ψ; apply_kwargs = (; maxdim = 16, randomized = true))
cache = update(CTMRGCache(ψ, 16); randomized = true)
```

CTMRG reuses the same random draws on successive early passes. It limits
randomized projectors to the first ten passes and reserves at least two
passes for exact SVD before accepting convergence. The message tolerance
does not bound the change in an observable. The [CTMRG benchmark](benchmarks/ctmrg_svd.jl)
compares timings and local Z expectations with the full SVD on two states.

You can also pass a `BeliefPropagationCache` directly to reuse BP messages between gate applications:

```julia
ψ_bpc = update(BeliefPropagationCache(ψ))
ψ_bpc, errors = apply_gates(circuit, ψ_bpc; apply_kwargs)
```

### Expectation Values

Compute expectation values with `expect`, choosing from several contraction algorithms:

```julia
# Belief propagation (works on any graph, fast, approximate)
sz = expect(ψ, ("Z", (3, 3)); alg = "bp")

# Boundary MPS (planar grid-like graphs, more accurate, adjustable precision)
sz = expect(ψ, ("Z", (3, 3)); alg = "boundarymps", env_maxdim = 16)

# CTMRG (any planar graph, single-site or nearest-neighbor observables)
sz = expect(ψ, ("Z", (3, 3)); alg = "ctmrg", env_maxdim = 16)

# Exact contraction (only feasible for small systems)
sz = expect(ψ, ("Z", (3, 3)); alg = "exact")

# Multi-site observables
szz = expect(ψ, ("ZZ", [(3, 3), (3, 4)]); alg = "bp")

# Multiple observables at once
observables = [("Z", [v]) for v in vertices(g)]
sz_all = expect(ψ, observables; alg = "bp")
```

If you already have an updated `BeliefPropagationCache`, `BoundaryMPSCache`, or `CTMRGCache`, pass it directly to avoid redundant cache construction.

### Norms, Inner Products and Reduced Density Matrices

```julia
# Squared norm
nsq = norm_sqr(ψ; alg = "bp")

# Norm (via LinearAlgebra)
using LinearAlgebra
n = norm(ψ; alg = "bp")

# Normalize the state
ψ = normalize(ψ; alg = "bp")

# Inner product between two states
ip = inner(ψ, ϕ; alg = "bp")

# Reduced density matrix on a set of vertices
ρ = reduced_density_matrix(ψ, [(3, 3)]; alg = "bp")
```

All of these support the same algorithm options as `expect`: `"exact"`, `"bp"`, `"boundarymps"`, `"ctmrg"` (all but `normalize`), and (for norms) `"loopcorrections"`.

### Sampling

Draw bitstring samples from the probability distribution defined by the squared amplitudes of the state:

```julia
# Basic sampling (returns bitstrings only)
bitstrings = sample(ψ, 100; alg = "boundarymps", norm_env_maxdim = 10)

# Directly certified sampling (returns bitstrings with p(x)/q(x) estimates)
results = sample_directly_certified(ψ, 100; alg = "boundarymps", norm_env_maxdim = 10)

# Certified sampling (independent contraction for certification)
results = sample_certified(ψ, 100; alg = "boundarymps", norm_env_maxdim = 10)
```

BP-based sampling is also available via `alg = "bp"`.

### Truncation

Reduce the bond dimension of an existing TNS:

```julia
ψ_truncated = truncate(ψ; alg = "bp", maxdim = 4, cutoff = 1e-10)
```

## Supported Gates

Gates are specified as tuples of the form `(gate_string, vertices)` or `(gate_string, vertices, parameter)`. The vertices can be a vector of one or two graph vertices, or a `Edge` for two-qubit gates. All parameterised gates follow the Qiskit convention.

**One-qubit gates** (parameter in parentheses where required):

| Gate | Parameter | Description |
|------|-----------|-------------|
| `"I"`, `"X"`, `"Y"`, `"Z"` | -- | Identity and Pauli gates |
| `"H"` | -- | Hadamard |
| `"S"`, `"Sdg"`, `"T"`, `"Tdg"` | -- | Phase gates by π/2 and π/4, and their inverses |
| `"SX"`, `"SXdg"` | -- | Square root of X, and its inverse |
| `"P"`, `"U1"` | phase | Phase gate |
| `"Rx"`, `"Ry"`, `"Rz"` | angle | Pauli rotation |
| `"R"` | `(θ, ϕ)` | Rotation by θ about `cos(ϕ) X + sin(ϕ) Y` |
| `"U"`, `"U3"` | `(θ, ϕ, λ)` | General single-qubit gate |
| `"U2"` | `(ϕ, λ)` | `U(π/2, ϕ, λ)` |

**Two-qubit gates:**

| Gate | Parameter | Description |
|------|-----------|-------------|
| `"CNOT"`, `"CX"`, `"CY"`, `"CZ"`, `"CH"` | -- | Controlled Pauli / Hadamard gates |
| `"CS"`, `"CSdg"`, `"CSX"` | -- | Controlled S, S†, and √X |
| `"CRx"`, `"CRy"`, `"CRz"` | angle | Controlled Pauli rotation |
| `"CPHASE"`, `"CU1"` | phase | Controlled phase |
| `"CU3"`, `"CU"` | `(θ, ϕ, λ)` / `(θ, ϕ, λ, γ)` | Controlled general rotation |
| `"SWAP"`, `"iSWAP"`, `"√SWAP"`, `"√iSWAP"` | -- | Swap variants |
| `"DCX"`, `"ECR"` | -- | Double CNOT and echoed cross-resonance |
| `"Rxx"`, `"Ryy"`, `"Rzz"`, `"Rzx"` | angle | Pauli-pair rotations |
| `"xx_plus_yy"`, `"xx_minus_yy"` | `(θ, β)` | Qiskit `XXPlusYYGate` and `XXMinusYYGate` |
| `"Rxxyy"`, `"Rxxyyzz"` | angle | Multi-Pauli rotations |

Custom gates can be registered for the session with `register_op!` and `register_gate!`, or built as tensors with `op` acting on the physical indices of the target qubits.

## GPU Support

To run contractions on a GPU, load the relevant Julia package (e.g. CUDA.jl or Metal.jl) and transfer the state or cache.

```julia
using TensorNetworkQuantumSimulator
import CUDA

g = grid((8, 8))
ψ_cpu = random_tensornetworkstate(ComplexF32, g; bond_dimension = 8)
ψ_gpu = CUDA.cu(ψ_cpu)

@time expect(ψ_cpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
@time expect(ψ_gpu, ("Z", (1, 1)); alg = "boundarymps", env_maxdim = 16)
```

To move a cache, use `CUDA.cu(BeliefPropagationCache(ψ_cpu))`. CUDA batches
disjoint gates and BP updates by default. To keep sequential BP while batching
gates, pass `cache_update_kwargs = (; batched = false)` to `apply_gates`.
See [GPU support](docs/src/advanced.md#gpu-support) for details.

## Algorithm Guide

![Environment caches overview](docs/src/caches_overview.svg)

| Algorithm | Keyword | Graph requirement | Cost | Accuracy |
|-----------|---------|-------------------|------|----------|
| Belief propagation | `alg = "bp"` | Any | Low | Exact on trees, approximate on loopy graphs |
| Boundary MPS | `alg = "boundarymps"` | Planar | Moderate (tuneable via `env_maxdim`) | Converges to exact with increasing bond dimension |
| CTMRG | `alg = "ctmrg"` | Planar | Moderate (tuneable via `env_maxdim`) | Converges to exact with increasing `env_maxdim` |
| Loop corrections | `alg = "loopcorrections"` | Any | Moderate | Systematic corrections to BP |
| Exact contraction | `alg = "exact"` | Any (small systems) | Exponential | Exact |

## Examples

Start Julia with `julia --project=.` at the repository root. Each script runs
as soon as you include it. For example, to cool a honeycomb magnet and
compare the result with a high-temperature series, run

```julia
include("examples/thermal_state.jl")
```

The [performance suite](benchmarks/README.md) runs a case from each example.
The [CPU baseline](benchmarks/baseline.md) records timings after warm-up,
allocation counts, allocated memory and the machine used.

### Physics tutorials

- **[IBM Eagle](examples/ibm_eagle.jl)** -- simulate Figure 4b of Kim et al. with 127 qubits and 20 Trotter steps
- **[2D Bose–Hubbard expansion](examples/bose_hubbard_expansion.jl)** -- follow two bosons released from the centre of a square lattice
- **[3D Heisenberg quench](examples/heisenberg_quench.jl)** -- evolve a Néel state in a static random field
- **[2D quantum scrambling](examples/scrambling.jl)** -- measure the spreading front of a Pauli operator

Try `julia --project=. examples/ibm_eagle.jl 8 eagle.svg` for a quick comparison with IBM's measurements.
To reproduce the [full plot](docs/src/ibm_eagle.svg), run `julia --project=. examples/ibm_eagle.jl 8,16,32,64 eagle.svg`.

### Algorithm examples

- **[Boundary MPS](examples/boundarymps.jl)** -- compare one- and two-site observables with BP and exact contraction
- **[Loop corrections](examples/loopcorrections.jl)** -- measure the effect of short loops on the BP norm estimate
- **[Thermal state](examples/thermal_state.jl)** -- compare imaginary-time evolution of a honeycomb Heisenberg magnet with a high-temperature expansion

### Heisenberg Picture

You can also work directly in the Heisenberg picture, representing a many-body operator as a TNS with two indices per site.

```julia
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: noprime, setindex_preserve!

# Start with the Z operator on a single site vz, identity elsewhere
g = grid((3, 3))
vz = (2, 2)
s = siteinds("S=1/2", g; inds_per_site = 2)
ψI = identity_tensornetworkstate(ComplexF64, g, s)
ψ0 = copy(ψI)
setindex_preserve!(ψ0, noprime(ψ0[vz] * op("Z", s[vz][1])), vz)
```

The [scrambling tutorial](docs/src/scrambling.md) shows how to apply gates to the row and column indices and measure the spread of a local operator.

## Relevant Literature

Helpful reading for understanding the algorithms and the kind of simulations the library has been used for:
- J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)
- J. Tindall, M. Fishman, E. M. Stoudenmire, and D. Sels, "Efficient Tensor Network Simulation of IBM's Eagle Kicked Ising Experiment," PRX Quantum **5**, 010308 (2024). [Link](https://journals.aps.org/prxquantum/abstract/10.1103/PRXQuantum.5.010308)
- G. Evenbly, N. Pancotti, A. Milsted, J. Gray, and G. K.-L. Chan, "Loop series expansions for tensor networks," Physical Review Research **8**, 013245 (2026). [Link](https://doi.org/10.1103/vqks-cr6x)
- J. Tindall, A. F. Mello, M. Fishman, E. M. Stoudenmire, and D. Sels, "Dynamics of disordered quantum systems with two- and three-dimensional tensor networks," Science **392**, 868 (2026). [Link](https://doi.org/10.1126/science.adx2728)
- M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)
- G. Woolls, S. Jahanbani, A. Pashikanti, M. T. Fishman, J. Tindall, and M. P. Zaletel, "Matrix Product Belief Propagation," arXiv:2609.05598 (2026). [Link](https://arxiv.org/abs/2609.05598)

If you use this library in your research, please cite at minimum either:
- M. S. Rudolph and J. Tindall, "Simulating and sampling from quantum circuits with 2D tensor networks," npj Quantum Information (2026). [Link](https://doi.org/10.1038/s41534-026-01372-2)

or
- J. Tindall and M. Fishman, "Gauging tensor networks with belief propagation," SciPost Physics **15**, 222 (2023). [Link](https://www.scipost.org/SciPostPhys.15.6.222)

## Upcoming Features
- Infinite tensor network states 

## Authors and Acknowledgements

The package is developed and maintained by Joseph Tindall ([JoeyT1994](https://github.com/JoeyT1994)), an Associate Research Scientist at the Center for Computational Quantum Physics, Flatiron Institute NYC. Manuel S. Rudolph ([MSRudolph](https://github.com/MSRudolph)) contributed to early versions in 2025 during a research stay at the Center for Computational Quantum Physics. We thank all the [contributors](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/graphs/contributors).

The package was strongly influenced by [ITensorNetworks](https://github.com/ITensor/ITensorNetworks.jl), a general tensor network package developed by Matt Fishman ([mtfishman](https://github.com/mtfishman)), Joseph Tindall ([JoeyT1994](https://github.com/JoeyT1994)) and others. The next generation of ITensorNetworks is currently being developed [here](https://github.com/ITensor/ITensorNetworksNext.jl). A quantum simulation package such as this will hopefully then be able to utilize many of its general features for working with tensor networks.

## Upgrading from v0.6 to v0.7

TNQS now uses `LabelledTensors.Tensor` for every state. If you passed a vector of dense
`ITensor`s to `TensorNetwork`, use `TNQS.TensorNetwork(TNQS.Tensor.(ts))`.
Call `TNQS.contract` and `TNQS.inner` on TNQS networks. For operations on individual
tensors, [import ITensors and convert them](#using-itensors). You can remove any
old `tensor_backend` setting from `LocalPreferences.toml`. Use the
[runtime selector](#choosing-a-tensor-backend) to change the library used
for contractions and decompositions.

Existing gate tuples, site aliases and `register_op!(...; sitedim = ...)` still work.
The spin tags remain `S=1/2` and `S=1`. If you override a spin site’s dimension
with a different value, the index now uses dimension-based lookup without a spin tag.

TNQS now uses FastSimpleGraphs. The old TNQS names such as `named_grid`,
`named_path_graph`, `NamedGraph`, `NamedEdge`, and `edge_color` remain aliases
for `grid`, `chain`, `Graph`, `Edge`, and `edge_coloring`. The `edge_color` keyword
to `truncate` still works. If you constructed graphs directly with NamedGraphs,
rebuild them with `Graph` using their vertex labels and endpoint pairs.

Edge coloring can change the order of bond updates. To reproduce a particular
order, pass the same `edge_groups` to `trotter_gates` and `truncate`.

For backend authors, `TensorInterface.factorize_svd` now returns
`(L, R, S, error)`. See the [tensor interface guide](docs/src/tensor_interface.md)
for the new conventions. Some state and cache types gained type parameters.
If you use Julia serialization, keep v0.6 available to read older files.

## Breaking changes in v0.6

Coming from v0.5, these need changes in user code:

| v0.5 | v0.6 |
|---|---|
| `truncate(ψ; alg = "boundarymps", maxdim, env_maxdim)`, `truncate(::BoundaryMPSCache; maxdim)` | `truncate(ψ; alg = "ctmrg", maxdim, env_maxdim)`: a full update of each bond in its CTMRG environment |
| `full_update(o, ψ, v⃗; envs, nfullupdatesweeps, apply_kwargs...)` | `full_update(o, ψ₁, ψ₂, envs; maxdim, cutoff, maxsweeps, …)` on the two tensors, returning them and diagnostics; for whole circuits, `apply_gates_full_update(circuit, ψ; maxdim, env_maxdim)` |
| `optimise_p_q`, `fidelity` (the boundary MPS full update's internals) | removed |
