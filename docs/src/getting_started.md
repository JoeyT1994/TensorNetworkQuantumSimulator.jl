# Getting Started

## Quick Start

Evolve a 5×5 transverse-field Ising model for 50 time steps, then measure its
energy and the magnetization at the center of the lattice.

```julia
using TensorNetworkQuantumSimulator

g = named_grid((5, 5))
ψ = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")
H = Hamiltonian("TFI", g; J = 1.0, hx = 2.5)

dt = 0.01
gates = trotter_gates(H, siteinds(ψ), -im * dt)
ψ, errors = apply_gates(repeat(gates, 50), ψ; apply_kwargs = (; maxdim = 10))

energy = expect(ψ, H; alg = "bp")
mz = expect(ψ, ("Z", (3, 3)); alg = "bp")
```

## Step-by-step Walkthrough

### 1. Define the Geometry

Every simulation starts with a graph. Vertices represent qubits (or other local degrees of freedom) and edges represent pairs of sites that directly interact:

```julia
g = named_grid((5, 5))  # 5x5 square lattice
```

See [Graphs](graphs.md) for the full list of built-in lattice constructors.

### 2. Create a State

A `TensorNetworkState` is a tensor network representation of your wavefunction on the graph:

```julia
ψ = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")
```

The first argument sets the element type. The function `v -> "↑"` maps each vertex to a local state label. `"S=1/2"` specifies the site type, which determines the local Hilbert space dimension (2 for spin-1/2).

### 3. Define the Hamiltonian

The transverse-field Ising Hamiltonian adds `J ZᵢZⱼ` on every edge and `hx Xᵢ`
on every site. The signs of `J` and `hx` set the signs of those terms.

```julia
H = Hamiltonian("TFI", g; J = 1.0, hx = 2.5)
dt = 0.01
gates = trotter_gates(H, siteinds(ψ), -im * dt)
```

The default second-order step applies half of the field rotation, each ZZ
interaction once, then the remaining half of the field rotation. The ZZ
interactions commute. TNQS groups them by [edge color](graphs.md#Edge-Coloring)
so disjoint gates can share a BP environment.

See [Gate Application](gates.md) for custom Hamiltonians and circuits built
from individual gate tuples.

### 4. Apply Gates

The gates use the physical indices of `ψ`. Reuse them as long as those indices
stay the same. Here `maxdim` limits each virtual bond to dimension 10.

```julia
circuit = repeat(gates, 50)
apply_kwargs = (; maxdim = 10)
ψ, errors = apply_gates(circuit, ψ; apply_kwargs)
```

The returned `errors` vector contains the truncation error for each gate application.

### 5. Measure Observables

Pass the Hamiltonian to `expect` for the total energy, or a tuple for a local observable.

```julia
# Belief propagation (fast, works on any graph)
energy = expect(ψ, H; alg = "bp")
mz = expect(ψ, ("Z", (3, 3)); alg = "bp")

# Boundary MPS (more accurate, planar grid-like graphs)
sz_bmps = expect(ψ, ("Z", (3, 3)); alg = "boundarymps", env_maxdim = 10)

# CTMRG (accurate on any planar graph)
sz_ctm = expect(ψ, ("Z", (3, 3)); alg = "ctmrg", env_maxdim = 10)
```

See [Expectation Values](expectation_values.md) for more options including norms, inner products, and reduced density matrices.

### 6. Sample Bitstrings

Draw samples from the Born distribution defined by the state:

```julia
bitstrings = sample(ψ, 100; alg = "boundarymps", norm_env_maxdim = 10)
```

See [Sampling](sampling.md) for certified and directly certified sampling variants.

## Working with the BP Cache

For repeated operations (e.g. many Trotter steps), it is more efficient to wrap the state in a `BeliefPropagationCache` and reuse it:

```julia
ψ_bpc = update(BeliefPropagationCache(ψ))
ψ_bpc, errors = apply_gates(circuit, ψ_bpc; apply_kwargs)

# The cache already has messages — use them directly for expectations
mz = expect(ψ_bpc, ("Z", (3, 3)))

# Extract the underlying state when needed
ψ = network(ψ_bpc)
```

## Examples

See the [examples/](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/tree/main/examples) directory for complete worked examples:

- **2D Ising dynamics** (`2dIsing_dynamics.jl`) — time evolution on a square lattice
- **3D Ising dynamics** (`3dIsing_dynamics.jl`) — time evolution on a periodic 3D cubic lattice
- **Heavy-hex Ising dynamics** (`heavyhexIsing_dynamics.jl`) — evolution, measurement, and sampling
- **Heisenberg picture** (`2dIsing_dynamics_Heisenbergpicture.jl`) — operator evolution in the Pauli basis
- **Boundary MPS** (`boundarymps.jl`) — comparing BP, boundary MPS, and exact contraction
- **Loop corrections** (`loopcorrections.jl`) — improving BP norm estimates
- **Hexagonal Heisenberg thermal state** (`hexagonal_heisenbergmodel_thermalstate.jl`) — finite-temperature imaginary-time evolution and free energy density
