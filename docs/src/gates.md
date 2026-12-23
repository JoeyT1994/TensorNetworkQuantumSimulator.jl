# Gate Application

## Building Circuits

A circuit is a vector of gate tensors or tuples. Use `(name, vertices)` for a
fixed gate and `(name, vertices, parameter)` for a rotation. For a gate with
several parameters, pass a tuple, e.g. `("xx_plus_yy", edge, (θ, β))`.

Here is one transverse-field Ising step written out by hand. Each `Rx` applies
half the field rotation. Each `Rzz` applies one full bond rotation.

```julia
using TensorNetworkQuantumSimulator

g = grid((5, 5))
J, hx, dt = -1, 0.5, 0.02
field = [("Rx", [v], hx * dt) for v in vertices(g)]
bonds = [("Rzz", e, 2 * J * dt) for group in edge_coloring(g) for e in group]
circuit = [field; bonds; field]
```

### Circuits from qiskit (OpenQASM)

Circuits written in qiskit or exported as OpenQASM 2 convert to a `Circuit` containing the declared qubits and gate list with `circuit_from_qasm` (or `circuit_from_qiskit` for Qiskit.jl circuits). See [Circuits from Qiskit](qiskit.md).

### Edge Coloring

Use [`edge_coloring(g)`](graphs.md#Edge-Coloring) to group gates on disjoint bonds.
Pass a second argument to request a particular number of groups. See
[Edge Coloring](graphs.md#Edge-Coloring) for how the groups are chosen.

## Hamiltonians and time evolution

Build the same step from a Hamiltonian, then reuse the Hamiltonian to measure
the energy. Pass `siteinds(ψ)` so the gates act on the physical indices of
the state you plan to evolve.

```julia
using TensorNetworkQuantumSimulator

g = grid((5, 5))
ψ = zerostate(g)
H = Hamiltonian("TFI", g; J = -1, hx = 0.5)
gates = trotter_gates(H, siteinds(ψ), -0.02im)
ψ, errors = apply_gates(gates, ψ; apply_kwargs = (; maxdim = 16))
E = expect(ψ, H; alg = "bp")
```

Here each bond contributes `-ZᵢZⱼ` and each site contributes `0.5 Xᵢ`. The default
second-order step applies half the field, each ZZ gate once, then the other half
of the field. The ZZ terms commute even when they share a site.

`trotter_gates` automatically colors just the bonds in the Hamiltonian.
To reuse a coloring, set `groups = edge_coloring(g)` once and pass
`edge_groups = groups` to `trotter_gates` or [`truncate`](@ref TensorNetworkQuantumSimulator.truncate).
For noncommuting bonds the group order affects the Trotter approximation.

```julia
H = Hamiltonian("XYZ", g; Jx = 1, Jy = 0.8, Jz = 1.2)
H += ("Sz", (3, 3), 0.1)  # local field at the centre
```

XYZ, XXZ and Heisenberg use spin operators. For spin 1/2, `Sx = X/2`, so
`SxᵢSxⱼ = XᵢXⱼ/4`. Couplings and fields can also vary across the graph,
as in `Hamiltonian("TFI", g; J = e -> randn(), hx = v -> 0.1 * first(v))`.

For a custom model, start from `Hamiltonian(g)` and add terms using the
[observable notation](expectation_values.md). For example, this gives the
same hopping term as `Hamiltonian("BoseHubbard", g; J = 1)`.

```julia
s = siteinds("Boson", g; nmax = 4)
H = Hamiltonian(g)
for e in edges(g)
    push!(H, (["Adag", "A"], e, -1))
    push!(H, (["A", "Adag"], e, -1))
end
gates = trotter_gates(H, s, -0.02)  # imaginary time
```

Both hopping terms on each bond are added before exponentiation. You can reuse
the gates in [`apply_gates`](@ref) and [`apply_gates_full_update`](@ref) while
the physical indices stay the same. Gate generation supports on-site and
nearest-neighbour terms with one physical index per vertex.

```@docs
Hamiltonian
trotter_gates
```

## Applying Gates

Apply gates to a `TensorNetworkState` or a `BeliefPropagationCache`:

```julia
apply_kwargs = (; maxdim = 10, cutoff = 1e-10, normalize_tensors = true)

# Apply to a TensorNetworkState (constructs a BP cache internally)
ψ, errors = apply_gates(circuit, ψ; apply_kwargs)

# Apply to a BeliefPropagationCache (reuses existing messages)
ψ_bpc = update(BeliefPropagationCache(ψ))
ψ_bpc, errors = apply_gates(circuit, ψ_bpc; apply_kwargs)
```

### Keyword Arguments

- `apply_kwargs` controls the local SVD and normalization.
  - `maxdim` caps the number of singular values kept on a bond.
  - `cutoff` sets a target for the fraction of squared singular values discarded. The error can exceed this target when `maxdim` is too small.
  - `normalize_tensors` normalizes each updated tensor by default. Pass `false` to preserve the amplitude, including when an operator can annihilate the state.
- `cache_update_kwargs` controls the initial BP environment and later sweeps.
- `batched` batches disjoint two-site gates and BP sweeps by default on CUDA. To choose the BP schedule independently, set `batched` inside `cache_update_kwargs`. See [GPU Support](advanced.md#GPU-Support).
- `update_cache` defaults to `true`. BP runs before a two-site gate touches a site already updated since the last sweep, and once at the end. With `false`, each two-site gate still updates the messages on its own bond.

### Return Values

`apply_gates` returns the updated state or cache and one error per gate.
Each error is the discarded weight divided by the total weight in that
local SVD. Single-site gates have zero truncation error. The product
`prod(1 .- errors)` estimates the fidelity without giving a general bound.

If singular values 7 through 10 are equal, `maxdim = 8` keeps just two of
the four corresponding directions. Serial and batched calculations can
choose different directions with the same error. For a Hubbard model that
conserves the number of each spin, choose `symmetry = "fU1xfU1"` to distinguish
more sectors. In this example, increasing `maxdim` to 10 also gives the full
group room to fit.

## Simple Update Algorithm

![Simple update algorithm](simple_update.svg)

Under the hood, each two-site gate is applied via the _simple update_ algorithm [[Jiang2008]](index.md#references) [[Tindall2024]](index.md#references):

1. Gauge the state locally using the square roots of the BP environment messages.
2. Perform a QR decomposition to efficiently isolate the two `R` tensors.
3. Apply the gate.
4. Perform an SVD and truncate the singular values to the desired bond dimension.
5. Multiply the `Q` tensors back in and ungauge the state with the inverse square root messages.
6. Update the BP messages (both directions) on the affected bond with the singular value matrix `S`.

Single-site gates are applied by direct contraction with the site tensor (no truncation needed). If the gate is unitary the BP messages will be unchanged.

## Full Update Algorithm

On planar graphs, two-site gates can instead be applied by the _full update_: each bond is truncated to maximise the fidelity of the result in a CTMRG environment of the bond, which accounts for the loops of the network that the BP environment of simple update leaves out. It costs more per gate, but stays accurate for longer in an evolution.

```julia
# maxdim: bond dimension of the state; env_maxdim: bond dimension of the CTMRG environment
ψ, diagnostics = apply_gates_full_update(circuit, ψ; maxdim = 4, env_maxdim = 16)

# or carry the CTMRG environment between calls, e.g. to measure between Trotter steps
cache = CTMRGCache(ψ, 16)
for step in 1:nsteps
    cache, diagnostics = apply_gates_full_update(trotter_step, cache; maxdim = 4)
    cache = update(cache; maxiter = 100)
    z = expect(cache, [("Z", [v]) for v in vertices(ψ)])
end
```

For each two-site gate:

1. QR-decompose each of the two tensors to isolate a small `R` tensor carrying its physical leg and the shared bond, and contract the CTMRG environment with the `Q` tensors into a reduced environment `N` acting on the two `R`s.
2. Make `N` Hermitian and positive definite: negative eigenvalues are set to zero and all of them are raised by a small relative amount, so no direction of the bond drops out of the objective.
3. Gauge the `R` tensors with the square roots of the environment of each leg, which conditions the optimisation.
4. Apply the gate, start from the truncated SVD and sweep, solving for one tensor with the other fixed, until the fidelity in the environment settles.
5. Balance the bond with an SVD, undo the gauge and multiply the `Q` tensors back in.

The environment is updated before any two-site gate that acts on a tensor changed since the last update, so a layer of gates on disjoint bonds shares one environment. With the default `cutoff = nothing`, a gate whose bond can hold the result without truncation (as while bonds grow from a product state) is applied exactly, with no environment. A gate whose environment is unhealthy (its `negativity` or `nonhermiticity` above the thresholds in `health`) is applied by a plain truncated SVD instead.

`diagnostics` has an entry for each two-site gate, including its `fidelity` in the environment (`NaN` if it fell back to the plain SVD), the `negativity` and `nonhermiticity` of `N`, the number of `sweeps`, and whether it used an `environment` and whether it fell back (`fallback`). The product of the fidelities estimates the fidelity accumulated over the circuit; as each is local to its environment, it tends to overestimate the global one.

Truncation by full update is also available as `truncate(ψ; alg = "ctmrg", maxdim, env_maxdim)`.

!!! note "Choosing env_maxdim"
    The accuracy of the environment is set by `env_maxdim`, which has to grow with `maxdim`: at a fixed `env_maxdim`, increasing `maxdim` stops helping once the environment can no longer resolve the bonds.

## Supported Gates

All parameterised gates follow the qiskit convention. The canonical names below
are case-sensitive; the **Alias** column gives the qiskit-style lowercase name
that is also accepted, where a qiskit equivalent exists. Gates without a qiskit
equivalent are marked `—`.

### One-qubit Gates

| Gate | Alias | Parameters | Description |
|------|-------|------------|-------------|
| `"I"` | `"i"`, `"id"` | -- | Identity |
| `"X"`, `"Y"`, `"Z"` | `"x"`, `"y"`, `"z"` | -- | Pauli gates |
| `"H"` | `"h"` | -- | Hadamard |
| `"S"`, `"Sdg"`, `"T"`, `"Tdg"` | `"s"`, `"sdg"`, `"t"`, `"tdg"` | -- | Phase gates by π/2 and π/4, and their inverses |
| `"SX"`, `"SXdg"` | `"sx"`, `"sxdg"` | -- | Square root of X, and its inverse |
| `"P"`, `"U1"` | `"p"`, `"u1"` | θ | Phase gate |
| `"Rx"`, `"Ry"`, `"Rz"` | `"rx"`, `"ry"`, `"rz"` | θ | Pauli rotation |
| `"R"` | `"r"` | (θ, ϕ) | Rotation by θ about the axis cos(ϕ) X + sin(ϕ) Y |
| `"U"`, `"U3"` | `"u"`, `"u3"` | (θ, ϕ, λ) | General single-qubit gate |
| `"U2"` | `"u2"` | (ϕ, λ) | `U(π/2, ϕ, λ)` |

### Two-qubit Gates

The first vertex of a controlled gate is the control.

| Gate | Alias | Parameters | Description |
|------|-------|------------|-------------|
| `"CNOT"`, `"CX"` | `"cnot"`, `"cx"` | -- | Controlled-X (qiskit name is `"cx"`; `"cnot"` is a convenience alias) |
| `"CY"`, `"CZ"`, `"CH"` | `"cy"`, `"cz"`, `"ch"` | -- | Controlled-Y / Z / H |
| `"CS"`, `"CSdg"`, `"CSX"` | `"cs"`, `"csdg"`, `"csx"` | -- | Controlled-S / S† / √X |
| `"CRx"`, `"CRy"`, `"CRz"` | `"crx"`, `"cry"`, `"crz"` | θ | Controlled Pauli rotation |
| `"CPHASE"`, `"CU1"` | `"cp"`, `"cu1"` | θ | Controlled phase (qiskit name is `"cp"`) |
| `"CU3"` | `"cu3"` | (θ, ϕ, λ) | Controlled `U(θ, ϕ, λ)` |
| `"CU"` | `"cu"` | (θ, ϕ, λ, γ) | Controlled `e^{iγ} U(θ, ϕ, λ)` |
| `"SWAP"`, `"iSWAP"` | `"swap"`, `"iswap"` | -- | SWAP / iSWAP |
| `"DCX"` | `"dcx"` | -- | Double CNOT: CX from the first vertex, then from the second |
| `"ECR"` | `"ecr"` | -- | Echoed cross-resonance |
| `"√SWAP"`, `"√iSWAP"` | `"√swap"`, `"√iswap"` | -- | Square-root SWAP variants (no qiskit equivalent) |
| `"Rxx"`, `"Ryy"`, `"Rzz"` | `"rxx"`, `"ryy"`, `"rzz"` | θ | Pauli-pair rotations |
| `"Rzx"` | `"rzx"` | θ | `exp(-iθ/2 Z⊗X)`, Z on the first vertex |
| `"xx_plus_yy"`, `"xx_minus_yy"` | `"xx_plus_yy"`, `"xx_minus_yy"` | (θ, β) | qiskit's `XXPlusYYGate` and `XXMinusYYGate` |
| `"Rxxyy"`, `"Rxxyyzz"` | — | θ | XX+YY and XX+YY+ZZ rotations (no qiskit equivalent) |

Gates on three or more qubits are not supported: decompose them into one- and two-qubit gates first.

### Custom Gates

There are two paths for using a gate that isn't in the built-in registry, depending on whether the gate is one-off or reusable.

#### Path 1: Pass gate tensors directly

For a one-off gate, register its matrix with [`register_op!`](@ref) (first site most significant), build the gate tensor with [`op`](@ref) on the site indices, and pass the tensors to `apply_gates`:

```julia
s = siteinds(ψ)
register_op!("MyGate", my_nn_gate; nsites = 2)
gate = op("MyGate", only(s[v1]), only(s[v2]))
ψ, errors = apply_gates([gate], ψ; apply_kwargs)
```

#### Path 2: Register a named gate

For a gate you'll reuse repeatedly, register it once and then use the tuple form like any built-in. Two steps:

1. Register the matrix with [`register_op!`](@ref): a function of the gate's keyword arguments returning the `4 × 4` (two-site) or `2 × 2` (one-site) matrix, in the basis where the first site is the most significant (`kron(A, B)` is `A` on the first site, `B` on the second).
2. Call [`register_gate!`](@ref) to tell the dispatcher which keyword arguments your operator accepts.

```julia
# 1. Define the matrix (the "physics" part)
register_op!("FSim", (; θ, ϕ) -> [
    1 0 0 0
    0 cos(θ) -im*sin(θ) 0
    0 -im*sin(θ) cos(θ) 0
    0 0 0 exp(-im * ϕ)
]; nsites = 2)

# 2. Register the dispatch info (the "name → kwargs" part)
register_gate!("FSim"; paramkeys = (:θ, :ϕ))

# 3. Use it in circuits like any built-in
circuit = [("FSim", [v1, v2], (π/4, π/8))]
ψ, _ = apply_gates(circuit, ψ)
```

The keyword arguments map as:

- `paramkeys = (:θ, :ϕ)` — names of the kwargs your operator expects, in the order they appear in the circuit-tuple parameter. For a single-parameter gate, use a 1-tuple like `(:θ,)`.
- `opname = "FSim"` — defaults to the gate name; override if your circuit-level name should differ from the name the operator is registered under.

Parameters are forwarded to the operator unchanged.

To add a qiskit-style alias for your gate (so e.g. `"fsim"` resolves to `"FSim"`), call [`register_alias!`](@ref):

```julia
register_alias!("fsim", "FSim")
```

!!! note "Persistence"
    `register_gate!` and `register_alias!` mutate an in-memory dictionary and only persist for the current Julia session. To re-register on every startup, put the calls at the top of your script, or in your downstream package's `__init__()` function.

!!! note "Built-ins are locked"
    The gates listed in the tables above are protected: `register_gate!` and `unregister_gate!` both refuse to operate on a built-in name. You can freely add new gates and aliases, and overwrite gates you registered yourself, but the library's own canonical entries cannot be mutated through this API.
