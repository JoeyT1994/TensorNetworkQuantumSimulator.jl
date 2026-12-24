# Tensor Networks

![Tensor network types](tensor_network_types.svg)

TensorNetworkQuantumSimulator provides two core types, `TensorNetworkState` and `TensorNetwork`, both subtypes of `AbstractTensorNetwork`. They share the same graph-based interface but differ in that `TensorNetworkState` carries physical (site) indices — representing a quantum wavefunction ``|\psi\rangle`` — while `TensorNetwork` does not, representing a scalar quantity. See [Graphs](graphs.md) for how to define the underlying graph.

## TensorNetwork

A `TensorNetwork` is the simpler of the two types: a collection of tensors living on the vertices of a graph, connected by shared (virtual) indices along the edges. Contracting all tensors produces a single scalar value.

```julia
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator.TensorInterface: new_index, random_tensor
using Dictionaries: Dictionary

i, j = new_index(2), new_index(2)
t_a, t_b, t_c = random_tensor(Float64, [i]), random_tensor(Float64, [i, j]), random_tensor(Float64, [j])
# Construct from a dictionary of tensors (graph is inferred from shared indices)
tn = TensorNetwork(Dictionary(["a", "b", "c"], [t_a, t_b, t_c]))

# Contracts to a scalar
z = contract(tn; alg = "exact")

# Random tensor network with graph-specified connectivity and given bond dimension
g = grid((3, 3))
tn = random_tensornetwork(Float64, g; bond_dimension = 4)

# Should return a scalar
z = contract(tn; alg = "exact")
```

`TensorNetwork` is a useful type for representing objects like classical partition functions or the solutions to counting problems where you don't need the concept of a physical site index.

The library ships with a built-in constructor for the classical Ising-model partition function on an arbitrary graph. Contracting it yields ``Z(β) = \sum_{\{σ\}} \exp(β \sum_{(u,v)} J_{uv}\, σ_u σ_v)``:

```julia
g = grid((4, 4))
β = 0.4
Z_tn = ising_partitionfunction(g, β)              # uniform J = 1
Z = contract(Z_tn; alg = "bp")                    # approximate via belief propagation

# Anisotropic couplings: pass a Dictionary keyed by edges
Js = Dictionary(edges(g), [isodd(src(e)[1]) ? 1.0 : 0.5 for e in edges(g)])
Z_tn = ising_partitionfunction(g, β; Js)
```

## TensorNetworkState

A `TensorNetworkState` extends `TensorNetwork` by additionally storing **site indices** — a vector of them per vertex — that represent the physical (local) degrees of freedom. This is the type we expect users to use most often, as it represents a quantum state ``|\psi\rangle`` on a lattice. The typical use case is one site index per vertex, but there is full flexibility here.

### Product States

```julia
# All qubits (spin half) pointing up (bond dimension 1)
ψ = tensornetworkstate(v -> "↑", g, "S=1/2")

# Specify element type (ComplexF32 for GPU-friendly single precision)
ψ = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")

# Spatially varying initial state
ψ = tensornetworkstate(v -> isodd(sum(v)) ? "↑" : "↓", g, "S=1/2")

# Pass site indices you constructed directly
s = siteinds("S=1/2", g)
ψ = tensornetworkstate(ComplexF64, v -> "↑", g, s)
```

The function `v -> "↑"` maps each vertex to a local state label. The site type string (e.g. `"S=1/2"`) determines the local Hilbert space dimension. Product states have bond dimension 1.

### Random States

```julia
# Random state with specified bond dimension
ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension = 4)

# With explicit site indices
s = siteinds("S=1/2", g)
ψ = random_tensornetworkstate(ComplexF64, g, s; bond_dimension = 8)
```

Random states are useful for testing and benchmarking.

### Toric Code Ground State

For benchmarking and exploration of topologically ordered states, the library provides an exact bond-dimension-2 representation of Kitaev's toric code ground state on an `n × n` torus:

```julia
ψ = toriccode_groundstate(4)                      # 4 × 4 torus, S=1/2 sites by default

# Or supply your own site indices (one qubit per vertex of a periodic n × n grid)
g = grid((4, 4); periodic = true)
s = siteinds("S=1/2", g)
ψ = toriccode_groundstate(4, s)
```

The returned state lives on a periodic square lattice (qubits on vertices, not edges) and has bond dimension 2 by construction.

## More Complex Site Index Structures

Each vertex in a `TensorNetworkState` stores a vector of site indices.
The standard constructors create one index per vertex. Several indices can
share a vertex in these cases.

- A density matrix or a Heisenberg operator has a ket and a bra index at each site.
- A single tensor can group several spins or bosonic modes.

### Custom Multi-Index States

To construct a state with multiple identical physical indices per vertex (e.g. ket and bra legs for a density matrix or Heisenberg operator), pass `inds_per_site` to `siteinds`:

```julia
# Two spin-1/2 indices per vertex (ket and bra)
s = siteinds("S=1/2", g; inds_per_site = 2)
ψ = random_tensornetworkstate(ComplexF64, g, s; bond_dimension = 4)

# Access the site indices at a vertex
siteinds(ψ, (1, 1))  # two indices
```

### Mixing site types

A dictionary can assign a different local basis to each vertex. This chain
alternates spin-1/2 sites with bosons of maximum occupation 3.

```jldoctest
julia> using TensorNetworkQuantumSimulator

julia> g = chain(4);

julia> s = siteinds("S=1/2", g);

julia> bosons = siteinds("Boson", g; nmax = 3);

julia> for v in (2, 4)
           s[v] = bosons[v]
       end

julia> ψ = tensornetworkstate(v -> isodd(v) ? "Up" : "2", g, s);

julia> expect(ψ, ("N", 2); alg = "exact") ≈ 2
true
```

### Supported site types

Use [`siteinds`](@ref) to choose the local basis. The same operator or state name
can have different meanings on sites with the same dimension. For example,
`"0"` selects the middle basis vector for spin 1 and the vacuum for a boson.

| Site type | Aliases or parameters | Local dimension |
|-----------|-----------------------|-----------------|
| `"S=1/2"` | `"Qubit"`, `"SpinHalf"`, `"Spin1/2"` | 2 |
| `"S=1"` | `"Qutrit"`, `"Spin1"` | 3 |
| `"Spin"` | `S`, a nonnegative integer or half-integer | `2S + 1` |
| `"Boson"` | `nmax`, the maximum occupation number | `nmax + 1` |

For `"Boson"`, the occupation labels run from `"0"` (also `"Vacuum"`) to
`string(nmax)`. Use `"A"` and `"Adag"` for annihilation and creation, `"N"` for
occupation and `"N²"` (also `"N2"`) for its square. Applying `"Adag"` to a state
with `nmax` bosons gives the zero vector.

```julia
using TensorNetworkQuantumSimulator

g = chain(4)
s = siteinds("Boson", g; nmax = 3)
ψ = zerostate(g, s)
ψ, _ = apply_gates([op("Adag", only(s[2]))], ψ)
expect(ψ, ("N", 2); alg = "bp")  # 1
```

For `"Spin"`, the basis runs from `S` down to `-S`. Use `"Up"`, `"Dn"` or
a magnetic quantum number such as `"-1/2"`. The operators include `"S+"`,
`"S-"`, `"Sx"`, `"Sy"`, `"Sz"` and `"S²"`.

```julia
ψ = tensornetworkstate(v -> "-1/2", g, "Spin"; S = 3//2)
expect(ψ, ("Sz", 2); alg = "exact")  # -0.5
```

```@docs
siteinds
```

### Defining a site type

Use the same registration functions as the built-in sites. A fixed site can
use vectors and matrices directly.

```julia
register_site!("Atom"; dimension = 2)
register_state!("ground", [1, 0]; sitetype = "Atom")
register_state!("excited", [0, 1]; sitetype = "Atom")
register_op!("N", [0 0; 0 1]; sitetype = "Atom")

ψ = tensornetworkstate(v -> v == 2 ? "excited" : "ground", g, "Atom")
expect(ψ, ("N", 2); alg = "exact")  # 1
```

You can register a site type once and choose its dimension when you create the
sites. For a bosonic site, pass `dimension = (; nmax) -> nmax + 1` to
[`register_site!`](@ref), then set the maximum occupation number `nmax` in
[`siteinds`](@ref). For example, `nmax = 4` gives five occupations (0 through 4).
When you call `state` or `op`, TNQS reads the local dimension `d` from the site
index and passes it to the function you registered with [`register_state!`](@ref)
or [`register_op!`](@ref).

```@docs
register_site!
register_state!
register_op!
```

## Conserving a Charge

Site indices can carry a U(1) charge: 2Sz for spins and the particle number for bosons. Tensors then store
only the blocks that conserve it, and no approximation can mix sectors.

```julia
s = siteinds("S=1/2", g; symmetry = "U1")
ψ = tensornetworkstate(ComplexF64, v -> isodd(sum(v)) ? "↑" : "↓", g, s)
layer = [("Rxxyyzz", e, 0.1) for es in edge_coloring(g) for e in es]
ψ, errors = apply_gates(layer, ψ; apply_kwargs = (; maxdim = 16))
expect(ψ, ("XX", [(1, 1), (1, 2)]); alg = "bp")
```

Start with a connected graph and a product state in which every site has a definite charge. A gate that
does not conserve the charge, such as `Rx`, throws an error. An observable can
contain operators that change it: only the part that conserves the total contributes.

For CTMRG, use the default `projector = :svd` with charged states.
You can remove the charge labels with `drop_symmetry(ψ)` for spins or bosons.
Fermions need their labels to keep track of exchange signs.

The blocks have a fixed cost, so small bond dimensions are faster without them. To
give your own site type a charge, pass `charges = d -> [...]` to [`register_site!`](@ref).

```@docs
drop_symmetry
```

## Fermions

There are also fermionic sites. They always conserve at least the
fermion parity, and `symmetry` chooses more:

| Site | States | Operators | `symmetry` |
| --- | --- | --- | --- |
| `"Fermion"` | `"0"`, `"1"` | `N`, `C`, `Cdag` | `"fZ2"` (default), `"fU1"` |
| `"Electron"` | `"0"`, `"↑"`, `"↓"`, `"↑↓"` | `Cup`, `Cdagup`, `Cdn`, `Cdagdn`, `Nup`, `Ndn`, `N`, `NupNdn`, `Sz`, `S+`, `S-` | `"fZ2"` (default), `"fU1"`, `"fU1xfU1"` |

`"fZ2"` conserves the parity, `"fU1"` the number of fermions and `"fU1xfU1"` the
number of each spin.

```julia
g = grid((4, 4))
s = siteinds("Electron", g; symmetry = "fU1xfU1")
H = Hamiltonian("Hubbard", g; t = 1, U = 8)
gates = trotter_gates(H, s, -0.05)

# Start with alternating spins and evolve in imaginary time.
ψ = let state = tensornetworkstate(v -> isodd(sum(v)) ? "↑" : "↓", g, s)
    for _ in 1:50
        state, _ = apply_gates(gates, state; apply_kwargs = (; maxdim = 8))
    end
    state
end
expect(ψ, H; alg = "ctmrg", env_maxdim = 32)
expect(ψ, (["Cdagup", "Cup"], [(1, 1), (1, 2)]); alg = "bp")
```

Operators act in the order you write them, so `(["Cdagup", "Cup"], [v, w])` is
``c^\dagger_{v\uparrow} c_{w\uparrow}``, at any distance and without Jordan–Wigner strings. The
doubly occupied state is ``c^\dagger_\uparrow c^\dagger_\downarrow |0\rangle``. A single `C` changes the
parity, so it can only appear together with another one. `Hamiltonian("SpinlessFermions", g; t, V, μ)`
is the model for `"Fermion"` sites.

## Shared Interface

Both `TensorNetwork` and `TensorNetworkState` support useful operations for accessing information about them:

```julia
graph(tn)             # underlying Graph
vertices(tn)          # all vertices
neighbors(tn, v)      # neighboring vertices of v
edges(tn)             # all edges
tn[v]                 # directly access the tensor at vertex v
maxvirtualdim(tn)     # maximum bond dimension across all edges
scalartype(tn)        # element type of the tensors (e.g. ComplexF64)
datatype(tn)          # storage type (e.g. Array, CuArray)
virtualinds(tn, e)    # Indices connecting the tensors at tn[src(e)], tn[dst(e)]
is_tree(tn)           # Is the effective graph a tree? If yes, stick to BP exclusively as the contraction backend.

# Internal, not exported — import explicitly as TensorNetworkQuantumSimulator.setindex_preserve!
setindex_preserve!(tn, t, v) # Set the tensor at vertex v to t. Assumes graph structure unchanged
```

Additionally, `TensorNetworkState` provides:

```julia
siteinds(ψ)           # dictionary mapping vertices to their physical (site) indices
```

When working with caches, extract the underlying network with:

```julia
ψ = network(cache)    # extract TensorNetworkState (or TensorNetwork) from a cache
```

## Truncation

Reduce the bond dimension of a `TensorNetworkState` via belief propagation guided truncation:

```julia
ψ_truncated = truncate(ψ; alg = "bp", maxdim = 4, cutoff = 1e-10)
```

On planar graphs, `alg = "ctmrg"` (with `env_maxdim`) truncates each bond by a full update in its CTMRG environment instead, which is more accurate when the state has loop correlations.
