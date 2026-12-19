# Expectation Values

![Expectation values and reduced density matrices](expectation_and_rdm.svg)

## Computing Expectation Values

The `expect` function computes expectation values of local observables from a `TensorNetworkState` using belief propagation [[Tindall2023]](index.md#references), boundary MPS [[Rudolph2026]](index.md#references), corner transfer matrix renormalization group (CTMRG), or exact contraction.

### Observable Format

Observables are specified as tuples with 2 or 3 elements:

```
(operator, vertices)
(operator, vertices, coefficient)
```

- **`operator`** can be a full name such as `"Sz"` on one vertex. On several vertices, use one character per vertex (`"ZZ"` means ``Z \otimes Z``) or a vector of names such as `["Sx", "Sy"]`.
- **`vertices`**: A single vertex, a `Vector` of vertices, or a `NamedEdge` (which expands to its two endpoints). Vertices must match the vertex type of your graph (e.g. `(3, 3)` for a 2D grid) and align with the number of operators passed.
- **`coefficient`** (optional): A scalar multiplier, defaults to `1`.

```julia
# Single-site: ⟨Z⟩ at vertex (3,3)
("Z", (3, 3))

# Two-site correlator: ⟨Z⊗Z⟩ using a string with one character per site
("ZZ", [(3, 3), (3, 4)])

# Two-site with explicit vector of operator strings
(["Z", "Z"], [(3, 3), (3, 4)])

# Two-site via a NamedEdge (expands to src and dst)
("ZZ", NamedEdge((3, 3) => (3, 4)))

# With a coefficient: 0.5 * ⟨Z⟩
("Z", (3, 3), 0.5)
```

To measure multiple observables at once, pass a `Vector` of tuples. This avoids redundant cache construction when no cache is available — `expect` builds the cache once and evaluates all observables against it.

```julia
observables = [("Z", [v]) for v in vertices(g)]
sz_all = expect(ψ, observables; alg = "bp")
```

Pass a [`Hamiltonian`](@ref) to get the sum of its terms. On a square grid,
boundary MPS measures horizontal and vertical bonds in separate batches and
counts each on-site term once. A vector of observables still needs a single
partition direction.

```julia
H = Hamiltonian("Heisenberg", g; J = 1)
E = expect(ψ, H; alg = "boundarymps", env_maxdim = 16)
```

### Examples

```julia
# Single-site observable with BP
sz = expect(ψ, ("Z", (3, 3)); alg = "bp")

# Two-site correlator with BP
szz = expect(ψ, ("ZZ", [(3, 3), (3, 4)]); alg = "bp")

# Multiple observables at once with BP
observables = [("Z", [v]) for v in vertices(g)]
sz_all = expect(ψ, observables; alg = "bp")
```

### Algorithm Options

```julia
# Belief propagation (works on any graph, fast, approximate on loopy graphs)
sz = expect(ψ, ("Z", (3, 3)); alg = "bp")

# Boundary MPS (planar grid-like graphs, more accurate, adjustable precision with env_maxdim)
sz = expect(ψ, ("Z", (3, 3)); alg = "boundarymps", env_maxdim = 16)

# CTMRG (any planar graph, single-site or nearest-neighbor observables, adjustable via env_maxdim)
sz = expect(ψ, ("Z", (3, 3)); alg = "ctmrg", env_maxdim = 16)

# Exact contraction of the tensor network (only feasible for small systems)
sz = expect(ψ, ("Z", (3, 3)); alg = "exact")
```

### Using Caches Directly

If you already have an updated `BeliefPropagationCache` (e.g. from `apply_gates`), `BoundaryMPSCache`, or `CTMRGCache`, pass it directly to avoid redundant cache construction:

```julia
ψ_bpc = BeliefPropagationCache(ψ)
ψ_bpc = update(ψ_bpc)
sz = expect(ψ_bpc, [("Z", [(3, 3)])])
```

## Norms, Inner Products, and Reduced Density Matrices

The same contraction backends (`"exact"`, `"bp"`, `"boundarymps"`, `"ctmrg"`, and `"loopcorrections"` for norms and overlaps) are supported for norms, inner products, and reduced density matrices:

```julia
using LinearAlgebra

# Squared norm and norm
nsq = norm_sqr(ψ; alg = "bp")
n = norm(ψ; alg = "bp")

# Loop-corrected norm estimate on loopy graphs
nsq_lc = norm_sqr(ψ; alg = "loopcorrections", max_configuration_size = 4)

# Normalize the state (currently supported with alg = "bp")
ψ = normalize(ψ; alg = "bp")

# Inner product ⟨ψ|ϕ⟩ between two states on the same graph and site indices
ip = inner(ψ, ϕ; alg = "boundarymps", env_maxdim = 16)

# Reduced density matrix on a subset of vertices (normalized to unit trace by default)
ρ = reduced_density_matrix(ψ, [(3, 3), (3, 4)]; alg = "bp")
```
