# Tensor Interface

Version 0.7 uses ITensors.jl for dense, ungraded simulations. To add a local
basis, state or operator, use the [site registry](states.md). This page covers
the interface for contributors working on tensor operations.

```@docs
TensorNetworkQuantumSimulator.TensorInterface
```

```@meta
CurrentModule = TensorNetworkQuantumSimulator.TensorInterface
```

## A two-site split

The order of the indices specifies how a tensor is read as a matrix. The left
indices of a split are its row indices. In this example the rank-one
approximation keeps the singular value 3 and drops 1.

```jldoctest
julia> using TensorNetworkQuantumSimulator: TensorInterface as TI

julia> i, j = TI.new_index(2), TI.new_index(2);

julia> t = TI.from_array([3.0 0.0; 0.0 1.0], (i, j));

julia> L, R, S, err = TI.factorize_svd(t, [i]; maxdim = 1, ortho = "none");

julia> TI.matrix(L * R, [i], [j]) ≈ [3.0 0.0; 0.0 0.0]
true

julia> TI.diagonal(S) ≈ [3.0] && err ≈ 1 / 10
true
```

## Indices and tensors

`src/Backends/Backends.jl` selects the backend and binds `Tensor` and `Index`.
Use these types for collections. A network can contain tensors of different
ranks and a complex gate can change their scalar type. Use `scalartype(t)`
for numbers and `datatype(t)` for storage adaptation.

| Task | Interface |
| --- | --- |
| Create indices | `new_index(d; tags)` creates a space. `sim(i)` makes a fresh index with the same space. `directsum(i, j)` builds a summed bond. |
| Inspect indices | `inds`, `commoninds` and `uniqueinds` find legs. `dim`, `plev` and `tags` describe them. `isgraded` detects symmetry sectors. |
| Change labels | `prime` and `noprime` change prime levels. `replaceind` and `replaceinds` relabel compatible legs. |
| Construct tensors | `from_array(A, legs)` copies data in leg order. `from_array(A, outs, ins)` puts outputs first. Other constructors include `random_tensor`, `onehot` and `delta`. |
| Combine bonds | `directsum(a => i, b => j)` returns the sum and its new bond. |
| Contract | `A * B` contracts common indices. `contract(ts; sequence)` contracts a collection. With `sequence = nothing` the backend chooses the order. `scalar` extracts the final number. |
| Apply a map | `apply(o, t)` contracts the input legs of `o` with `t` and removes the output primes. |
| Transform diagonals | `map_diag(f, t)` applies `f` to diagonal entries. `dense(t)` expands structured storage. |

Use `dag(t)` to build a bra. For the adjoint of a linear map, specify the
codomain with `dag(t, codomain)`. Both give the same result on the current
backend. Contracting an isometry with its map adjoint over the codomain
gives the identity on the input space.

```@docs
same_space
```

## Factorization and truncation

Use Julia's `qr`, `svd` and `eigen` when their ordinary factorizations suffice.
Gate updates use `factorize_svd` for two factors and their diagnostics.
CTMRG uses `truncated_svd` for the three factors independently.

```@docs
factorize_svd
truncated_svd
truncation_strategy
TruncationStrategy
kept_count
```

## Device placement

`matrix(t, rows, cols)` and `diagonal(t)` keep the data on the device of `t`.
Use `to_cpu` explicitly when a CPU routine needs the result. For example,
sampling transfers only the local probabilities to the CPU. Full update
transfers the reduced tensors and uses `adapt_like(ref, t)` to put the
updated factors back on the device of `ref`.

When `safe_eigen` needs higher precision it calls `eigen_input(t, T)`.
The default calls `to_cpu(t, T)`. A backend can specialize `eigen_input`
to promote on the device when that is faster.

Reading a matrix or diagonal leaves the tensor's symmetry sectors intact.
The returned array contains only the numerical values. The ITensors backend
rejects graded inputs to `truncated_svd` because its replacement bonds
would lose the sector labels.

```@docs
to_cpu
matrix
diagonal
```

## Optional kernels

A backend can fuse the contraction of a ket, its bra and the incoming messages
or the environment and QR steps of a simple update. Return `nothing` for an
unsupported layout to use the generic tensor operations.
The workspace belongs to the current scope. Returned tensors must remain valid
after the next kernel call.

```@docs
fused_norm_message
fused_norm_scalar
fused_gauged_qr
with_kernel_workspace
```
