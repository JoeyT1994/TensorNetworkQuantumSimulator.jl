# Tensor Interface

LabelledTensors.jl provides dense, charge-conserving and fermionic tensors.
TNQS imports `Tensor`, `Index` and `TensorInterface` directly from that package.
A tensor created in either package can be used in the other without conversion.
To add a local basis, state or operator, use the [site registry](states.md).

```@docs
LabelledTensors
TensorNetworkQuantumSimulator.TensorInterface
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

## Choosing a tensor backend

TNQS uses LabelledTensors (LT) by default. The native backend reports
`:labelledtensors` and accepts `:lt` and the legacy selector `:fst`. To enable the other two libraries
in your simulation environment, run `pkg> add ITensors TensorKit` once.
You can also install just one. Importing a package leaves the choice unchanged.

```julia
using TensorNetworkQuantumSimulator
import ITensors, TensorKit
ψ = zerostate(chain(3))
set_tensor_backend!(:itensors)
ϕ, _ = apply_gates([("Ry", 1, 0.4), ("CNOT", [1, 2])], ψ)
z = with_tensor_backend(:tensorkit) do
    expect(ϕ, ("Z", 2); alg = "exact")
end
@assert tensor_backend() == :itensors
set_tensor_backend!(:labelledtensors)
```

| Choice | Dense contractions | Tensor SVD and QR |
| --- | --- | --- |
| `:labelledtensors` | LT labelled products and native fused kernels | LT with LinearAlgebra |
| `:itensors` | ITensor multiplication | ITensors |
| `:tensorkit` | TensorMap contractions | TensorKit |

TNQS owns the selector and loads its ITensors and TensorKit adapters on
demand. All three choices share LT storage, so an existing state needs no
conversion. For symmetric tensors LT handles charge fusion and fermionic
signs. TNQS passes each compatible matrix block to the selected library.
The truncation policy, network contraction order, ordinary array operations
and Hermitian eigenproblems stay the same.

The choice applies to TNQS algorithms and explicit calls to
`TensorNetworkQuantumSimulator.contract`. In the same scope, `a * b`,
`LabelledTensors.contract([a,b])` and `svd(a, rows)` on standalone
LabelledTensors still run their own implementations. Qualify `contract`
when importing both packages.

The optional backends use the general gate and message algorithms.
Leave `batched` unset or use `batched=false` with these backends. Explicit
`batched=true` requires LT. For CUDA workflows use LT with CUDA.jl.
Switching libraries does not transfer a state between CPU and GPU.

Use a scoped choice for concurrent calculations. A session default applies
to all tasks without an override. On Julia 1.10, explicitly select the
backend inside each newly spawned task.

```@docs
TensorNetworkQuantumSimulator.tensor_backend
TensorNetworkQuantumSimulator.set_tensor_backend!
TensorNetworkQuantumSimulator.with_tensor_backend
```

## Using ITensors

TNQS uses LabelledTensors.jl for simulations. If you want to use an ITensors
operation on part of a state, add ITensors to your simulation project once.

```julia
using Pkg
Pkg.add("ITensors")
```

Import both packages in either order. Julia loads the conversion methods
automatically. You can do this halfway through a calculation.

```julia
import TensorNetworkQuantumSimulator as TNQS
import ITensors as IT

ψ = TNQS.zerostate(TNQS.chain(2))
A = IT.ITensor(ψ[1])
s = IT.Index(only(TNQS.siteinds(ψ, 1)))

# Flip the first spin in ITensors and put it back into the TNQS state.
A = IT.apply(IT.op("X", s), A)
ψ[1] = TNQS.Tensor(A)
TNQS.expect(ψ, ("Z", 1); alg = "exact")  # -1
```

Each conversion copies the tensor data. You can edit `A` without changing
`ψ` until you assign the result back. `IT.Index(i)` and `TNQS.Index(j)`
preserve index IDs and prime levels, so separately converted neighbours
still share a bond. To import a whole chain in site order, use

```julia
B = IT.ITensor(ψ[2])
ϕ = TNQS.TensorNetworkState(TNQS.Tensor.([A, B]))
```

A few details matter when exchanging tensors.

- Use dense tensors without symmetry sectors. For a spin or boson state
  with conserved charges, call `TNQS.drop_symmetry(ψ)` first if you want
  a dense copy. Fermions need their charge labels for exchange signs.
- ITensors stores tags as a set. Conversion fails if ITensors would truncate
  a tag. TNQS identifies an index by its ID and prime level alone. If two
  ITensors indices differ only in their tags and must stay distinct, give
  one a fresh ID with `IT.sim` everywhere it occurs before converting.
- Replace the old `tensor_backend` preference in `LocalPreferences.toml`
  with the runtime selector above.

## Indices and tensors

LabelledTensors.jl defines the following two types.

```@docs
TensorNetworkQuantumSimulator.Index
TensorNetworkQuantumSimulator.Tensor
```

```@meta
CurrentModule = TensorNetworkQuantumSimulator.TensorInterface
```

Use `Index` and `Tensor` for collections. A network can contain tensors of different
ranks and a complex gate can change their scalar type. Use `scalartype(t)`
for numbers and `datatype(t)` for storage adaptation.

| Task | Interface |
| --- | --- |
| Create indices | `new_index(d; tags)` creates a space, with a charge of the given `symmetry` for every basis state if given `charges`. `sim(i)` makes a fresh index with the same space. `directsum(i, j)` builds a summed bond. |
| Inspect indices | `inds`, `commoninds` and `uniqueinds` find legs. `dim`, `plev` and `tags` describe them. `isgraded` detects symmetry sectors and `charges` lists them. |
| Change labels | `prime` and `noprime` change prime levels. `replaceind` and `replaceinds` relabel compatible legs. |
| Construct tensors | `from_array(A, legs)` copies data in leg order. `from_array(A, outs, ins)` puts outputs first. Other constructors include `random_tensor`, `onehot` and `delta`. |
| Combine bonds | `directsum(a => i, b => j)` returns the sum and its new bond. |
| Contract | `A * B` contracts common indices. `contract(ts; sequence)` contracts a collection. With `sequence = nothing` the backend chooses the order. `scalar` extracts the final number. |
| Apply a map | `apply(o, t)` contracts the input legs of `o` with `t` and removes the output primes. |
| Transform diagonals | `map_diag(f, t)` applies `f` to diagonal entries. `dense(t)` expands structured storage. |

Use `dag(t)` to build a bra. For the adjoint of a linear map, specify the
codomain with `dag(t, codomain)`. For fermions, the codomain determines
the exchange signs. Contracting an isometry with its map adjoint over the codomain
gives the identity on the input space.

A graded index has an arrow, which `dag(i)` reverses. A contraction joins opposite
arrows, and every tensor conserves charge: what flows out equals what flows in.
Physical legs of a ket point out. A message from `u` to `v` has the arrows of the
legs at `u`. A new bond points into the left factor of a split and out of the right
one. The total charge of a state leaves through one `charge_leg` at a root vertex,
which is not a site index and which `prime` leaves alone.

```@docs
same_space
ungraded
charges
symmetry
reduce_charge
is_charge_leg
link_index
basis_projector
```

## Fermions

With fermions the order of the legs is part of a tensor: exchanging two legs that both hold an odd
number costs a sign. Contraction, `matrix`, `from_matrix`, `dag` and the factorizations include
these signs, so code written with them needs none of its own. Three rules remain.

- Read a message or density matrix as `matrix(gram(m), …)`. Only then is it a positive matrix.
- Use `dag(t)` for the bra of a tensor in a network, `dag(t, codomain)` for the adjoint of a map, and
  `metric_dag(t, is)` for a boundary tensor that is contracted with its own bra over open legs.
- Never compute with the entries of `array(t)`, which depend on the order of the legs.

```@docs
is_fermionic
twist
outward
gram
metric_dag
from_matrix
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
The returned array contains only the numerical values.

```@docs
to_cpu
matrix
diagonal
```

## Batches

On a GPU the tensors of many vertices are worked on together. A backend with charged tensors provides
`batch` and the functions below, for tensors whose sizes and charges can all differ. The belief
propagation and gate layers in `src/Batched/batched_tensors.jl` use nothing else. `batched_mul!`,
`batched_qr!` and `parallel_for` are what they need from the device: they run threaded on the CPU, and the
CUDA extension replaces them. Contractions of single tensors with charges use `parallel_for` and
`matrix_mul!` there: one kernel computes the products of all small blocks. Householder QR on CUDA runs in double precision, because the batched
routine of cuBLAS loses all accuracy on nearly dependent columns in single precision.

```@docs
batch
batched_contract
batched_inner
batched_scale
batched_qr
batched_mul
batched_mul!
matrix_mul!
batched_qr!
batched_thin_qr!
parallel_for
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
