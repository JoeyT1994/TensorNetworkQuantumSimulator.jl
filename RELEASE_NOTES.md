# TensorNetworkQuantumSimulator.jl v0.7.0

TensorNetworkQuantumSimulator (TNQS) v0.7 brings native Julia tensors,
fermionic simulations and automatic [CUDA batching](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/advanced.md#batched-gate-layers-and-belief-propagation).

We simulated 20 steps of the kicked Ising circuit on IBM’s 127-qubit Eagle
lattice, measuring qubit 62 after every step. At a bond dimension of 32,
the runtime on an NVIDIA A100 fell from **49.13 seconds in v0.6.2 to
9.20 seconds in v0.7**. On an Intel Xeon Platinum 8362, it fell from
46.01 to 32.00 seconds. Both devices gave a final ⟨Z₆₂⟩ of **0.54976** to
five decimal places.

## When does a GPU help?

For this circuit, the CPU was still faster at χ = 8. The A100 pulled ahead
at χ = 16. At χ = 64 it ran the simulation **8.37× faster than the CPU**.

| Max bond dimension χ | CPU time, v0.6.2 → v0.7 | A100 time, v0.6.2 → v0.7 | A100 speedup over v0.6.2 |
| ---: | ---: | ---: | ---: |
| 8 | 5.16 → 2.26 s | 38.70 → 2.77 s | **13.95×** |
| 16 | 9.88 → 5.24 s | 42.32 → 3.65 s | **11.59×** |
| 32 | 46.01 → 32.00 s | 49.13 → 9.20 s | **5.34×** |
| 64 | 379.66 → 335.19 s | 67.77 → 40.04 s | **1.69×** |

We ran both versions on one Popeye node at θₕ = 0.7 in double precision,
with four Julia threads and one BLAS thread per worker. Times are medians
of three runs after warm-up, except for one CPU run per version at χ = 64.

On CUDA, v0.7 groups disjoint two-site gates and batches belief propagation
(BP) updates automatically. Batching changes the BP sweep order. Across the
four bond dimensions, the largest CPU–GPU difference in final ⟨Z₆₂⟩ was 1.40 × 10⁻⁵.
With the same sweep order, the difference fell below 1.6 × 10⁻¹⁴.
[See the full benchmark, accuracy checks and memory use](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/benchmarks/gpu/popeye.md).

## What else is new?

- **Switchable tensor backends.** LabelledTensors.jl is the default.
  Import ITensors.jl or TensorKit.jl to run contractions, SVD and QR with
  that library on the same state. The switch applies only to TNQS.
  CUDA batching uses the default backend.
- **Conserved charges and fermions.** Use U(1) symmetry to conserve spin
  magnetization or boson number. The new `Fermion` and `Electron` sites
  track exchange signs and support parity or particle-number conservation.
- **Hamiltonians and time evolution.** Define a model once, generate first- or
  second-order Trotter gates, then measure the energy with the same Hamiltonian.
- **[FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl)**
  supplies the lattices and edge colorings. It’s now registered in General,
  so Julia installs it automatically with TNQS.
- **More reliable boundary MPS fits.** A new initialization fixed a sensitivity
  to roundoff. In our 3×3 Bose–Hubbard test, the largest CPU–GPU difference
  in local density dropped from 2.91 × 10⁻⁴ to 6.66 × 10⁻¹⁶.

## Try a spin chain

With the v0.7 environment active, start Julia in the TNQS checkout.
This example evolves a Néel state by one XXZ time step while conserving total
spin along the z axis, then measures the magnetization at site 6.

```julia
using TensorNetworkQuantumSimulator

g = chain(12)
s = siteinds("S=1/2", g; symmetry = "U1")
ψ = tensornetworkstate(ComplexF64, i -> isodd(i) ? "↑" : "↓", g, s)
H = Hamiltonian("XXZ", g; Δ = 0.7)
gates = trotter_gates(H, siteinds(ψ), -0.1im)
ψ, _ = apply_gates(gates, ψ; apply_kwargs = (; maxdim = 16))
real(expect(ψ, ("Z", 6); alg = "bp"))  # ≈ -0.990033
```

With TensorKit installed, repeat the measurement on the same state.
The previous backend is restored when the block finishes.

```julia
import TensorKit
with_tensor_backend(:tensorkit) do
    real(expect(ψ, ("Z", 6); alg = "bp"))
end
```

To change the session default, use `set_tensor_backend!(:itensors)` after
`import ITensors`, or `set_tensor_backend!(:labelledtensors)` to switch back.

For a larger example, [compare your simulation with IBM’s Eagle data](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/kicked_ising.md).
New tutorials also cover [Bose–Hubbard expansion](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/bose_hubbard_expansion.md),
a [3D Heisenberg quench](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/heisenberg_quench.md)
and [quantum scrambling](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/scrambling.md).

## Upgrading from v0.6

Existing gate tuples and graph helpers such as `named_grid` still work.
If you used NamedGraphs directly, rebuild your graphs with `Graph`.
If you saved states with Julia’s serialization tools, keep a v0.6 environment
to read them. The [upgrade guide](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/README.md#upgrading-from-v06-to-v07)
covers tensor conversion, bond ordering and backend changes.
