# TensorNetworkQuantumSimulator.jl v0.7.0

TensorNetworkQuantumSimulator (TNQS) v0.7 brings native Julia tensors,
fermionic simulations and automatic [CUDA batching](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/advanced.md#batched-gate-layers-and-belief-propagation).

Time for 20 steps of the [127-qubit IBM Eagle circuit](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/examples/ibm_eagle.jl)
at maximum bond dimension χ ([code](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/benchmarks/README.md)):

| χ | M5 Max, v0.6.2 | M5 Max, v0.7.0 | A100, v0.6.2 | A100, v0.7.0 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.60 s | **0.63 s** | 38.70 s | **2.77 s** |
| 16 | 5.47 s | **3.22 s** | 42.32 s | **3.65 s** |
| 32 | 35.81 s | **30.13 s** | 49.13 s | **9.20 s** |
| 64 | 374.35 s | **343.64 s** | 67.77 s | **40.04 s** |

## What's new?

- **Switchable tensor backends.** TNQSTensors.jl is the default.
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
`import ITensors`, or `set_tensor_backend!(:tnqstensors)` to switch back.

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
