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

- **[TNQSTensors.jl](https://github.com/JoeyT1994/TNQSTensors.jl)** supplies the tensors.
  They convert to and from `ITensor`, and `set_tensor_backend!(:itensor)` runs dense CPU
  simulations in ITensors instead.
- **Conserved charges and fermions.** Use U(1) symmetry to conserve spin
  magnetization or boson number, or the new `Fermion` and `Electron` sites.
- **Hamiltonians and time evolution.** Define a model once, generate first- or
  second-order Trotter gates, then measure the energy with the same Hamiltonian.
- **CPU threads.** Gates, environments, observables and sampling now run on as many Julia
  threads as you [give them](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/advanced.md#threads-on-the-cpu).
- **Faster CTMRG.** For large matrices, the SVD projector can compute just the leading
  singular vectors. It uses a full SVD when it cannot verify the cutoff. Single precision
  no longer slows down on tiny tensor entries, which are now set to zero.
- **Loop-corrected overlaps.** `inner(ψ, ϕ; alg = "loopcorrections", max_configuration_size)`
  now works. In v0.6.3 it threw an error.
- **[FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl)**
  supplies the lattices and edge colorings.
- **New tutorials** on [IBM's Eagle experiment](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/kicked_ising.md),
  [Bose–Hubbard expansion](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/bose_hubbard_expansion.md),
  a [3D Heisenberg quench](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/heisenberg_quench.md)
  and [quantum scrambling](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/docs/src/scrambling.md).

## Upgrading from v0.6

Existing gate tuples and graph helpers such as `named_grid` still work.
A random seed now gives different samples than in v0.6.
If you used NamedGraphs directly, rebuild your graphs with `Graph`.
If you saved states with Julia’s serialization tools, keep a v0.6 environment
to read them. The [upgrade guide](https://github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl/blob/v0.7.0/README.md#upgrading-from-v06-to-v07)
has more.
