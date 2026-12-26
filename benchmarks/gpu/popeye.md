# CPU and GPU benchmarks for v0.6.2 and v0.7

The A100 overtook the Xeon between χ = 8 and χ = 16 on the 127-qubit
Eagle circuit. At χ = 64, v0.7 took **40.04 s on the GPU and 335.19 s on
the CPU**. For the [small circuits](#small-circuits-on-v07), the CPU won
every comparison.

## Eagle timings on Popeye

Each time covers 20 steps in ComplexF64 at θₕ = 0.7, with a measurement
of qubit 62 after every step. The [runner](../compare_eagle.jl) exports
the graph and ordered two-qubit gates from v0.7 so that both releases apply
the same 127 Rx and 144 Rzz gates per step. Both use a cutoff of 1e-12,
BP tolerance of 1e-8 and a limit of 25 BP iterations. Timings include
gate construction, evolution and measurement. The initial state and its
transfer to the GPU are outside the timer.

| χ | v0.6.2 CPU (s) | v0.7 CPU (s) | CPU speedup | v0.6.2 GPU (s) | v0.7 GPU (s) | GPU speedup | v0.7 CPU time / GPU time |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 5.157 | 2.258 | 2.28× | 38.699 | 2.773 | 13.95× | 0.81× |
| 16 | 9.878 | 5.235 | 1.89× | 42.317 | 3.652 | 11.59× | 1.43× |
| 32 | 46.014 | 31.998 | 1.44× | 49.132 | 9.196 | 5.34× | 3.48× |
| 64 | 379.659 | 335.193 | 1.13× | 67.767 | 40.042 | 1.69× | 8.37× |

CPU and GPU speedups divide the v0.6.2 time by the v0.7 time on the
same device. The last column compares devices within v0.7. A value above
one there means the GPU was faster. Each release uses its own default
execution path. In particular, v0.7 batches GPU updates by default.

Times are medians of three runs after a full warm-up. At χ = 64, CPU
time is one complete trajectory after a six-step warm-up. Each GPU
trajectory finishes with a device synchronization.

## Independent CPU comparison on Apple M5 Max

The same ordered circuit ran on a single Mac with Julia 1.12.7, four Julia
threads and one BLAS thread. The v0.6.2 environment used ITensors 0.9.32
and NDTensors 0.4.32. Final ⟨Z₆₂⟩ agreed between releases within 1.36e-14.
The largest relative improvement was at χ = 8. The small difference at
χ = 64 is based on a single timed trajectory per release.

| χ | v0.6.2 CPU (s) | v0.7 CPU (s) | CPU speedup |
| ---: | ---: | ---: | ---: |
| 8 | 2.604 | 1.096 | 2.38× |
| 16 | 5.471 | 3.372 | 1.62× |
| 32 | 35.811 | 30.449 | 1.18× |
| 64 | 374.351 | 356.821 | 1.05× |

## Popeye setup

- 2026-12-23, Popeye job 2552438 on a single Intel Xeon Platinum 8362 node with one NVIDIA A100 PCIe 40 GB
- Julia 1.12.7, CUDA.jl 6.6.0, runtime 12.9.0, NVIDIA driver 580.196.07
- v0.6.2 at `8602af4` with ITensors 0.9.34 and NDTensors 0.4.35
- v0.7 at `b74c28d` with the boundary initialization fix, using the native backend
- FastSimpleGraphs.jl at `d9e0760`, with the same Julia source as registered v0.1.0
- Two workers on separate sets of four cores, each with four Julia threads and one BLAS thread

Run `bash benchmarks/gpu/popeye.sh compare` from the repository root with
an active Popeye SSH connection and the local `v0.6.2` tag. The CPU and GPU
workers run concurrently. The two releases run sequentially on each worker.
CUDA.jl flagged the cluster's Julia module as an unofficial build.

All 88 assertions in the v0.7 GPU suite passed with scalar GPU indexing
disabled. The remaining sections describe v0.7.

## Eagle accuracy and memory

The CPU uses sequential updates and the v0.7 GPU batches gates and belief
propagation (BP). On this loopy graph, the BP sweep order shifts the final
observable slightly. The largest absolute CPU–GPU difference in the table
is 1.40e-5. A separate batched CPU check with the same sweep order as the GPU
agreed with all four GPU results within 1.56e-14.

| χ | CPU ⟨Z₆₂⟩ | GPU ⟨Z₆₂⟩ | Absolute difference | GPU pool peak (GiB) |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 0.7380397760 | 0.7380257900 | 1.40e-5 | 1.23 |
| 16 | 0.6319579019 | 0.6319508289 | 7.07e-6 | 3.86 |
| 32 | 0.5497595747 | 0.5497631041 | 3.53e-6 | 19.94 |
| 64 | 0.5112899212 | 0.5112917771 | 1.86e-6 | 36.20 |

Peak memory is the highest live allocation in the CUDA pool across the
three timed samples. The cumulative allocation counter in the log also
counts memory that was freed and reused.

## Small circuits on v0.7

The CPU was faster on all six [small workloads](workloads.jl). The GPU
benefited from batching in each case. Each simulation takes three steps
on a 3×3 spin grid or a six-site ring, with χ capped at 4.

All times are in milliseconds. The CPU and first GPU column use sequential
updates. The next two GPU columns batch only the gates, then both the gates
and BP. Batching speedup divides sequential GPU time by fully batched GPU
time. Each numerical comparison uses the same precision and BP sweep order
on both devices. The error is the largest across all three GPU modes.

| Circuit | Type | CPU | GPU | GPU gates | GPU gates + BP | Batching speedup | Max CPU–GPU error |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | ComplexF32 | 13.588 | 208.218 | 161.428 | 151.307 | 1.38× | 5.97e-7 |
| Dense | ComplexF64 | 12.794 | 227.257 | 172.419 | 91.572 | 2.48× | 2.78e-15 |
| U(1) | ComplexF32 | 12.807 | 70.444 | 52.080 | 33.298 | 2.12× | 5.96e-7 |
| U(1) | ComplexF64 | 11.926 | 92.339 | 48.716 | 32.603 | 2.83× | 1.55e-15 |
| Fermions | ComplexF32 | 14.810 | 87.811 | 65.225 | 37.237 | 2.36× | 6.56e-7 |
| Fermions | ComplexF64 | 14.211 | 109.070 | 62.649 | 36.810 | 2.96× | 1.22e-15 |

A separate CUPTI trace of the fully batched dense ComplexF32 run recorded
1,005 host-to-device copies (139,192 bytes), 541 device-to-host copies
(39,277 bytes) and 937 device-to-device copies (398,256 bytes).

## Boundary MPS on v0.7

The 3×3 Bose–Hubbard test evolves the state for four steps on the CPU, then
fits a boundary MPS and measures all nine densities on each device at
χenv = 8. Fitting and readout took **27.330 ms on CPU and 51.369 ms on GPU**.
The GPU pool peaked at 71.94 MiB.

| Initial messages | Max CPU–GPU difference | Max CPU vs exact | Max GPU vs exact |
| --- | ---: | ---: | ---: |
| Repeated columns before the fix | 2.91e-4 | 3.06e-4 | 1.46e-5 |
| Independent columns with a fixed seed | 6.66e-16 | 2.03e-5 | 2.03e-5 |

The first QR factorization previously had to complete a rank-deficient
basis. A CPU-only perturbation of size 1e-14 in the initial messages
changed the measured density by 2.96e-4. The [regression test](../../test/test_boundarymps.jl)
checks sensitivity to that perturbation, repeatability and agreement
with exact contraction of the evolved network. Exact contraction here
still includes the truncation from time evolution. The original CPU–GPU
agreement threshold remains 1e-6.

## 500-step spin chain

The six-site XXZ chain used χ = 8 and zero cutoff. The GPU used batched
gates in single precision, and the CPU reference used sequential gates in
double precision. All five samples passed the 1e-3 limit for local Pauli Z
and 1e-4 limit for total spin drift. The last three samples showed the same
live GPU memory after garbage collection and synchronization.

| Step | Max local Z difference | Absolute total Sz | Live pool bytes |
| ---: | ---: | ---: | ---: |
| 100 | 9.08e-7 | 6.01e-8 | 81,104,492 |
| 200 | 1.05e-6 | 6.10e-8 | 17,478,424 |
| 300 | 2.30e-6 | 3.50e-8 | 17,479,448 |
| 400 | 3.04e-6 | 6.12e-8 | 17,479,448 |
| 500 | 2.01e-6 | 5.48e-8 | 17,479,448 |

## V100 validation after the tensor package split

The [full CUDA suite](run.jl) passed 88 checks on a Tesla V100 PCIe
16 GB with TNQS 0.7.0, LabelledTensors 0.1.1, Julia 1.12.7 and CUDA.jl
6.6.0. This run used the default LT backend. At step 500 the largest
local Z difference was 2.01e-6 and the absolute total Sz was 5.48e-8.

The table gives medians of three warmed 20-step Eagle trajectories.
Pool usage is the largest CUDA pool high-water mark during those runs.
The last column compares the final qubit-62 Z value with the rounded
sequential CPU reference used in the tests. The release comparison
above uses a different GPU, the A100.

| χ | V100 time (s) | Peak pool (MiB) | Absolute Z difference |
| ---: | ---: | ---: | ---: |
| 8 | 3.210 | 1,258 | 1.42e-5 |
| 16 | 4.169 | 3,953 | 7.17e-6 |
| 32 | 9.910 | 10,432 | 3.10e-6 |
| 64 | 58.998 | 14,721 | 1.78e-6 |

### V100S validation with direct interleaved contractions

After the small-product kernel change in LabelledTensors `44837d6`,
the full suite passed 88 of 88 checks on a Tesla V100S PCIe 32 GB.
The maximum local Z difference after 500 steps was 2.01e-6. Boundary
MPS densities agreed with the CPU to 6.67e-16.

| χ | V100S time (s) | Peak pool (MiB) | Absolute Z difference |
| ---: | ---: | ---: | ---: |
| 8 | 2.943 | 1,250 | 1.42e-5 |
| 16 | 3.947 | 3,921 | 7.17e-6 |
| 32 | 9.693 | 16,419 | 3.10e-6 |
| 64 | 39.787 | 31,067 | 1.78e-6 |

The same three-run measurement protocol applies to both tables. The GPU
model and available memory changed between runs, so these timings cannot
isolate the effect of the new kernel on Eagle.

### Switching backends on CUDA

After backend selection moved into TNQS, Popeye job `2557526` passed
**253 checks** on a Tesla V100S PCIe 32 GB. It used TNQS `4d62ac9`,
LabelledTensors 0.1.2, ITensors 0.9.34, TensorKit 0.17.5, Julia 1.12.7
and CUDA.jl 6.6.0 with scalar indexing disabled.

| Suite | Checks passed | Coverage |
| --- | ---: | --- |
| [Tensor operations](../../test/gpu_backends.jl) | 103/103 | Interleaved products, scalar contractions, QR, SVD and U(1) blocks |
| [TNQS backend selection](backends.jl) | 91/91 | Backend scope, device storage and observables on all three backends |
| [Native smoke test](run.jl) | 59/59 | Batched gates and belief propagation, boundary MPS and Eagle at χ = 8 |

The circuit suite compared each backend with the LabelledTensors CPU
reference at the same precision and sweep order. Each cell gives the
largest absolute observable difference across dense, U(1) spin and
fermionic circuits.

| GPU backend | ComplexF64 | ComplexF32 |
| --- | ---: | ---: |
| LabelledTensors | 1.22e-15 | 5.96e-7 |
| ITensors | 1.33e-15 | 5.36e-7 |
| TensorKit | 2.11e-15 | 5.96e-7 |

The tensor tests include a complete contraction to a scalar. The TNQS
ITensors adapter reuses the product storage when the output order already
matches, avoiding a CUDA permutation of a zero-dimensional array.

## Gate reduction and CTMRG

These measurements use the development version of TNQS with
LabelledTensors 0.1.3, Julia 1.12.7, four Julia threads and one BLAS
thread. The GPU runs used a Tesla V100S PCIe 32 GB with scalar indexing
disabled and device synchronization around the timed region.

### Eagle with and without the QR shortcut

Popeye job 2557902 ran TNQS `1cf7221` with LabelledTensors `1c1951a`,
then the development checkouts on the same device. Both used full SVD
and the same truncation settings. The change skips QR on gate sides
whose row dimension would stay the same. Each time is the median of
five 20-step trajectories after warm-up, including Z₆₂ at every step.
The last column compares all 20 readouts at θₕ = 0.7.

| χ | Original (s) | Reduced (s) | Speedup | Max absolute ΔZ₆₂ |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.365 | 2.232 | 1.06× | 5.22e-15 |
| 16 | 3.403 | 3.034 | 1.12× | 5.77e-15 |
| 32 | 9.256 | 8.428 | 1.10× | 8.66e-15 |

The largest absolute change in a reported gate truncation error was
6.60e-16 or less. This test uses the native batched GPU gate path.

### Dense CUDA belief propagation and gate packing

In Popeye job `2558867`, TNQS `a4c3aba` and the updated code ran on the same
V100S with LabelledTensors `c738d9d`. The GPU columns show medians of five
20-step Eagle trajectories after warm-up, including the measurement of
Z₆₂ at every step. Both versions used θₕ = 0.7, a cutoff of 1e-12, full SVD
and the QR shortcut. The GPU time reduction compares the two GPU columns.
The [CPU run](../compare_eagle.jl) used the updated code on a separate
Apple M5 Max. At χ = 8 and 16, CPU times are medians of three runs
after warm-up. At χ = 32, three of six samples coincided with large clock
jumps on the Mac and took over 960 s. The table uses the median of
the three uninterrupted runs (28.42, 28.97 and 29.72 s).
The CPU used sequential BP and the GPU used batched BP. The last
column compares the 20 readouts between GPU versions only.

| χ | M5 Max CPU (s) | V100S before (s) | V100S after (s) | GPU time reduction | Max absolute ΔZ₆₂ on GPU |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1.059 | 2.287 | 1.283 | 43.9% | 5.66e-15 |
| 16 | 3.402 | 3.148 | 2.389 | 24.1% | 9.55e-15 |
| 32 | 28.970 | 8.616 | 7.868 | 8.7% | 7.55e-15 |

Across all three sizes the largest absolute difference in a gate
truncation error was 5.12e-16 or less. The three-step 3×3 dense circuit
went from 78.27 to 52.18 ms on the same GPU (median of 11 runs).

At χ = 64, a separate test in job `2558869` took 35.975 s on the
V100S (median of three runs). The CUDA pool peaked at 29.9 GiB. The
final Z₆₂ was 0.511292, within 1.78e-6 of the rounded sequential CPU
reference. There was no paired baseline for the BP changes at this size.

The [sweep benchmark](bp.jl) compares a single convergence-checked
sweep on the same packed tensors. Both paths use the same vertex colours
and ComplexF64 random states with uniform bond dimensions. The CUDA path
keeps the edge locations on the device, combines small products with leg
permutations and checks convergence while storing each message. Larger
products use cuBLAS. Packing is timed separately. Values are medians
of nine synchronized runs on a V100S in job `2558870`.

| Graph | χ | Pack sites (µs) | Staged sweep (µs) | CUDA sweep (µs) | Sweep speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| 3×3 grid | 2 | 241.2 | 908.5 | 122.2 | 7.43× |
| 3×3 grid | 4 | 244.7 | 903.9 | 145.5 | 6.21× |
| 3×3 grid | 8 | 261.0 | 1046.5 | 265.3 | 3.94× |
| Eagle | 4 | 976.1 | 882.0 | 133.5 | 6.61× |
| Eagle | 8 | 970.9 | 897.7 | 262.1 | 3.43× |
| Eagle | 16 | 1052.7 | 1388.0 | 790.8 | 1.76× |
| Eagle | 32 | 2844.4 | 3886.9 | 3251.2 | 1.20× |

The [regression tests](../../test/gpu_bp.jl) passed all 87 checks in
job `2558869`. The dense circuit also agreed with CPU observables using
the same BP order to within 1.78e-15 in ComplexF64 and 9.54e-7 in ComplexF32.

### CUDA memory during Eagle evolution

At χ = 64 the peak fell by **62.7%** after LabelledTensors began
releasing temporary views and reshapes at their last use. Its CUDA
transpose also avoids creating extra references to the source and
destination. TNQS uses the same permutation routine to rotate tensor
legs between batched products. The new code never forces garbage collection.

| LabelledTensors | Popeye job | Peak used (GiB) | Median time (s) | Cumulative GPU allocations (TiB) |
| --- | ---: | ---: | ---: | ---: |
| 0.1.3 | 2558938 | 29.73 | 35.80 | 1.075 |
| 0.1.4 | 2558946 | 11.08 | 35.31 | 1.074 |

Each job ran the same 20-step ComplexF64 circuit at θₕ = 0.7 on a
32 GiB V100S. Times are medians of three synchronized runs after
warm-up. Peak is the maximum of the three CUDA pool high-water
marks for used memory. The cumulative column counts repeated use
of the same space and reports the median. The 20 measurements of
Z₆₂ agreed exactly between the two validation trajectories.

On a separate random Eagle state with all bond dimensions fixed at
64, the tensors occupied 299.13 MiB, the messages 18 MiB and the packed
sites 886.25 MiB. A full BP sweep peaked at 4.13 GiB. After each of 12
sweeps the pool returned to about 1.18 GiB without explicit collection.

### CTMRG with optional randomized SVD

The [CTMRG comparison](../ctmrg_svd.jl) uses two 4×4 spin states with
bond dimension 4 and environment dimension 16. The 256×256 projector
splits keep at most 16 directions. Only the early passes can use
randomized SVD. Both methods finish with full SVD at the default
convergence tolerance. Each result is the median of three cache builds
and updates after warm-up, alternating the two methods. The maximum
absolute change in local Z covers all 16 sites, measured outside the
timer against the full-SVD result on the same device.

| Device | Seed | Full SVD (s) | Randomized (s) | Speedup | Max absolute ΔZ |
| --- | ---: | ---: | ---: | ---: | ---: |
| M5 Max CPU | 525 | 3.281 | 2.362 | 1.39× | 1.93e-8 |
| M5 Max CPU | 951 | 3.288 | 2.360 | 1.39× | 3.00e-8 |
| V100S GPU | 525 | 3.052 | 1.865 | 1.64× | 1.33e-8 |
| V100S GPU | 951 | 3.064 | 1.873 | 1.64× | 3.34e-8 |

The GPU results are from Popeye job 2557910. The CPU measurements used a
different machine. These two states illustrate the trade-off for this
environment dimension. Observable errors depend on the state and spectrum.
