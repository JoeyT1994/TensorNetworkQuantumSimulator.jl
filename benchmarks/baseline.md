# TNQS benchmarks · small · all

- 2026-12-21 · TNQS 0.7.0 · Julia 1.12.7
- Apple M5 Max · 64.0 GiB RAM · 6 logical CPUs available
- arm64-apple-darwin25.5.0 · Julia CPU target `apple-m1` · `LBTConfig([ILP64] libopenblas64_.dylib)`
- Julia threads = 4 · BLAS threads = 1

Medians of three runs after a full warm-up. MiB measures cumulative allocations.

| Example | Workload | Time (ms) | Allocations | MiB |
| --- | --- | ---: | ---: | ---: |
| bosons | 9 sites, 4 steps, χ=4 | 25.671 | 299460 | 60.78 |
| bosons (boundary MPS) | final readout, χenv=8 | 33.355 | 115997 | 168.40 |
| heisenberg | 8 sites, 6 steps, χ=4 | 28.697 | 379254 | 71.41 |
| eagle | 127 sites, 20 steps, χ=4 | 992.806 | 14946066 | 2168.82 |
| scrambling | 9 sites, 4 steps, χ=4 | 28.556 | 327086 | 63.73 |
| scrambling (boundary MPS) | final readout, χenv=8 | 74.433 | 236192 | 337.89 |
| boundarymps | 3×3, χ=2, χenv=1…32 | 93.833 | 1318476 | 214.74 |
| loopcorrections | 3×3, χ=2, loops ≤7 | 10.158 | 129854 | 22.76 |
| thermal_state | 8 sites, 25 steps, χ=8 | 244.576 | 1801780 | 723.21 |

## Timings by phase and numerical checks

- **bosons** · evolution 24.816 ms, BP readout 0.828 ms, max particle-number drift 5.87e-08, max BP error 0.0116, final BP readout 0.200 ms, max BP–MPS difference 0.0101, max MPS error 0.00593
- **heisenberg** · evolution 27.606 ms, BP readout 1.091 ms, max total Sz drift 3.64e-08, max BP error 0.0152
- **eagle** · evolution 991.425 ms, BP readout 1.292 ms, first-step error 1.11e-16, final ⟨Z₆₂⟩ 0.771722 at θₕ=0.7
- **scrambling** · evolution 24.957 ms, BP readout 3.599 ms, max signal outside light cone 1.11e-16, max BP error 0.0858, final BP readout 0.920 ms, max BP–MPS difference 0.0378, max MPS error 0.122
- **boundarymps** · max BP error 0.087, max MPS error at χenv=32 7.45e-08
- **loopcorrections** · BP norm error 0.0245, corrected error 0.000496
- **thermal_state** · −log(Z)/N -0.73022588, difference from series at β=0.5 0.000183
