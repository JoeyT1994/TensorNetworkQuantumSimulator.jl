# TNQS benchmarks · small · all

- 2026-12-22 · TNQS 0.7.0 · Julia 1.12.7 · backend `native`
- Apple M5 Max · 64.0 GiB RAM · 6 logical CPUs available
- arm64-apple-darwin25.5.0 · Julia CPU target `apple-m1` · `LBTConfig([ILP64] libopenblas64_.dylib)`
- Julia threads = 4 · BLAS threads = 1

Medians of three runs after a full warm-up. MiB measures cumulative allocations.

| Example | Workload | Time (ms) | Allocations | MiB |
| --- | --- | ---: | ---: | ---: |
| bosons | 9 sites, 4 steps, χ=4 | 16.359 | 178456 | 23.94 |
| bosons (boundary MPS) | final readout, χenv=8 | 22.074 | 97436 | 123.12 |
| heisenberg | 8 sites, 6 steps, χ=4 | 17.974 | 226048 | 25.25 |
| eagle | 127 sites, 20 steps, χ=4 | 593.378 | 8585031 | 617.05 |
| scrambling | 9 sites, 4 steps, χ=4 | 18.625 | 199469 | 23.85 |
| scrambling (boundary MPS) | final readout, χenv=8 | 58.699 | 221198 | 292.29 |
| boundarymps | 3×3, χ=2, χenv=1…32 | 51.596 | 930975 | 52.74 |
| loopcorrections | 3×3, χ=2, loops ≤7 | 5.959 | 101313 | 5.88 |
| thermal_state | 8 sites, 25 steps, χ=8 | 164.890 | 1190638 | 389.87 |

## Timings by phase and numerical checks

- **bosons** · evolution 15.756 ms, BP readout 0.615 ms, max particle-number drift 5.87e-08, max BP error 0.0116, final BP readout 0.151 ms, max BP–MPS difference 0.0101, max MPS error 0.00622
- **heisenberg** · evolution 17.199 ms, BP readout 0.775 ms, max total Sz drift 3.64e-08, max BP error 0.0152
- **eagle** · evolution 592.457 ms, BP readout 0.928 ms, first-step error 1.11e-16, final ⟨Z₆₂⟩ 0.771722 at θₕ=0.7
- **scrambling** · evolution 16.580 ms, BP readout 1.981 ms, max signal outside light cone 1.11e-16, max BP error 0.0858, final BP readout 0.492 ms, max BP–MPS difference 0.0378, max MPS error 0.122
- **boundarymps** · max BP error 0.087, max MPS error at χenv=32 2.38e-07
- **loopcorrections** · BP norm error 0.0245, corrected error 0.000496
- **thermal_state** · −log(Z)/N -0.73022588, difference from series at β=0.5 0.000183
