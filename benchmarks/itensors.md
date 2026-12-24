# Historical ITensors backend · small · all

These measurements predate the removal of the ITensors simulation backend.

- 2026-12-22 · TNQS 0.7.0 · Julia 1.12.7 · backend `itensors`
- Apple M5 Max · 64.0 GiB RAM · 6 logical CPUs available
- arm64-apple-darwin25.5.0 · Julia CPU target `apple-m1` · `LBTConfig([ILP64] libopenblas64_.dylib)`
- Julia threads = 4 · BLAS threads = 1

Medians of three runs after a full warm-up. MiB measures cumulative allocations.

| Example | Workload | Time (ms) | Allocations | MiB |
| --- | --- | ---: | ---: | ---: |
| bosons | 9 sites, 4 steps, χ=4 | 26.611 | 296140 | 61.27 |
| bosons (boundary MPS) | final readout, χenv=8 | 30.719 | 115904 | 157.47 |
| heisenberg | 8 sites, 6 steps, χ=4 | 29.278 | 375364 | 71.69 |
| eagle | 127 sites, 20 steps, χ=4 | 1064.455 | 14627270 | 2174.65 |
| scrambling | 9 sites, 4 steps, χ=4 | 29.041 | 317235 | 63.61 |
| scrambling (boundary MPS) | final readout, χenv=8 | 65.246 | 243838 | 339.93 |
| boundarymps | 3×3, χ=2, χenv=1…32 | 92.354 | 1307378 | 220.49 |
| loopcorrections | 3×3, χ=2, loops ≤7 | 9.473 | 124643 | 22.15 |
| thermal_state | 8 sites, 25 steps, χ=8 | 248.964 | 1774606 | 723.11 |

## Timings by phase and numerical checks

- **bosons** · evolution 25.735 ms, BP readout 0.843 ms, max particle-number drift 5.87e-08, max BP error 0.0116, final BP readout 0.227 ms, max BP–MPS difference 0.0101, max MPS error 0.00593
- **heisenberg** · evolution 28.267 ms, BP readout 1.011 ms, max total Sz drift 3.64e-08, max BP error 0.0152
- **eagle** · evolution 1063.062 ms, BP readout 1.394 ms, first-step error 1.11e-16, final ⟨Z₆₂⟩ 0.771722 at θₕ=0.7
- **scrambling** · evolution 25.299 ms, BP readout 3.659 ms, max signal outside light cone 1.11e-16, max BP error 0.0858, final BP readout 0.923 ms, max BP–MPS difference 0.0378, max MPS error 0.122
- **boundarymps** · max BP error 0.087, max MPS error at χenv=32 7.45e-08
- **loopcorrections** · BP norm error 0.0245, corrected error 0.000496
- **thermal_state** · −log(Z)/N -0.73022588, difference from series at β=0.5 0.000183
