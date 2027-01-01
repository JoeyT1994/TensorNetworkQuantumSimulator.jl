# Benchmarks

20 steps of the [127-qubit IBM Eagle circuit](../examples/ibm_eagle.jl) at
θₕ = 0.7 in `ComplexF64`, measuring ⟨Z₆₂⟩ after every step.

```julia
model = eagle_ising(; θh = 0.7, maxdim = χ)
cache = model.initial    # on a GPU, adapt(CuArray, model.initial)
for _ in 1:20
    cache = model.evolve(cache)
    z = model.measure(cache)
end
```

| χ | M5 Max, v0.6.2 | M5 Max, v0.7.0 | A100, v0.6.2 | A100, v0.7.0 |
| ---: | ---: | ---: | ---: | ---: |
| 8 | 2.60 s | **0.63 s** | 38.70 s | **2.77 s** |
| 16 | 5.47 s | **3.22 s** | 42.32 s | **3.65 s** |
| 32 | 35.81 s | **30.13 s** | 49.13 s | **9.20 s** |
| 64 | 374.35 s | **343.64 s** | 67.77 s | **40.04 s** |

The CPU runs use 4 threads. Run them with [eagle.jl](eagle.jl).
