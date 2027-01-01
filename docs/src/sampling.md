# Sampling

![Sequential bitstring sampling and certification](sampling_overview.svg)

Draw bitstring samples from the probability distribution defined by the squared amplitudes of a tensor network state [[Vieijra2021]](index.md#references) [[Rudolph2026]](index.md#references).

## Basic Sampling

```julia
# Returns bitstrings only (each bitstring is a Dictionary mapping vertices to 0/1)
bitstrings = sample(ψ, 100; alg = "boundarymps", norm_env_maxdim = 10)
```

BP-based sampling is also available and works on non-planar graphs, but scales quadratically with system size per sample rather than linearly:

```julia
bitstrings = sample(ψ, 100; alg = "bp")
```

On a graph with loops, BP samples can violate a symmetry of the state. Boundary MPS samples never do.

For reproducible samples, call `Random.seed!` before sampling the same state. Each sample gets its own random number generator. By default, CPU sampling keeps the same BP sweep order when you change the number of Julia threads, both for the initial environment and after each projection. Explicitly enabling batched BP can change the conditional probabilities on graphs with loops.

## Directly Certified Sampling

Samples are drawn from an approximate distribution ``q(x)`` and for each sample ``\langle x|\psi\rangle`` is calculated on-the-fly to estimate ``p(x)/q(x)``:

```julia
results = sample_directly_certified(ψ, 100;
    alg = "boundarymps",
    norm_env_maxdim = 10,
)
```

Each result is a `NamedTuple` with fields:
- `poverq`: Approximate value of ``p(x)/q(x)`` for the sampled bitstring ``x``, with ``p(x) = |⟨x|ψ⟩|^2``. With exact environments it is the same for every sample, so its spread shows the error.
- `logq`: Log probability of drawing the bitstring under ``q``.
- `bitstring`: The sampled bitstring as a `Dictionary` mapping vertices to configurations (0, 1, ..., d-1).

The `projected_env_maxdim` keyword controls the bond dimension used for the projected boundary MPS messages during contraction of `⟨x|ψ⟩`. It defaults to `5 * maxvirtualdim(ψ)`.

## Certified Sampling

Similar to directly certified sampling, but performs an independent contraction of `⟨x|ψ⟩` for each sample after all samples have been drawn:

```julia
results = sample_certified(ψ, 100;
    alg = "boundarymps",
    norm_env_maxdim = 10,
    certification_env_maxdim = 50,
)
```

Each result contains:
- `poverq`: Value of ``p(x)/q(x)`` computed via independent contraction.
- `bitstring`: The sampled bitstring.

## Importance Sampling for Observables

The ``p(x)/q(x)`` ratios from certified sampling can be used for importance-sampled estimation of observables:

```julia
results = sample_directly_certified(ψ, nsamples;
    alg = "boundarymps",
    norm_env_maxdim = 10,
)

# Estimate ⟨Z⟩ on a vertex using importance sampling
v = (3, 3)
sampled_sz = sum(r.poverq * (-2 * r.bitstring[v] + 1) for r in results) / sum(r.poverq for r in results)
```

## Keyword Arguments

### Boundary MPS Sampling (`alg = "boundarymps"`)

| Keyword | Description |
|---------|-------------|
| `norm_env_maxdim` | Bond dimension of the boundary MPS messages for contracting ``\langle\psi|\psi\rangle``. |
| `projected_env_maxdim` | Bond dimension for the projected MPS messages (default: `5 * maxvirtualdim(ψ)`). |
| `norm_cache_message_update_kwargs` | Additional kwargs for the norm cache message update. |
| `partition_by` | How to partition the graph (`"row"` by default). |
| `gauge_state` | Whether to gauge the state before sampling (default `true`). |

### BP Sampling (`alg = "bp"`)

| Keyword | Description |
|---------|-------------|
| `cache_update_kwargs` | Keyword arguments for updating the BP cache between projections. |
| `gauge_state` | Whether to gauge the state before sampling (default `true`). |
