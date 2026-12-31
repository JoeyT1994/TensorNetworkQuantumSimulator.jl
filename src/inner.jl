"""
    inner(ψ::TensorNetworkState, ϕ::TensorNetworkState; alg, kwargs...)

Compute the inner product ⟨ψ|ϕ⟩ between two `TensorNetworkState`s using the specified algorithm. The two states must have the same graph structure and physical indices on each site. For the squared norm of a single state, use `norm_sqr(ψ; alg, kwargs...)` instead.

# Arguments
- `ψ::TensorNetworkState`: The bra (conjugated).
- `ϕ::TensorNetworkState`: The ket.

# Keyword Arguments
- `alg`: The algorithm to use for the inner product calculation. Options include:
    - `"exact"`: Exact contraction of the tensor network.
    - `"bp"`: Belief propagation approximation.
    - `"boundarymps"`: Boundary MPS approximation (requires `env_maxdim`).
    - `"ctmrg"`: CTMRG approximation, on planar graphs (requires `env_maxdim`).
    - `"loopcorrections"`: Loop corrections to belief propagation.
- Extra kwargs for `alg = "boundarymps"`:
    - `env_maxdim::Integer`: The bond dimension for the boundary MPS approximation.
    - `partition_by`: How to partition the graph for boundary MPS (default is `"row"`).
    - `cache_update_kwargs`: Additional keyword arguments for updating the cache.
- Extra kwargs for `alg = "bp"` or `"loopcorrections"`:
    - `cache_update_kwargs`: Additional keyword arguments for updating the cache.
    - `max_configuration_size`: Maximum configuration size for loop corrections (only for `"loopcorrections"`).
- Extra kwargs for `alg = "ctmrg"`:
    - `env_maxdim::Integer`: The bond dimension of the CTMRG environments.
    - `cache_update_kwargs`: Additional keyword arguments for updating the cache (by default
      only the free energy is converged).

# Returns
- The computed inner product as a scalar value.

# Example
```julia
s = siteinds("S=1/2", g)
ψ = random_tensornetworkstate(ComplexF32, g, s; bond_dimension = 4)
ϕ = random_tensornetworkstate(ComplexF32, g, s; bond_dimension = 4)

# Exact inner product
ip_exact = inner(ψ, ϕ; alg = "exact")

# Belief propagation inner product
ip_bp = inner(ψ, ϕ; alg = "bp")

# Boundary MPS inner product with bond dimension 10
ip_bmps = inner(ψ, ϕ; alg = "boundarymps", env_maxdim = 10)
```
"""
function inner(ψ::TensorNetworkState, ϕ::TensorNetworkState; alg, kwargs...)
    algorithm_check(ψ, "inner", alg)
    algorithm_check(ϕ, "inner", alg)
    check_same_symmetry(ψ, ϕ)
    # states of different charge are orthogonal
    total_charge(ψ) == total_charge(ϕ) || return zero(promote_type(scalartype(ψ), scalartype(ϕ)))
    return inner(Algorithm(alg), ψ, ϕ; kwargs...)
end

function inner(
        alg::Algorithm"exact", blf::BilinearForm;
        contraction_sequence_kwargs = (; alg = "omeinsum", optimizer = GreedyMethod())
    )
    blf_tensors = bp_factors(blf, collect(vertices(ket(blf))))
    seq = contraction_sequence(blf_tensors; contraction_sequence_kwargs...)
    return scalar(contract(blf_tensors; sequence = seq))
end

function inner(alg::Algorithm, cache::AbstractBeliefPropagationCache; max_configuration_size = nothing)
    tn = network(cache)
    z = cache_partitionfunction(alg, cache; max_configuration_size)
    tn isa BilinearForm && return z
    return state_error("BilinearForm")
end

# The cache algorithms: converge a cache over ⟨ψ|ϕ⟩ (`cache_kwargs` are the cache's:
# `env_maxdim`, ...), then contract it.
function inner(
        alg::Algorithm, ψ::TensorNetworkState, ϕ::TensorNetworkState;
        cache_update_kwargs = default_cache_update_kwargs(alg, ψ), max_configuration_size = nothing, cache_kwargs...
    )
    cache_update_kwargs = scalar_cache_update_kwargs(alg, cache_update_kwargs)
    return inner(alg, converged_cache(alg, BilinearForm(ψ, ϕ); cache_kwargs..., cache_update_kwargs); max_configuration_size)
end

function inner(alg::Algorithm"exact", ψ::TensorNetworkState, ϕ::TensorNetworkState)
    return inner(alg, BilinearForm(ψ, ϕ))
end
