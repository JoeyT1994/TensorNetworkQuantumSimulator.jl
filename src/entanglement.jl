"""
    renyi_entropy(ρ::AbstractMatrix, α::Real; normalize = true)

Compute the Rényi entropy of order `α` of a density matrix `ρ`.

The Rényi entropy is defined as

```math
S_\\alpha(\\rho) = \\frac{1}{1 - \\alpha} \\log \\operatorname{tr}(\\rho^\\alpha)
```

The limit ``\\alpha \\to 1`` recovers the von Neumann entropy ``S = -\\operatorname{tr}(\\rho \\log \\rho)``, which is handled exactly.

# Arguments
- `ρ`: Density matrix as a plain Julia matrix.
- `α`: Rényi index. Use `α = 1` for the von Neumann entropy or `α = Inf` for the min-entropy.

# Keyword Arguments
- `normalize`: If `true` (default), normalise `ρ` by its trace before computing the entropy.
"""
function renyi_entropy(ρ::AbstractMatrix, α::Real; normalize = true)
    isnan(α) && throw(DomainError(α, "The Rényi index cannot be NaN."))
    normalize && (ρ = ρ / checked_normalizer(tr(ρ)))
    λ = eigvals(Hermitian(ρ))
    # Drop numerical zeros and small negative eigenvalues in approximate RDMs.
    tol = 10 * eps(eltype(λ)) * maximum(abs, λ)
    p = filter(>(tol), λ)
    isempty(p) && throw(DomainError(tr(ρ), "The density matrix has no positive eigenvalues."))
    normalize && (p ./= sum(p))
    α == 0 && return log(length(p))
    α == 1 && return -sum(x -> x * log(x), p)
    α == 2 && normalize && return -log(sum(abs2, p))

    # Near one, evaluate log(sum(p^α)) as log1p(sum(p * (p^(α-1) - 1))).
    δ = α - 1
    if abs(δ) < 0.1 && (normalize || isone(sum(p)))
        return -log1p(sum(x -> x * expm1(δ * log(x)), p)) / δ
    end

    # Factor out the largest power before summing. Even when every p^α
    # underflows, at least one term in the scaled sum is exactly one.
    scale = α < 0 ? minimum(p) : maximum(p)
    isinf(α) && return -log(scale)
    logscale = log(scale)
    return -logscale - (logscale + log(sum(x -> (x / scale)^α, p))) / δ
end

function matricize(a, row_inds = inds(a; plev = 0))
    row_inds isa Union{AbstractVector, Tuple} || (row_inds = (row_inds,))
    col_inds = prime.(row_inds)
    return matrix(a, row_inds, col_inds)
end

"""
    renyi_entropy(a::Tensor, row_inds = ...; normalize = true, α = 1)

Compute the Rényi entropy of order `α` of a density matrix represented as a `Tensor`.

The tensor `a` is interpreted as a density matrix where unprimed indices are row indices
and primed indices are column indices.

# Arguments
- `a`: Density matrix as a `Tensor`.
- `row_inds`: The row (ket) indices. Defaults to all unprimed indices of `a`.

# Keyword Arguments
- `normalize`: If `true` (default), normalise by the trace.
- `α`: Rényi index (default `1`, i.e. von Neumann entropy).
"""
function renyi_entropy(a, row_inds = inds(a; plev = 0); normalize = true, α = 1)
    return renyi_entropy(matricize(a, row_inds), α; normalize)
end

"""
    renyi_entropy(bp_cache::BeliefPropagationCache, e::Edge; α)

Compute the Rényi entropy of order `α` across the bond `e` using the BP messages stored
in `bp_cache`.

This is an efficient single-edge computation that avoids constructing a full reduced density
matrix. It is exact on trees and approximate on loopy graphs (subject to the quality of the
BP fixed point). Requires the cache to already be updated.

# Arguments
- `bp_cache`: A converged `BeliefPropagationCache`.
- `e`: The bond edge across which to compute the entanglement entropy.

# Keyword Arguments
- `α`: Rényi index. Use `α = 1` for von Neumann entropy.
"""
function renyi_entropy(
    bp_cache::BeliefPropagationCache,
    e::Edge;
    α::Real
)
    m1, m2 = message(bp_cache, e), message(bp_cache, reverse(e))
    edge_ind = only(virtualinds(bp_cache, e))
    root_m2 = first(pseudo_sqrt_inv_sqrt(m2))

    ρ = contract(gram(m1), replaceind(root_m2, prime(edge_ind), prime(edge_ind, 2)), root_m2)
    ρ = replaceind(ρ, prime(edge_ind, 2), prime(edge_ind))
    return renyi_entropy(ρ; α)
end

"""
    renyi_entropy(tns::TensorNetworkState, e::Edge; alg, α)

Compute the Rényi entropy of order `α` across the bond `e` of a `TensorNetworkState`.

Constructs a `BeliefPropagationCache` internally, runs BP, and computes the entropy
from the converged messages. For repeated calculations, prefer constructing and
updating the cache explicitly and calling `renyi_entropy(bp_cache, e; α)`.

# Arguments
- `tns`: The tensor network state.
- `e`: The bond edge.

# Keyword Arguments
- `alg`: Contraction algorithm. Currently only `"bp"` is supported.
- `α`: Rényi index.
- `cache_update_kwargs`: Keyword arguments for the BP `update` (default `default_bp_update_kwargs(tns)`).
"""
function renyi_entropy(tns::TensorNetworkState, e::Edge; alg, α::Real, kwargs...)
    algorithm_check(tns, "edge_entropy", alg)
    return renyi_entropy(Algorithm(alg), tns, e; α, kwargs...)
end

function renyi_entropy(
        alg::Algorithm"bp", tns::TensorNetworkState, e::Edge;
        α::Real, cache_update_kwargs = default_bp_update_kwargs(tns)
    )
    return renyi_entropy(converged_cache(alg, tns; cache_update_kwargs), e; α)
end

"""
    renyi_entropy(ψ, verts::Vector; alg, α, kwargs...)

Compute the Rényi entropy of order `α` of the reduced density matrix on `verts`.

Constructs the reduced density matrix on the specified vertices and computes its Rényi entropy.
Supports `TensorNetworkState` inputs and caches (`BeliefPropagationCache`, `BoundaryMPSCache`, `CTMRGCache`).
For single-bond entanglement entropy with BP, prefer the edge-based method
`renyi_entropy(bp_cache, e; α)` which avoids constructing the full RDM.

# Arguments
- `ψ`: A `TensorNetworkState` or a cache wrapping one.
- `verts`: Vector of vertices defining the subsystem.

# Keyword Arguments
- `alg`: Contraction algorithm (`"bp"`, `"boundarymps"`, `"ctmrg"` or `"exact"`).
- `α`: Rényi index.
- Additional kwargs are forwarded to `reduced_density_matrix`.
"""
function renyi_entropy(ψ::Union{TensorNetworkState, AbstractBeliefPropagationCache}, verts::Vector; alg, α::Real, kwargs...)
    return renyi_entropy(reduced_density_matrix(ψ, verts; alg, normalize = false, kwargs...); normalize = true, α)
end

"""
    second_renyi_entanglement_entropy(args...; kwargs...)

Convenience wrapper for [`renyi_entropy`](@ref) with `α = 2`. Accepts the same arguments as `renyi_entropy`.
"""
second_renyi_entanglement_entropy(args...; kwargs...) = renyi_entropy(args...; kwargs..., α = 2)

"""
    von_neumann_entanglement_entropy(args...; kwargs...)

Convenience wrapper for [`renyi_entropy`](@ref) with `α = 1`.

Accepts the same arguments as `renyi_entropy`. Computes the von Neumann entropy
``S = -\\operatorname{tr}(\\rho \\log \\rho)`` via the ``\\alpha \\to 1`` limit of the Rényi entropy.
"""
von_neumann_entanglement_entropy(args...; kwargs...) = renyi_entropy(args...; kwargs..., α = 1)
