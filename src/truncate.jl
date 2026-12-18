using SimpleGraphAlgorithms: SimpleGraphAlgorithms

default_truncate_alg(tns::TensorNetworkState) = nothing

function truncatable_edge(cache::AbstractBeliefPropagationCache, e::NamedEdge)
    vinds = virtualinds(cache, e)
    isempty(vinds) && return false
    all([dim(vind) == 1 for vind in vinds]) && return false
    return true
end

# The identity on the sites of both ends of e, in the storage of `ref`.
identity_gate(ref, s, e) = adapt(datatype(ref))(prod(op("I", sv) for sv in [s[src(e)]; s[dst(e)]]))

# The edges of g as the colours of an edge colouring (disjoint edges), or one edge per group.
function truncation_edge_groups(g; edge_color = true, edge_groups = nothing)
    isnothing(edge_groups) || return checked_edge_groups(g, edges(g), edge_groups)
    (!edge_color || iszero(ne(g))) && return [[e] for e in edges(g)]
    z = maximum(v -> degree(g, v), vertices(g))
    # Graphs such as odd cycles need one more colour than their maximum degree.
    try
        return SimpleGraphAlgorithms.edge_color(g, z)
    catch err
        err isa InterruptException && rethrow()
        return SimpleGraphAlgorithms.edge_color(g, z + 1)
    end
end

function truncate(bpc::BeliefPropagationCache; cache_update_kwargs = default_bp_update_kwargs(bpc), maxdim::Integer, cutoff = nothing, edge_color = true, edge_groups = nothing, normalize_tensors = true)
    bpc = copy(bpc)
    s = siteinds(network(bpc))
    apply_kwargs = (; maxdim, cutoff, normalize_tensors)
    # Truncate a group of disjoint edges at a time (the colours of an edge colouring), or one edge
    # at a time, updating the cache after each group.
    groups = truncation_edge_groups(graph(network(bpc)); edge_color, edge_groups)
    for eg in groups
        for e in eg
            truncatable_edge(bpc, e) && apply_gate!(identity_gate(bpc, s, e), bpc; v⃗ = [src(e), dst(e)], apply_kwargs)
        end
        bpc = update(bpc; cache_update_kwargs...)
    end
    return bpc
end

function truncate(alg::Algorithm"bp", tns::TensorNetworkState; cache_update_kwargs = default_bp_update_kwargs(tns), kwargs...)
    bp_cache = converged_cache(alg, tns; cache_update_kwargs)
    return network(truncate(bp_cache; cache_update_kwargs, kwargs...))
end

# Truncate every bond by a full update of the identity in its CTMRG environment, in the order of an
# edge colouring (or of the edges); the environment is updated before a bond next to one truncated
# since the last update.
function truncate(
        alg::Algorithm"ctmrg", tns::TensorNetworkState; env_maxdim::Integer, edge_color = true, edge_groups = nothing,
        positions = default_positions(graph(tns)), kwargs...
    )
    s = siteinds(tns)
    gates = [
        (identity_gate(tns, s, e), [src(e), dst(e)])
            for eg in truncation_edge_groups(graph(tns); edge_color, edge_groups) for e in eg if any(i -> dim(i) > 1, virtualinds(tns, e))
    ]
    cache = CTMRGCache(copy(tns), env_maxdim; positions, projector = :svd)
    return network(first(full_update_sequence(gates, cache; kwargs...)))
end

"""
    truncate(tns::TensorNetworkState; alg = default_truncate_alg(tns), kwargs...)

Truncate the virtual indices of tensors in the given `TensorNetworkState` using the specified algorithm.

# Arguments
- `tns::TensorNetworkState`: The tensor network state to be truncated.

# Keyword Arguments
- `alg`: The algorithm to use for truncation. Supported algorithms:
    - `"bp"`: Belief propagation-based truncation (works on any network, cheap but can be less accurate when loop correlations are present).
    - `"ctmrg"`: Full update of each bond in its CTMRG environment (requires `env_maxdim`; works only on planar networks, more expensive but more accurate when loop correlations are present). Takes the keyword arguments of [`apply_gates_full_update`](@ref).
- `maxdim::Integer`: The maximum bond dimension to retain after truncation.
- `edge_groups` supplies a precomputed edge colouring. Otherwise use `edge_color = true` for automatic colouring or `false` for one bond at a time.
- `cutoff::Number`: The singular value cutoff for truncation (optional).

# Returns
- The truncated `TensorNetworkState`.
"""
function truncate(tns::TensorNetworkState; alg = default_truncate_alg(tns), kwargs...)
    algorithm_check(tns, "truncate", alg)
    return truncate(Algorithm(alg), tns; kwargs...)
end
