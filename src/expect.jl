function expect(
        alg::Algorithm"exact",
        ψ::TensorNetworkState,
        observables::Vector{<:Tuple};
        contraction_sequence_kwargs = (; alg = "omeinsum", optimizer = GreedyMethod())
    )
    # Validate the whole batch before the first exact contraction.
    parsed = map(obs -> collectobservable(obs, graph(ψ)), observables)
    denom = checked_normalizer(norm_sqr(alg, ψ; contraction_sequence_kwargs))
    out = map(parsed) do (op_strings, vs, coeff)
        iszero(coeff) && return coeff * zero(denom)
        op_string_f = op_string_function(ψ, op_strings, vs)
        ψOψ_tensors = norm_factors(ψ, collect(vertices(ψ)); op_strings = op_string_f)
        numer_seq = contraction_sequence(ψOψ_tensors; contraction_sequence_kwargs...)
        numer = scalar(contract(ψOψ_tensors; sequence = numer_seq))
        return coeff * (numer / denom)
    end
    return out
end

function expect(
        alg::Algorithm"exact",
        ψ::TensorNetworkState,
        observable::Tuple;
        kwargs...
    )
    return only(expect(alg, ψ, [observable]; kwargs...))
end

"""
    expect(ψ, observable; alg="exact", kwargs...) -> Number or Vector{Number}

Compute the expectation value of one or more observables on a tensor network state.

# Arguments
- `ψ::Union{TensorNetworkState, AbstractBeliefPropagationCache}`: The tensor network state or cache wrapping the state to measure the observable(s) on.
- `observable`: A tuple `(ops, vertices[, coefficient])`, a vector of such tuples, or a [`Hamiltonian`](@ref).

# Keyword Arguments
- `alg::Union{String, Nothing}`: The algorithm to use. Supported algorithms:
    - `"exact"`: Exact contraction of the tensor network.
    - `"bp"`: Belief propagation approximation.
    - `"boundarymps"`: Boundary MPS approximation (requires `env_maxdim`).
    - `"ctmrg"`: Corner transfer matrix environments on any planar graph (requires `env_maxdim`;
      observables on one vertex or on the two ends of an edge).
- `cache_update_kwargs...`: Keyword arguments passed to the `update` function when using `"bp"`, `"boundarymps"` or `"ctmrg"`.

# Returns
- A single number for one observable or the sum of the terms in a Hamiltonian.
  A vector of tuples returns a separate value for each term.
"""
function expect(ψ::Union{TensorNetworkState, AbstractBeliefPropagationCache}, observable; alg::Union{String, Nothing} = default_alg(ψ), kwargs...)
    algorithm_check(ψ, "expect", alg)
    out = expect(Algorithm(alg), ψ, observable; kwargs...)
    # observables can differ in type (e.g. "Z" real, "Y" complex): promote to a common concrete type
    return out isa Vector ? convert(Vector{mapreduce(typeof, promote_type, out; init = Union{})}, out) : out
end

# BP and CTMRG: the observable's region, with the operator inserted, over the same region without
# it, both closed by their environment in the cache.
function expect(
        alg::Union{Algorithm"bp", Algorithm"ctmrg"},
        cache::AbstractBeliefPropagationCache,
        obs::Tuple
    )
    op_strings, obs_vs, coeff = collectobservable(obs, graph(cache))
    iszero(coeff) && return zero(coeff)
    region = observable_region(cache, obs_vs)

    numer, denom = with_kernel_workspace() do
        region_scalar(cache, region, op_string_function(network(cache), op_strings, obs_vs)), region_scalar(cache, region, v -> "I")
    end

    return coeff * (numer / checked_normalizer(denom))
end

function expect(
        alg::Algorithm"boundarymps",
        cache::BoundaryMPSCache,
        obs::Tuple;
        bmps_messages_up_to_date = false,
    )
    op_strings, obs_vs, coeff = collectobservable(obs, graph(cache))
    iszero(coeff) && return zero(coeff)

    op_string_f = op_string_function(network(cache), op_strings, obs_vs)

    numer, denom = path_contract(cache, obs_vs, op_string_f; bmps_messages_up_to_date)
    return coeff * (scalar(numer) / checked_normalizer(denom))
end

function expect(
        alg::Algorithm"boundarymps",
        cache::BoundaryMPSCache,
        observables::Vector{<:Tuple};
        bmps_messages_up_to_date = false,
        kwargs...,
    )
    obs_vs = observables_vertices(observables, graph(cache))
    if !bmps_messages_up_to_date
        cache = update_partitions(cache, obs_vs)
    end
    out = map(obs -> expect(alg, cache, obs; bmps_messages_up_to_date = true, kwargs...), observables)
    return out
end

function expect(
        alg::Union{Algorithm"bp", Algorithm"ctmrg"},
        cache::AbstractBeliefPropagationCache,
        observables::Vector{<:Tuple}
    )
    # observables on the same region share its contraction without operators (the denominator)
    denominators = Dict{Any, Any}()
    return with_kernel_workspace() do
        map(observables) do obs
            op_strings, obs_vs, coeff = collectobservable(obs, graph(cache))
            iszero(coeff) && return zero(coeff)
            region = observable_region(cache, obs_vs)
            denom = get!(denominators, region) do
                checked_normalizer(region_scalar(cache, region, v -> "I"))
            end
            numer = region_scalar(cache, region, op_string_function(network(cache), op_strings, obs_vs))
            return coeff * (numer / denom)
        end
    end
end

# bp and ctmrg: converge a cache over ψ (`cache_kwargs` are the cache's, e.g. `env_maxdim`), then measure.
function expect(
        alg::Union{Algorithm"bp", Algorithm"ctmrg"},
        ψ::TensorNetworkState,
        observable::Union{Tuple, Vector{<:Tuple}};
        cache_update_kwargs = default_cache_update_kwargs(alg, ψ),
        cache_kwargs...,
    )
    return expect(alg, converged_cache(alg, ψ; cache_kwargs..., cache_update_kwargs), observable)
end

function expect(
        alg::Algorithm"boundarymps",
        ψ::TensorNetworkState,
        observable::Union{Tuple, Vector{<:Tuple}};
        cache_update_kwargs = default_bmps_update_kwargs(ψ),
        partition_by = boundarymps_partitioning(observable_groups(observable, graph(ψ))),
        env_maxdim::Integer,
        gauge_state = true,
        kwargs...,
    )
    ψ_bmps = converged_cache(alg, ψ; env_maxdim, partition_by, gauge_state, cache_update_kwargs)
    return expect(alg, ψ_bmps, observable; kwargs...)
end

#Process an observable into more readable form
function collectobservable(obs::Tuple, g::Graph)

    coeff = length(obs) == 2 ? 1 : last(obs)
    verts = observables_vertices(obs, g)
    # A list of individually valid edges can still visit the same site twice.
    obs[2] isa AbstractVector{<:Edge} && !allunique(verts) &&
        throw(ArgumentError("An observable must specify at most one operator per vertex."))
    op = obs[1]

    op_strings = if op isa String
        length(verts) == 1 ? [op] : [string(o) for o in op]
    elseif op isa Vector{String}
        op
    else
        throw(ArgumentError("Expected an operator name, a Pauli string or a vector of operator names."))
    end
    length(op_strings) == length(verts) || throw(ArgumentError("Expected one operator per vertex."))

    return op_strings, verts, coeff
end

# Map each vertex to its operator, defaulting to the identity "I" off the observable's support. An
# operator is a name, or a tensor if it changes the charge of its site.
function op_string_function(tns, op_strings, vs)
    s = siteinds(tns)
    graded = any(v -> any(isgraded, s[v]), vs)
    op_dict = Dict(zip(vs, graded ? charge_linked_operators(op_strings, [only(s[v]) for v in vs]) : op_strings))
    return v -> get(op_dict, v, "I")
end

observables_vertices(observable::Tuple, g::Graph) = collect_vertices(g, observable[2])
observables_vertices(observables::Vector{<:Tuple}, g::Graph) = unique(collect(Iterators.flatten(observables_vertices(obs, g) for obs in observables)))

observable_groups(observable::Tuple, g::Graph) = [observables_vertices(observable, g)]
observable_groups(observables::Vector{<:Tuple}, g::Graph) = [observables_vertices(o, g) for o in observables]

# The boundary MPS partitioning ("row" or "col") that keeps every group of vertices within one
# partition. Single vertices sit in every row and column, so they constrain nothing; with no
# constraint at all, rows are used.
function boundarymps_partitioning(groups::Vector{<:Vector})
    groups = filter(vs -> length(vs) > 1, groups)
    all(vs -> allequal(first.(vs)), groups) && return "row"
    all(vs -> allequal(last.(vs)), groups) && return "col"
    return error("Vertices must all be aligned in either the same column or the same row to use boundary MPS.")
end
