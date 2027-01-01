using Adapt

abstract type AbstractBeliefPropagationCache{V} <: AbstractGraph{V} end

#Interface
messages(bp_cache::AbstractBeliefPropagationCache) = not_implemented()
contraction_sequences(bp_cache::AbstractBeliefPropagationCache) = not_implemented()

const MessageDict = Dictionary{<:Edge}
# A message is a tensor, or a vector of the tensors of its layers.
default_messages(tn) = (T = tensor_type(tn); Dictionary{Edge, Union{T, Vector{T}}}())
tensor_type(cache::AbstractBeliefPropagationCache) = tensor_type(network(cache))
index_type(cache::AbstractBeliefPropagationCache) = index_type(network(cache))

function rescale_messages!(
        bp_cache::AbstractBeliefPropagationCache, edges::Vector{<:AbstractEdge}; kwargs...
    )
    return not_implemented()
end
function rescale_vertices!(
        bp_cache::AbstractBeliefPropagationCache, vertices::Vector; kwargs...
    )
    return not_implemented()
end

function vertex_scalar(bp_cache::AbstractBeliefPropagationCache, vertex)
    incoming_ms = incoming_messages(bp_cache, vertex)
    fast = norm_scalar_kernel(network(bp_cache), [vertex], incoming_ms; op_strings = v -> "I")
    fast !== nothing && return fast
    return scalar(contract_optimal([bp_factors(bp_cache, vertex); incoming_ms]))
end

function edge_scalar(
        bp_cache::AbstractBeliefPropagationCache, edge::AbstractEdge; kwargs...
    )
    return not_implemented()
end

network(bp_cache::AbstractBeliefPropagationCache) = not_implemented()
graph(bp_cache::AbstractBeliefPropagationCache) = not_implemented()

#Forward onto the network
for f in [
        :(bp_factors),
        :(default_bp_maxiter),
        :(virtualinds),
        :datatype,
        :scalartype,
        :(maxvirtualdim),
        :(default_message),
        :(siteinds),
    ]
    @eval begin
        function $f(bp_cache::AbstractBeliefPropagationCache, args...; kwargs...)
            return $f(network(bp_cache), args...; kwargs...)
        end
    end
end

function invalidate_contraction_sequences!(bp_cache::AbstractBeliefPropagationCache)
    seq_cache = contraction_sequences(bp_cache)
    !isnothing(seq_cache) && empty!(seq_cache)
    return bp_cache
end

function setindex_preserve!(bp_cache::AbstractBeliefPropagationCache, value, vertex)
    setindex_preserve!(network(bp_cache), value, vertex)
    return bp_cache
end

#Functions derived from the interface
function deletemessage!(bp_cache::AbstractBeliefPropagationCache, e::AbstractEdge)
    ms = messages(bp_cache)
    delete!(ms, e)
    return bp_cache
end

function setmessage!(bp_cache::AbstractBeliefPropagationCache, e::AbstractEdge, message)
    ms = messages(bp_cache)
    set!(ms, e, message)
    return bp_cache
end

function message(bp_cache::AbstractBeliefPropagationCache, edge::AbstractEdge; kwargs...)
    ms = messages(bp_cache)
    return get(() -> default_message(bp_cache, edge; kwargs...), ms, edge)
end

function messages(bp_cache::AbstractBeliefPropagationCache, edges::Vector{<:AbstractEdge})
    ms = tensor_type(bp_cache)[]
    for e in edges
        m = message(bp_cache, e)
        if !(m isa Vector)
            push!(ms, m)
        else
            append!(ms, m)
        end
    end
    return ms
end

function setmessages!(bp_cache::AbstractBeliefPropagationCache, edges, messages)
    for (e, m) in zip(edges, messages)
        setmessage!(bp_cache, e, m)
    end
    return bp_cache
end

function deletemessages!(
        bp_cache::AbstractBeliefPropagationCache, edges::Vector{<:AbstractEdge} = collect(edges(bp_cache))
    )
    for e in edges
        deletemessage!(bp_cache, e)
    end
    return bp_cache
end

function vertex_scalars(
        bp_cache::AbstractBeliefPropagationCache, vertices = collect(vertices(bp_cache)); kwargs...
    )
    return independent_map(v -> vertex_scalar(bp_cache, v; kwargs...), network(bp_cache), vertices)
end

function edge_scalars(
        bp_cache::AbstractBeliefPropagationCache, edges = edges(bp_cache); kwargs...
    )
    return independent_map(e -> edge_scalar(bp_cache, e; kwargs...), network(bp_cache), edges)
end

function scalar_factors_quotient(bp_cache::AbstractBeliefPropagationCache)
    return vertex_scalars(bp_cache), edge_scalars(bp_cache)
end

# A message update needs only the neighbours of the sending vertex. Avoid
# constructing the complement of the region in the entire graph.
function incoming_messages(bp_cache::AbstractBeliefPropagationCache, vs::Vector; ignore_edges = ())
    if length(vs) == 1
        v = only(vs)
        incoming = incident_edges(bp_cache, v; dir = :in)
        filter!(e -> src(e) != v && e ∉ ignore_edges, incoming)
        return messages(bp_cache, incoming)
    end
    region = Set(vs)
    incoming = edgetype(bp_cache)[]
    for v in region, e in incident_edges(bp_cache, v; dir = :in)
        src(e) ∉ region && e ∉ ignore_edges && push!(incoming, e)
    end
    return messages(bp_cache, incoming)
end

function incoming_messages(bp_cache::AbstractBeliefPropagationCache, vertex; kwargs...)
    return incoming_messages(bp_cache, [vertex]; kwargs...)
end

# Only separated sites need a Steiner tree to connect them.
function observable_region(bp_cache::AbstractBeliefPropagationCache, vs)
    length(vs) == 1 && return vs
    length(vs) == 2 && has_edge(graph(bp_cache), vs...) && return vs
    return collect(vertices(steiner_tree(network(bp_cache), vs)))
end

# The norm network on `region`, with operators from `op_strings`, contracted against its environment.
function contract_region(
        bp_cache::AbstractBeliefPropagationCache, region, op_strings::Function;
        incoming_ms = incoming_messages(bp_cache, region)
    )
    #TODO: If there are a lot of tensors here, (more than 100 say), we need to think about defining a custom sequence as optimal may be too slow
    return contract_optimal([norm_factors(network(bp_cache), region; op_strings); incoming_ms])
end

# `contract_region` as a scalar, through the backend's fused kernel where it has one.
function region_scalar(bp_cache::AbstractBeliefPropagationCache, region, op_strings::Function)
    incoming_ms = incoming_messages(bp_cache, region)
    fast = norm_scalar_kernel(network(bp_cache), region, incoming_ms; op_strings)
    fast !== nothing && return fast
    return scalar(contract_region(bp_cache, region, op_strings; incoming_ms))
end

# The message on `edge` recomputed from the cache. The same list recurs every sweep, so its
# contraction order is memoised in the cache; `update` and `update_partition!` clear the memo when
# they are done. The factors of a vertex go into every message leaving it, and are kept in `factors`.
function updated_message(
        alg::Algorithm"contract", bp_cache::AbstractBeliefPropagationCache, edge::Edge; factors = Dict()
    )
    vertex = src(edge)
    incoming_ms = incoming_messages(bp_cache, vertex; ignore_edges = (reverse(edge),))
    m = norm_message_kernel(network(bp_cache), vertex, incoming_ms)
    if isnothing(m)
        ts = [incoming_ms; shared_get!(() -> bp_factors(bp_cache, vertex), factors, vertex)]
        sequence = shared_get!(contraction_sequences(bp_cache), vertex => edge) do
            contraction_sequence(ts; alg = alg.kwargs.sequence_alg)
        end
        m = contract(ts; sequence)
    end
    return alg.kwargs.normalize ? normalize_message(m) : m
end

function update_message!(alg::Algorithm"contract", bp_cache::AbstractBeliefPropagationCache, edge::AbstractEdge; kwargs...)
    return setmessage!(bp_cache, edge, updated_message(alg, bp_cache, edge; kwargs...))
end

# Unit 2-norm (the element sum can cancel for signed or complex networks), with the phase of the
# sum divided out so that roundoff phases do not accumulate around loops.
function normalize_message(m)
    n = norm(m)
    iszero(n) && return m
    # with fermions the entries depend on the order of the legs, but not those of the matrix
    s = is_fermionic(m) ? sum(matrix(gram(m), inds(m; plev = 0), inds(m; plev = 1))) : sum(m)
    phase = abs(s) > sqrt(eps(real(typeof(s)))) * n ? s / abs(s) : one(s)
    return m / (n * phase)
end

function updated_message(
        bp_cache::AbstractBeliefPropagationCache,
        edge::Edge;
        alg = default_message_update_alg(bp_cache),
        kwargs...,
    )
    return updated_message(set_default_kwargs(Algorithm(alg; kwargs...), bp_cache), bp_cache, edge)
end

"""
    update_iteration!(alg::Algorithm"bp", bpc, edges; diff = false, groups = nothing)

Update the messages on `edges` in sequence, or on the Julia threads if `groups` divides them into
messages to compute at the same time (see `independent_groups`). Returns the average change of the
messages if `diff`, otherwise `nothing`.
"""
function update_iteration!(
        alg::Algorithm"bp", bpc::AbstractBeliefPropagationCache, edges::Vector;
        diff::Bool = false, groups = nothing, kwargs...
    )
    message_alg = alg.kwargs.message_update_alg
    total = 0.0
    if isnothing(groups)
        for e in edges
            previous = diff ? message(bpc, e) : nothing
            update_message!(message_alg, bpc, e; kwargs...)
            diff && (total += message_diff(message(bpc, e), previous))
        end
    else
        for group in groups
            # the threads only read the cache
            updated = threaded_map(group) do e
                m = updated_message(message_alg, bpc, e; kwargs...)
                return m, diff ? message_diff(m, message(bpc, e)) : 0.0
            end
            for (e, (m, change)) in zip(group, updated)
                setmessage!(bpc, e, m)
                total += change
            end
        end
    end
    return diff ? total / length(edges) : nothing
end

# Divide a sequence of edges into groups whose messages can be computed at the same time, with the same
# result as in sequence. A message reads those into its source, so it goes after the ones updated earlier
# in the sequence, and not after the ones updated later.
function independent_groups(edges::Vector{E}) where {E}
    incoming = group_by(dst, edges)
    updated, read = Dict{E, Int}(), Dict{E, Int}()    # the last group to do so
    groups = Vector{E}[]
    for e in edges
        inputs = filter(i -> src(i) != dst(e), get(incoming, src(e), E[]))
        after = maximum(i -> get(updated, i, 0), [inputs; e])
        k = max(after + 1, get(read, e, 1))
        updated[e] = k
        foreach(i -> read[i] = max(get(read, i, 1), k), inputs)
        k > length(groups) && push!(groups, E[])
        push!(groups[k], e)
    end
    return groups
end

# The edges by the colour of their source, neighbours having different ones, so that all the messages of a
# colour are independent. Those with the most work go first.
function coloured_edges(bpc::AbstractBeliefPropagationCache, edges::Vector)
    g = graph(bpc)
    colour = vertex_colouring(g)
    return sort(edges; by = e -> (colour[src(e)], -length(neighbors(g, src(e)))))
end

# On a fresh loopy network, many neighbours need the same initial message
# before its first update. Resolve precision and device just once per network.
function initialize_messages!(bpc::AbstractBeliefPropagationCache, edges::Vector)
    if bpc isa BeliefPropagationCache && isempty(messages(bpc)) && !is_tree(graph(bpc))
        tn = network(bpc)
        adapt_message = tensor_adapter(tn)
        for e in edges
            setmessage!(bpc, e, default_message(tn, e, adapt_message))
        end
    end
    return bpc
end

# Repeat `step!()`, which returns how much it changed things (or `nothing`), up to `maxiter` times,
# stopping once the change is at most `tolerance` (never, if `tolerance` is `nothing`). Reports the
# outcome as `name` and returns the number of steps taken.
function iterate_to_convergence(step!, maxiter::Integer, tolerance; name, verbose::Bool = false)
    change = nothing
    for i in 1:maxiter
        change = step!()
        if !isnothing(tolerance) && !isnothing(change) && change <= tolerance
            verbose && println("$name converged after $i iterations.")
            return i
        end
    end
    if !isnothing(tolerance)
        msg = "$name did not converge to tolerance $tolerance after $maxiter iterations (final change: $change)."
        verbose ? println(msg) : @warn(msg)
    end
    return maxiter
end

function update(alg::Algorithm"bp", bpc::AbstractBeliefPropagationCache)
    isnothing(alg.kwargs.maxiter) && error("You need to specify a number of iterations for BP!")
    bpc = copy(bpc)
    invalidate_contraction_sequences!(bpc)
    es = alg.kwargs.edge_sequence
    isempty(es) && return bpc
    batched_update!(alg, bpc) && return bpc
    initialize_messages!(bpc, es)
    groups = nothing
    if runs_on_threads(network(bpc))
        # The coloured order has the largest groups, but on a tree the sequence is exact after one sweep.
        recolour = bpc isa BeliefPropagationCache && isnothing(alg.kwargs.batched) && !is_tree(graph(bpc))
        groups = independent_groups(recolour ? coloured_edges(bpc, es) : es)
    end
    # The network stays as it is, so the factors of a vertex serve all sweeps.
    kept = bpc isa BeliefPropagationCache ? (; factors = Dict{Any, Vector}()) : (;)
    step!() = update_iteration!(alg, bpc, es; groups, diff = !isnothing(alg.kwargs.tolerance), kept...)
    # the fused kernels share one set of scratch buffers across all the sweeps
    with_kernel_workspace() do
        iterate_to_convergence(step!, alg.kwargs.maxiter, alg.kwargs.tolerance; name = "BP", verbose = alg.kwargs.verbose)
    end
    invalidate_contraction_sequences!(bpc)
    return bpc
end

function update(bpc::AbstractBeliefPropagationCache; alg = default_update_alg(bpc), kwargs...)
    return update(set_default_kwargs(Algorithm(alg; kwargs...), bpc), bpc)
end

#Adapt interface for changing device
function map_messages(f, bp_cache::AbstractBeliefPropagationCache, es = keys(messages(bp_cache)))
    bp_cache = copy(bp_cache)
    for e in es
        setmessage!(bp_cache, e, f(message(bp_cache, e)))
    end
    return bp_cache
end
function map_factors(f, bp_cache::AbstractBeliefPropagationCache, vs = vertices(bp_cache))
    bp_cache = copy(bp_cache)
    map_tensors!(f, network(bp_cache), vs)
    return bp_cache
end
function adapt_messages(to, bp_cache::AbstractBeliefPropagationCache, args...)
    adapt_message(m) = m isa AbstractVector ? map(adapt(to), m) : adapt(to, m)
    return map_messages(adapt_message, bp_cache, args...)
end
function adapt_factors(to, bp_cache::AbstractBeliefPropagationCache, args...)
    return map_factors(adapt(to), bp_cache, args...)
end

function Adapt.adapt_structure(to, bpc::AbstractBeliefPropagationCache)
    bpc = adapt_messages(to, bpc)
    bpc = adapt_factors(to, bpc)
    return bpc
end

# The logarithm, on the principal branch for negative reals.
principal_log(z) = real(z) < 0 ? log(complex(z)) : log(z)

"""
    freenergy(cache)

The free energy `-ln Z` of the network the cache was built from, `Z` being its contraction as the
cache estimates it (for BP and boundary MPS, the ratio of its vertex to its edge scalars). A zero
edge scalar (e.g. between orthogonal states) is taken as `Z = 0`, so the free energy is `Inf`.
"""
function freenergy(bp_cache::AbstractBeliefPropagationCache)
    numerator_terms, denominator_terms = scalar_factors_quotient(bp_cache)
    any(iszero, denominator_terms) && return Inf
    return sum(principal_log, denominator_terms; init = 0) - sum(principal_log, numerator_terms; init = 0)
end

"""
    partitionfunction(cache)

The contraction `Z = exp(-freenergy(cache))` of the network the cache was built from.
"""
partitionfunction(cache::AbstractBeliefPropagationCache) = exp(-freenergy(cache))

function rescale_messages!(bp_cache::AbstractBeliefPropagationCache, edge::AbstractEdge)
    return rescale_messages!(bp_cache, [edge])
end

function rescale_messages!(bp_cache::AbstractBeliefPropagationCache)
    return rescale_messages!(bp_cache, collect(edges(bp_cache)))
end

function rescale_vertices!(bpc::AbstractBeliefPropagationCache; kwargs...)
    return rescale_vertices!(bpc, collect(vertices(bpc)); kwargs...)
end

function rescale!(bpc::AbstractBeliefPropagationCache, args...; kwargs...)
    rescale_messages!(bpc)
    rescale_vertices!(bpc, args...; kwargs...)
    return bpc
end

function rescale(bpc::AbstractBeliefPropagationCache, args...; kwargs...)
    bpc = copy(bpc)
    rescale!(bpc, args...; kwargs...)
    return bpc
end
