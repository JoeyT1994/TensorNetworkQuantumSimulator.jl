#TODO: Make this show() nicely.
struct BoundaryMPSCache{V, N <: AbstractTensorNetwork{V}, M <: MessageDict} <: AbstractBeliefPropagationCache{V}
    network::N
    messages::M
    supergraph::PartitionedGraph
    partition_graphs::Dictionary{Partition, Graph{V}}
    sorted_edges::Dictionary{PartitionEdge, Vector{Edge}}
    env_maxdim::Int
    contraction_sequences::Dictionary{Pair, Vector}
end

function BoundaryMPSCache(tn::AbstractTensorNetwork{V}, messages, supergraph, sorted_es, env_maxdim, sequences) where {V}
    # Each partition is a fixed line. Building its induced graph allocates a
    # work vector the size of the entire lattice, so reuse it across sweeps.
    ps = partitions(supergraph)
    lines = Dictionary{Partition, Graph{V}}(ps, [subgraph(supergraph, p) for p in ps])
    return BoundaryMPSCache(tn, messages, supergraph, lines, sorted_es, env_maxdim, sequences)
end

default_update_alg(bmps_cache::BoundaryMPSCache) = "bp"
# The outer sweep over partitions is deliberately not convergence-checked: it runs exactly `maxiter`
# sweeps (one, when the quotient graph is a tree). Convergence is controlled by the inner message
# update instead, via the `tolerance` and `niters` of the "fitting" algorithm.
function set_default_kwargs(alg::Algorithm"bp", bmps_cache::BoundaryMPSCache)
    haskey(alg.kwargs, :tolerance) &&
        @warn "Boundary MPS runs exactly `maxiter` sweeps and ignores `tolerance`; set the tolerance of its message update (`message_update_alg`) instead."
    defaults = (; maxiter = default_bp_maxiter(bmps_cache), edge_sequence = bp_edge_sequence(bmps_cache), verbose = false)
    kwargs = merge(defaults, alg.kwargs)
    message_update_alg = set_default_kwargs(get(kwargs, :message_update_alg, Algorithm(default_message_update_alg(bmps_cache))), bmps_cache)
    return Algorithm("bp"; merge(kwargs, (; message_update_alg, tolerance = nothing))...)
end

function bp_edge_sequence(bmps_cache::BoundaryMPSCache)
    return PartitionEdge.(edge_sweep(quotient(supergraph(bmps_cache))))
end
default_bp_maxiter(bmps_cache::BoundaryMPSCache) = is_tree(quotient(supergraph(bmps_cache))) ? 1 : 5
function default_bmps_message_update_alg(tn)
    if tn isa TensorNetworkState || tn isa BilinearForm || tn isa QuadraticForm
        return "fitting"
    elseif tn isa TensorNetwork
        return "zipup"
    end
    return error("Unrecognized network type. Don't know what BMPS message update alg to use.")
end
default_message_update_alg(bmps_cache::BoundaryMPSCache) = default_bmps_message_update_alg(network(bmps_cache))

default_tolerance(bmps_cache::BoundaryMPSCache) = default_tolerance(scalartype(bmps_cache))
const DEFAULT_BMPS_NITERS = 50
function set_default_kwargs(alg::Algorithm"fitting", bmps_cache::BoundaryMPSCache)
    defaults = (; tolerance = default_tolerance(bmps_cache), niters = DEFAULT_BMPS_NITERS, normalize = true)
    return Algorithm("fitting"; merge(defaults, alg.kwargs)...)
end

function set_default_kwargs(alg::Algorithm"zipup", bmps_cache::BoundaryMPSCache)
    # Zip-up contracts a single layer. Any open physical legs would accumulate across the row.
    tn = network(bmps_cache)
    tn isa TensorNetwork || throw(ArgumentError("Use the default fitting update for states and forms. Zip-up requires a single-layer TensorNetwork."))
    all(v -> isempty(uniqueinds(tn, v)), vertices(tn)) ||
        throw(ArgumentError("Zip-up requires a closed TensorNetwork. Project or contract the open site indices first."))
    return Algorithm("zipup"; merge((; cutoff = 1.0e-12, normalize = true), alg.kwargs)...)
end

# The defaults live in `set_default_kwargs`.
default_bmps_update_kwargs(tn::AbstractTensorNetwork) = (;)

function is_correct_format(bmps_cache::BoundaryMPSCache)
    s = supergraph(bmps_cache)
    effective_graph = quotient(s)
    if !is_ring(effective_graph) && !is_chain(effective_graph)
        error("Upon partitioning, graph does not form a line or ring: can't run boundary MPS")
    end
    for pv in partitions(s)
        if !is_chain(partition_graph(bmps_cache, pv))
            error("There's a partition that does not form a line: can't run boundary MPS")
        end
    end
    return true
end

network(bmps_cache::BoundaryMPSCache) = bmps_cache.network
messages(bmps_cache::BoundaryMPSCache) = bmps_cache.messages
supergraph(bmps_cache::BoundaryMPSCache) = bmps_cache.supergraph
graph(bmps_cache::BoundaryMPSCache) = graph(supergraph(bmps_cache))
env_maxdim(bmps_cache::BoundaryMPSCache) = bmps_cache.env_maxdim
sorted_edges(bmps_cache::BoundaryMPSCache) = bmps_cache.sorted_edges
function sorted_edges(bmps_cache::BoundaryMPSCache, pe::PartitionEdge)
    return sorted_edges(bmps_cache)[pe]
end

#Forward onto the supergraph
for f in [
        :(FastSimpleGraphs.partitions),
        :(FastSimpleGraphs.partition_edges),
    ]
    @eval begin
        function $f(bmps_cache::BoundaryMPSCache, args...; kwargs...)
            return $f(supergraph(bmps_cache), args...; kwargs...)
        end
    end
end

contraction_sequences(bmps_cache::BoundaryMPSCache) = bmps_cache.contraction_sequences

function Base.copy(bmps_cache::BoundaryMPSCache)
    return BoundaryMPSCache(
        copy(network(bmps_cache)),
        copy(messages(bmps_cache)),
        copy(supergraph(bmps_cache)),
        bmps_cache.partition_graphs,
        copy(sorted_edges(bmps_cache)),
        env_maxdim(bmps_cache),
        copy(contraction_sequences(bmps_cache)),
    )
end

#Get the dimension of the virtual index between the two message tensors on pe1 and pe2
function virtual_index_dimension(
        bmps_cache::BoundaryMPSCache,
        e1::Edge,
        e2::Edge,
    )
    es = sorted_edges(bmps_cache, partition_edge(supergraph(bmps_cache), e1))
    i, j = minmax(findfirst(==(e1), es), findfirst(==(e2), es))
    # the dimension of the message legs on the edges above, and below, the bond (Float64: it can be huge)
    legs_dim(es) = prod(Float64(dim(l)) for e in es for l in message_inds(network(bmps_cache), e); init = 1.0)
    return Int(min(legs_dim(es[(i + 1):end]), legs_dim(es[1:(j - 1)]), Float64(env_maxdim(bmps_cache))))
end

function BoundaryMPSCache(
        tn::Union{TensorNetworkState, TensorNetwork, BilinearForm, QuadraticForm},
        env_maxdim::Integer;
        partition_by = "row",
        gauge_state = false,
        set_messages = true,
    )
    env_maxdim > 0 || throw(ArgumentError("env_maxdim must be positive."))
    partition_by in ("row", "col") || throw(ArgumentError("partition_by must be \"row\" or \"col\"."))
    grouping_function = partition_by == "row" ? v -> first(v) : v -> last(v)
    group_sorting_function = partition_by == "row" ? v -> last(v) : v -> first(v)

    if gauge_state && (tn isa TensorNetworkState)
        tn = gauge_and_scale(tn)
    end
    pseudo_edges = linking_edges(graph(tn); by = grouping_function)

    planar_graph = add_edges(graph(tn), pseudo_edges)

    vertex_groups = group_by(grouping_function, vertices(planar_graph))
    for row in vertex_groups
        sort!(row; by = group_sorting_function)
    end
    supergraph = PartitionedGraph(planar_graph, vertex_groups)

    pes = all_quotientedges(supergraph)
    sorted_es = Dictionary{PartitionEdge, Vector{Edge}}(pes, Vector{Edge}[sorted_edges(supergraph, pe) for pe in pes])

    messages = default_messages(tn)
    bmps_cache = BoundaryMPSCache(tn, messages, supergraph, sorted_es, Int(env_maxdim), Dictionary{Pair, Vector}())
    is_correct_format(bmps_cache)
    set_messages && set_interpartition_messages!(bmps_cache, pes)

    return bmps_cache
end

all_quotientedges(pg::PartitionedGraph) = PartitionEdge.(directed_edges(quotient(pg)))
all_quotientedges(bmps_cache::BoundaryMPSCache) = all_quotientedges(supergraph(bmps_cache))

#Initialise all the interpartition message tensors. One-site fitting can't change the charges on the
#links between them, so graded ones start at random with more states than `env_maxdim`, and the first
#fit truncates them to the best ones.
function set_interpartition_messages!(
        bmps_cache::BoundaryMPSCache,
        partition_edges = all_quotientedges(bmps_cache),
    )
    # charged messages of a single layer are only known once the zip-up builds them
    network(bmps_cache) isa TensorNetwork && has_symmetry(network(bmps_cache)) && return bmps_cache
    m_keys = keys(messages(bmps_cache))
    for pe in partition_edges
        es = sorted_edges(bmps_cache, pe)
        for e in es
            if e ∉ m_keys
                setmessage!(bmps_cache, e, default_message(bmps_cache, e))
            end
        end
        set_message_links!(bmps_cache, es)
    end
    return bmps_cache
end

const LINK_OVERSAMPLING = 2
function set_message_links!(bmps_cache::BoundaryMPSCache, es::Vector{<:Edge})
    legs = [inds(message(bmps_cache, e)) for e in es]
    n = length(es)
    graded = any(e -> isgraded(message(bmps_cache, e)), es)
    links = if graded
        [link_index(reduce(vcat, legs[1:i]), reduce(vcat, legs[(i + 1):n]), env_maxdim(bmps_cache);
            tags = "m$(i)$(i + 1)", oversample = LINK_OVERSAMPLING) for i in 1:(n - 1)]
    else
        [fresh_index(index_type(bmps_cache), virtual_index_dimension(bmps_cache, es[i], es[i + 1]); tags = "m$(i)$(i + 1)") for i in 1:(n - 1)]
    end
    # Repeating the identity along a fitted link leaves the first QR with an
    # arbitrary null space. Give both devices the same independent columns.
    if !graded && (network(bmps_cache) isa TensorNetwork || all(l -> dim(l) == 1, links))
        for (i, ind) in enumerate(links)
            m1, m2 = message(bmps_cache, es[i]), message(bmps_cache, es[i + 1])
            t = adapt_like(m1, dense(delta(ind)))
            setmessage!(bmps_cache, es[i], contract(m1, t))
            setmessage!(bmps_cache, es[i + 1], contract(m2, t))
        end
        return bmps_cache
    end
    rng = Xoshiro(1)    # fixed, so that every cache of a network starts the same
    for (i, e) in enumerate(es)
        m = message(bmps_cache, e)
        is = [legs[i]; (i > 1 ? [links[i - 1]] : empty(links)); (i < n ? [dag(links[i])] : empty(links))]
        T = graded ? real(scalartype(m)) : scalartype(m)
        t = random_tensor(rng, T, is)
        scale = norm(t)
        setmessage!(bmps_cache, e, adapt_like(m, iszero(scale) ? t : t / scale))
    end
    return bmps_cache
end

#The bra of a message on `e` that the fitting projects with, and back
message_adjoint(bmps_cache::BoundaryMPSCache, e::Edge, m; kwargs...) =
    metric_dag(m, commoninds(m, message_inds(network(bmps_cache), e)); kwargs...)

#Switch the message tensors on partition edges with their reverse (and dagger them)
function switch_message!(bmps_cache::BoundaryMPSCache, e::Edge)
    me, mer = message(bmps_cache, e), message(bmps_cache, reverse(e))
    setmessage!(bmps_cache, e, message_adjoint(bmps_cache, e, mer; inverse = true))
    setmessage!(bmps_cache, reverse(e), message_adjoint(bmps_cache, e, me))
    return bmps_cache
end

function switch_messages!(bmps_cache::BoundaryMPSCache, pe::PartitionEdge)
    for e in sorted_edges(bmps_cache, pe)
        switch_message!(bmps_cache, e)
    end
    return bmps_cache
end

partition_graph(bmps_cache::BoundaryMPSCache, p::Partition) = bmps_cache.partition_graphs[p]

# A sweep of p only needs the messages entering p and, for a fit, the current
# outgoing MPS. Share the read-only geometry and site tensors. Each worker writes
# to its own message dictionary and contraction orders.
function partition_workspace(cache::BoundaryMPSCache, p::Partition; fitting = nothing)
    ms = default_messages(network(cache))
    function take_messages(pe)
        for e in sorted_edges(cache, pe)
            haskey(messages(cache), e) && set!(ms, e, messages(cache)[e])
        end
    end
    for q in neighbors(quotient(supergraph(cache)), parent(p))
        take_messages(PartitionEdge(q, p))
    end
    isnothing(fitting) || take_messages(fitting)
    return BoundaryMPSCache(network(cache), ms, supergraph(cache), cache.partition_graphs,
        sorted_edges(cache), env_maxdim(cache), Dictionary{Pair, Vector}())
end

function update_partition!(bmps_cache::BoundaryMPSCache, partition::Partition; kwargs...)
    g = partition_graph(bmps_cache, partition)
    seq = edge_sweep(g)
    update_partition!(bmps_cache, seq; kwargs...)
    return bmps_cache
end

# The contraction orders memoised along the way are cleared afterwards, unless `keep_sequences`
# (the fitting sweep inside `update`, which clears them itself when it is done).
function update_partition!(bmps_cache::BoundaryMPSCache, seq::Vector; keep_sequences::Bool = false)
    isempty(seq) && return bmps_cache
    alg = set_default_kwargs(Algorithm("contract", normalize = false), bmps_cache)
    for e in seq
        update_message!(alg, bmps_cache, e)
    end
    keep_sequences || invalidate_contraction_sequences!(bmps_cache)
    return bmps_cache
end

function update_partition(bmps_cache::BoundaryMPSCache, args...)
    bmps_cache = copy(bmps_cache)
    return update_partition!(bmps_cache, args...)
end

#Update the messages to be corrected within the given partitions
function update_partitions!(bmps_cache::BoundaryMPSCache, partitions::Vector{<:Partition})
    if length(partitions) < 2 || !runs_on_threads(network(bmps_cache))
        for p in partitions
            update_partition!(bmps_cache, p)
        end
        return bmps_cache
    end
    updated = independent_map(network(bmps_cache), partitions) do p
        cache = update_partition!(partition_workspace(bmps_cache, p), p)
        return [e => message(cache, e) for e in directed_edges(partition_graph(bmps_cache, p))]
    end
    for messages in updated, (e, m) in messages
        setmessage!(bmps_cache, e, m)
    end
    return bmps_cache
end

function update_partitions!(bmps_cache::BoundaryMPSCache, vertices::Vector{<:Any})
    return update_partitions!(bmps_cache, partitions(bmps_cache, vertices))
end

function update_partitions(bmps_cache::BoundaryMPSCache, args...)
    bmps_cache = copy(bmps_cache)
    return update_partitions!(bmps_cache, args...)
end

# #Move the orthogonality centre one step on an interpartition from the message tensor on pe1 to that on pe2
function gauge_step!(
        alg::Algorithm"fitting",
        bmps_cache::BoundaryMPSCache,
        e1::Edge,
        e2::Edge;
        kwargs...,
    )
    m1, m2 = message(bmps_cache, e1), message(bmps_cache, e2)
    @assert !isempty(commoninds(m1, m2))
    left_inds = uniqueinds(m1, m2)
    m1, Y = tensor_factorize(m1, left_inds; ortho = "left", kwargs...)
    m2 = contract(m2, Y)
    setmessage!(bmps_cache, e1, m1)
    setmessage!(bmps_cache, e2, m2)
    return bmps_cache
end

#Move the orthogonality centre via a sequence of steps between message tensors
function gauge_walk!(
        alg::Algorithm,
        bmps_cache::BoundaryMPSCache,
        seq::Vector;
        kwargs...,
    )
    for (e1, e2) in seq
        gauge_step!(alg, bmps_cache, e1, e2; kwargs...)
    end
    return bmps_cache
end

# Leave the fitted bond and the bond towards the next site open. Closing the latter
# gives the fitted tensor. Closing the former after QR advances the environment.
function fitting_tensor(cache::BoundaryMPSCache, g, e, next_e, sequences)
    v, w = src(e), src(next_e)
    if !isnothing(sequences) && has_edge(g, v, w)
        incoming = Edge(w => v)
        ms = incoming_messages(cache, v; ignore_edges = (reverse(e), incoming))
        partial = contract_memoized(sequences, [ms; bp_factors(cache, v)])
        return contract(partial, message(cache, incoming)), partial
    end
    alg = set_default_kwargs(Algorithm("contract"; normalize = false), cache)
    return updated_message(alg, cache, e), nothing
end

function advance_fit!(alg::Algorithm"fitting", cache::BoundaryMPSCache, g, prev_e, e, partial; truncate_links)
    from, to = reverse(prev_e), reverse(e)
    maxdim = nothing
    if truncate_links && prev_e != e
        link = only(commoninds(message(cache, from), message(cache, to)))
        dim(link) > env_maxdim(cache) && (maxdim = env_maxdim(cache))
    end
    gauge_step!(alg, cache, from, to; maxdim)
    if isnothing(partial)
        update_partition!(cache, shortest_path(g, src(prev_e), src(e)); keep_sequences = true)
    else
        setmessage!(cache, Edge(src(prev_e) => src(e)), contract(partial, message(cache, from)))
    end
    return cache
end

function update_message!(
        alg::Algorithm"fitting", bmps_cache::BoundaryMPSCache, pe::PartitionEdge
    )
    delete_partition_messages!(bmps_cache, src(pe))
    switch_messages!(bmps_cache, pe)
    es = sorted_edges(bmps_cache, pe)
    g = partition_graph(bmps_cache, src(pe))
    update_seq = vcat(es, @view(es[(end - 1):-1:2]))

    init_gauge_seq = [(reverse(es[i]), reverse(es[i - 1])) for i in length(es):-1:2]
    init_update_seq = postorder_edges(g, src(first(update_seq)))
    !isempty(init_gauge_seq) && gauge_walk!(alg, bmps_cache, init_gauge_seq)
    !isempty(init_update_seq) && update_partition!(bmps_cache, init_update_seq; keep_sequences = true)

    # Preserve the original contraction order on outer rows and for graded fits.
    tn = network(bmps_cache)
    reuse = tn isa TensorNetworkState && !isnothing(prev_quotientedge(bmps_cache, pe)) &&
        all(v -> !isgraded(tn[v]), vertices(g))
    sequences = reuse ? Dict{Any, Vector}() : nothing
    prev_cf, prev_e, partial = 0, nothing, nothing
    for i in 1:alg.kwargs.niters
        cf = 0
        if i == alg.kwargs.niters
            push!(update_seq, es[1])
        end
        for (k, update_e) in enumerate(update_seq)
            if !isnothing(prev_e)
                # Truncate wide links only after the first pass across the row.
                advance_fit!(alg, bmps_cache, g, prev_e, update_e, partial; truncate_links = i > 1 || k > length(es))
            end
            next_e = k == length(update_seq) ? first(update_seq) : update_seq[k + 1]
            m, partial = fitting_tensor(bmps_cache, g, update_e, next_e, sequences)
            n = norm(m)
            cf += n
            if alg.kwargs.normalize && n != 0
                m /= n
            end
            setmessage!(bmps_cache, reverse(update_e), message_adjoint(bmps_cache, update_e, m))
            prev_e = update_e
        end
        cf /= length(update_seq)
        epsilon = abs(cf - prev_cf)
        !isnothing(alg.kwargs.tolerance) && epsilon < alg.kwargs.tolerance && break
        prev_cf = cf
    end
    delete_partition_messages!(bmps_cache, src(pe))
    switch_messages!(bmps_cache, pe)
    return bmps_cache
end

# A fit changes other messages on the way. Only publish the fitted MPS.
function updated_message(alg::Algorithm"fitting", cache::BoundaryMPSCache, pe::PartitionEdge)
    work = partition_workspace(cache, src(pe); fitting = pe)
    update_message!(alg, work, pe)
    return [message(work, e) for e in sorted_edges(cache, pe)]
end
setmessage!(bmps_cache::BoundaryMPSCache, pe::PartitionEdge, M::Vector) = set_interpartition_message!(bmps_cache, M, pe)

function prev_quotientedge(bmps_cache::BoundaryMPSCache, pe::PartitionEdge)
    g = quotient(supergraph(bmps_cache))
    vns = neighbors(g, parent(src(pe)))
    length(vns) == 1 && return nothing
    @assert length(vns) == 2
    return PartitionEdge(only(setdiff(vns, [parent(dst(pe))])) => parent(src(pe)))
end

function set_interpartition_message!(bmps_cache::BoundaryMPSCache, M::AbstractVector, pe::PartitionEdge)
    sorted_es = sorted_edges(bmps_cache, pe)
    for i in 1:length(M)
        setmessage!(bmps_cache, sorted_es[i], M[i])
    end
    return bmps_cache
end

# Position-indexed MPS·MPO application with truncation: a zip-up forward sweep followed by a
# right-to-left SVD recompression. Works on a raw `Vector{Tensor}` chain so it needs no MPS/MPO
# wrapper types.
#
#   `mpo`        : the contiguous chain of tensors at positions 1:b.
#   `mps`        : incoming MPS tensors keyed by the position of the `mpo` tensor they attach to
#                  (an arbitrary subset of 1:b; a gap is an MPS bond that hops over a site).
#   `right_inds` : per-position outgoing site legs (`right_inds[i]` may be empty); these become the
#                  site indices of the result, one output tensor per non-empty entry.
#
# Returns the truncated result as a `Vector{Tensor}`, one tensor per non-empty `right_inds[i]`, in
# increasing position order.
function generic_apply(
        mpo::Vector,
        mps::Dictionary{Int},
        right_inds::Vector{<:Vector};
        cutoff = 0.0,
        maxdim = typemax(Int),
        normalize = true,
    )
    b = length(mpo)
    @assert length(right_inds) == b

    # Forward sweep: carry · MPO[i] · MPS[i], peel off the output legs, truncate the new bond.
    out = eltype(mpo)[]
    carry = nothing        # forward environment: singular values + still-open virtual bonds
    left_link = nothing    # bond from the previously emitted output tensor into `carry`
    for i in 1:b
        T = mpo[i]
        haskey(mps, i) && (T = contract(T, mps[i]))
        carry === nothing || (T = contract(carry, T))

        site = right_inds[i]
        if isempty(site)
            carry = T      # internal / left-only / skipped site: just keep threading the bonds
            continue
        end

        keep = left_link === nothing ? site : [site; left_link]
        L, R = tensor_factorize(T, keep; ortho = "left", cutoff, maxdim, tags = "Link,l=$i")
        push!(out, L)
        carry = R
        left_link = only(commoninds(L, R))
    end
    @assert !isempty(out) "generic_apply: no outgoing site indices, nothing to build an MPS from"
    carry === nothing || (out[end] = contract(out[end], carry))   # fold leftover norm / trailing internal tensors in

    # Back sweep: right-to-left SVD recompression (optimal truncation of the forward result).
    for i in length(out):-1:2
        bond = only(commoninds(out[i - 1], out[i]))
        L, R = tensor_factorize(out[i], bond; ortho = "right", cutoff, maxdim, tags = "Link,l=$(i - 1)")
        out[i] = R
        out[i - 1] = contract(out[i - 1], L)
    end

    if normalize
        n = norm(out[1])
        iszero(n) || (out[1] /= n)
    end

    return out
end

# Build the (mpo, mps, right_inds) inputs to `generic_apply` for the outgoing interpartition message
# on `pe`, read directly off the cache geometry (no MPS/MPO wrapper types).
#
# The incoming MPS is sourced either from the cache messages on the previous interpartition
# (`incoming_mps === nothing`, the message-update path) or from a supplied single-layer MPS whose
# tensors are ordered by `sorted_edges(prev_pe)` (the sampling path, where the cache messages are
# doubled ket/bra but only the ket layer is applied). When the source partition is a line endpoint
# there is no previous interpartition, so `mps` comes back empty and the call reduces to compressing
# the MPO chain.
function bmps_apply_inputs(bmps_cache::BoundaryMPSCache, pe::PartitionEdge; incoming_mps = nothing)
    net = network(bmps_cache)
    sorted_vs = sort(vertices(supergraph(bmps_cache), src(pe)))
    pos = Dict(v => i for (i, v) in enumerate(sorted_vs))
    b = length(sorted_vs)

    # One MPO tensor per site (position) of the source partition.
    mpo = [net[v] for v in sorted_vs]

    # Incoming MPS, keyed by the site each tensor attaches to.
    mps = Dictionary{Int, tensor_type(bmps_cache)}()
    prev_pe = prev_quotientedge(bmps_cache, pe)
    if prev_pe !== nothing
        for (k, e) in enumerate(sorted_edges(bmps_cache, prev_pe))   # e = prev_v => current_v
            t = incoming_mps === nothing ? message(bmps_cache, e) : incoming_mps[k]
            set!(mps, pos[dst(e)], t)
        end
    end

    # Outgoing site legs: the network index on each edge of `pe`, keyed by the source site.
    right_inds = [index_type(bmps_cache)[] for _ in 1:b]
    for e in sorted_edges(bmps_cache, pe)            # e = current_v => next_v
        right_inds[pos[src(e)]] = collect(virtualinds(net, e))
    end

    return mpo, mps, right_inds
end

# Update all the message tensors on an interpartition via the position-indexed zip-up apply.
function updated_message(
        alg::Algorithm"zipup",
        bmps_cache::BoundaryMPSCache,
        pe::PartitionEdge;
        maxdim::Integer = env_maxdim(bmps_cache),
    )
    mpo, mps, right_inds = bmps_apply_inputs(bmps_cache, pe)
    return generic_apply(
        mpo, mps, right_inds;
        cutoff = alg.kwargs.cutoff, maxdim, normalize = alg.kwargs.normalize,
    )
end

function update_message!(alg::Algorithm"zipup", cache::BoundaryMPSCache, pe::PartitionEdge; kwargs...)
    return setmessage!(cache, pe, updated_message(alg, cache, pe; kwargs...))
end

function vertex_scalar(bmps_cache::BoundaryMPSCache, partition::Partition)
    g = partition_graph(bmps_cache, partition)
    v = first(center(g))
    update_seq = postorder_edges(g, v)
    bmps_cache = update_partition!(partition_workspace(bmps_cache, partition), update_seq)
    return vertex_scalar(bmps_cache, v)
end

function edge_scalar(bmps_cache::BoundaryMPSCache, pe::PartitionEdge)
    es = sorted_edges(bmps_cache, pe)
    out = nothing
    for e in es
        m = message(bmps_cache, e)
        out = contract(isnothing(out) ? m : contract(out, m), message(bmps_cache, reverse(e)))
    end
    return scalar(out)
end

function delete_partition_messages!(bmps_cache::BoundaryMPSCache, partition::Partition)
    g = partition_graph(bmps_cache, partition)
    es = collect(edges(g))
    es = vcat(es, reverse.(es))
    return deletemessages!(bmps_cache, filter(e -> e ∈ keys(messages(bmps_cache)), es))
end

function delete_interpartition_messages!(bmps_cache::BoundaryMPSCache, pe::PartitionEdge)
    es = sorted_edges(bmps_cache, pe)
    return deletemessages!(bmps_cache, filter(e -> e ∈ keys(messages(bmps_cache)), es))
end

function delete_partition_messages!(bmps_cache::BoundaryMPSCache, partitions::Vector{<:Partition})
    for p in partitions
        delete_partition_messages!(bmps_cache, p)
    end
    return bmps_cache
end

function delete_partition_messages!(bmps_cache::BoundaryMPSCache, vertices::Vector{<:Any})
    return delete_partition_messages!(bmps_cache, partitions(bmps_cache, vertices))
end


function vertex_scalars(
        bmps_cache::BoundaryMPSCache, vertices = partitions(supergraph(bmps_cache)); kwargs...
    )
    return independent_map(v -> vertex_scalar(bmps_cache, v; kwargs...), network(bmps_cache), vertices)
end

function edge_scalars(
        bmps_cache::BoundaryMPSCache, edges = partition_edges(bmps_cache); kwargs...
    )
    return independent_map(e -> edge_scalar(bmps_cache, e; kwargs...), network(bmps_cache), edges)
end

#Sort (bottom to top) edges between pair of partitions in the planargraph
function sorted_edges(pg::PartitionedGraph, pe::PartitionEdge)
    src_vs, dst_vs = vertices(pg, src(pe)), vertices(pg, dst(pe))
    # in the order of the source vertices
    return [Edge(src_v => dst_v) for src_v in src_vs for dst_v in intersect(neighbors(pg, src_v), dst_vs)]
end

function path_contract(
        cache::BoundaryMPSCache, vs::Vector{<:Any}, op_string_f::Function; bmps_messages_up_to_date = false,
        calculate_denom = true
    )

    #For boundary MPS, must stay in partition
    ps = partitions(cache, vs)
    length(ps) > 1 && error("Observable support must be within a single partition (row/ column) of the graph for now.")
    p = only(ps)
    g = partition_graph(cache, p)

    if !bmps_messages_up_to_date
        cache = update_partition!(partition_workspace(cache, p), p)
    end
    denom = calculate_denom ? vertex_scalar(cache, first(vs)) : 0
    length(vs) == 1 && return contract_region(cache, vs, op_string_f), denom

    # The partition is a line: contract along it from one end to the other, each vertex with its
    # messages from the other partitions.
    lvs = leaves(g)
    @assert length(lvs) == 2
    line = [first(lvs); dst.(shortest_path(g, first(lvs), last(lvs)))]
    in_partition = [collect(edges(g)); reverse.(edges(g))]
    m = nothing
    for v in line
        ts = [norm_factors(network(cache), [v]; op_strings = op_string_f); incoming_messages(cache, v; ignore_edges = in_partition)]
        isnothing(m) || push!(ts, m)
        m = contract_optimal(ts)
    end
    return m, denom
end
