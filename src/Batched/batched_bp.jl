# Belief propagation on the norm network of a state, with every message of a stage updated in one
# batch. The vertices are coloured so that neighbours differ; a stage updates all the messages
# leaving one colour from the latest messages of the others, so a sweep over the stages spreads
# information as a sequential sweep does (two stages on a bipartite lattice). The messages live in
# one device array per bond dimension, as H[b′, b, slot].

# The messages leaving vertices of one colour whose site tensors share a shape.
struct BatchedBPGroup
    X::Any                      # the site tensors as (ext..., site, bond, member)
    in_dims::Vector{Int}        # per external leg: the bond dimension of its incoming messages
    ins::Vector{Vector{Int}}    # per external leg: their slots, one per member
    out_dim::Int
    outs::Vector{Int}           # the slots of the outgoing messages
end

struct BatchedBP{E}
    edges::Vector{E}            # the directed edges
    bonds::Vector{Index}
    slots::Vector{Int}          # where each edge's message sits in the stack of its bond dimension
    stages::Vector{Vector{BatchedBPGroup}}
end

# An explicit edge sequence disables batching when the BP options are resolved.
function use_batched_bp(alg::Algorithm"bp", bpc::BeliefPropagationCache)
    choice = get(alg.kwargs, :batched, nothing)
    choice === false && return false
    choice === true && check_batching(network(bpc))
    network(bpc) isa TensorNetworkState && !isempty(vertices(bpc)) || return false
    update_alg = alg.kwargs.message_update_alg
    update_alg isa Algorithm"contract" && update_alg.kwargs.normalize || return false
    # one sequential sweep of a tree is exact, which no batched schedule matches
    is_tree(graph(bpc)) && return false
    return choice === true || batched_device(device_reference(network(bpc)))
end

# Stack the site tensors by stage and shape, or `nothing` if the network does not fit a batch.
function BatchedBP(ψ::TensorNetworkState, ref, ::Type{T}; check_convergence = true) where {T}
    g = graph(ψ)
    es = collect(directed_edges(g))
    isempty(es) && return nothing
    bond = Dict{Tuple{vertextype(g), vertextype(g)}, Index}()
    site_elements = message_elements = gathered_elements = 0
    for v in vertices(g)
        t = ψ[v]
        nbrs = neighbors(g, v)
        length(inds(t)) == length(nbrs) + length(siteinds(ψ, v)) || return nothing
        any(isgraded, inds(t)) && return nothing
        for n in nbrs
            bs = commoninds(t, ψ[n])
            length(bs) == 1 || return nothing
            bond[(v, n)] = only(bs)
            # Each incoming matrix is gathered for every other outgoing leg.
            nentries = dim(only(bs))^2
            message_elements += nentries
            gathered_elements += (length(nbrs) - 1) * nentries
        end
        site_elements += dim(t) * length(nbrs)
    end
    # Conservative bound for the staged sweep, including a snapshot and double
    # precision overlaps when checking convergence. CUDA can reuse message slots.
    sweep_bytes = sizeof(T) * (3 * site_elements + 2 * message_elements + gathered_elements)
    if check_convergence
        sweep_bytes += sizeof(T) * message_elements
        W = promote_type(T, Float64)
        check_bytes = sizeof(T) * (site_elements + 2 * message_elements) + 3 * sizeof(W) * message_elements
        sweep_bytes = max(sweep_bytes, check_bytes)
    end
    sweep_bytes <= TensorInterface.free_memory(ref) || return nothing

    bonds = Index[bond[(src(e), dst(e))] for e in es]
    counts = Dict{Int, Int}()
    slots = map(b -> counts[dim(b)] = get(counts, dim(b), 0) + 1, bonds)
    index = Dict(e => i for (i, e) in enumerate(es))
    colour = vertex_colouring(g)
    stages = [Dict{Any, Any}() for _ in 1:maximum(values(colour))]
    for (i, e) in enumerate(es)
        v, w = src(e), dst(e)
        nbrs = [n for n in neighbors(g, v) if n != w]
        ext = Index[bond[(v, n)] for n in nbrs]
        sites = siteinds(ψ, v)
        shape = (dim.(ext)..., prod(dim, sites; init = 1), dim(bonds[i]))
        tensors, ins, outs = get!(stages[colour[v]], shape) do
            (Tuple{Tensor, Vector{Index}}[], [Int[] for _ in nbrs], Int[])
        end
        push!(tensors, (ψ[v], Index[ext..., sites..., bonds[i]]))
        for (j, n) in enumerate(nbrs)
            push!(ins[j], slots[index[Edge(n => v)]])
        end
        push!(outs, slots[i])
    end
    # Each norm message is quadratic in the site tensor. Scale the packed
    # copies once so squaring the messages to normalize them stays in range.
    function packed_sites(tensors, shape)
        X = stack_tensors(ref, T, tensors, shape)
        flat = reshape(X, :, length(tensors))
        scale = maximum(abs, flat; dims = 1)
        flat ./= ifelse.(iszero.(scale), one(eltype(scale)), scale)
        return X
    end
    groups(stage) = [
        BatchedBPGroup(packed_sites(tensors, shape), Int[shape[1:(end - 2)]...], ins, shape[end], outs)
            for (shape, (tensors, ins, outs)) in stage
    ]
    return BatchedBP(es, bonds, slots, map(groups, stages))
end

# The messages of the cache as one stack per bond dimension, with identities where it has none.
# `nothing` if a stored message does not have the legs or the scalar type of a batch.
function batched_messages(bp::BatchedBP, bpc::BeliefPropagationCache, ref, ::Type{T}) where {T}
    counts = Dict{Int, Int}()
    for b in bp.bonds
        counts[dim(b)] = get(counts, dim(b), 0) + 1
    end
    H = Dict{Int, Any}()
    stored = messages(bpc)
    complete = all(e -> haskey(stored, e), bp.edges)
    for (D, n) in counts
        stack = similar(ref, T, D, D, n)
        if !complete
            fill!(stack, zero(T))
            reshape(stack, D * D, n)[1:(D + 1):end, :] .= T(1 / sqrt(D))
        end
        H[D] = stack
    end
    for (e, b, slot) in zip(bp.edges, bp.bonds, bp.slots)
        haskey(stored, e) || continue
        m = stored[e]
        m isa Tensor && issetequal(inds(m), (b, prime(b))) || return nothing
        promote_type(scalartype(m), T) == T || return nothing
        a = TensorInterface.array(m, prime(b), b)
        D = dim(b)
        copyto!(H[D], (slot - 1) * D * D + 1, eltype(a) == T ? a : T.(a), 1, D * D)
    end
    return H
end

# Unit 2-norm with the phase of the element sum divided out, as `normalize_message`.
function normalize_messages!(H)
    n = sqrt.(sum(abs2, H; dims = (1, 2)))
    s = sum(H; dims = (1, 2))
    tol = sqrt(eps(real(eltype(H))))
    H ./= ifelse.(iszero.(n), one(eltype(H)), n .* ifelse.(abs.(s) .> tol .* n, s ./ abs.(s), one(eltype(H))))
    return H
end

function sweep!(bp::BatchedBP, H)
    for stage in bp.stages
        # every message of the stage is computed before any is written
        updated = map(stage) do group
            X = group.X
            nb = length(group.outs)
            incoming = [H[D][:, :, slots] for (D, slots) in zip(group.in_dims, group.ins)]
            Y = mode_products('N', X, incoming)
            foreach(release!, incoming)
            D = group.out_dim
            ket, bra = reshape(Y, :, D, nb), reshape(X, :, D, nb)
            new = normalize_messages!(batched_mul('C', 'N', bra, ket))
            release_unless(X, bra, ket, Y)
            new
        end
        for (group, new) in zip(stage, updated)
            H[group.out_dim][:, :, group.outs] = new
            release!(new)
        end
    end
    return H
end

# Squared norms and overlap for one pair in either batched BP implementation.
@inline function message_distance(overlap, a², b²)
    (iszero(a²) || iszero(b²)) && return a² == b² ? 0.0 : 1.0
    return max(0.0, 1 - abs2(overlap) / (a² * b²))
end

# The average of 1 - |⟨a, b⟩|² / (‖a‖‖b‖)² over the messages, in double precision as `message_diff`.
function message_change(H, previous)
    total, count = 0.0, 0
    for (D, new) in H
        W = promote_type(eltype(new), Float64)
        a, b = W.(new), W.(previous[D])
        overlap = sum(conj.(a) .* b; dims = (1, 2))
        total += sum(message_distance.(overlap, sum(abs2, a; dims = (1, 2)), sum(abs2, b; dims = (1, 2))))
        count += size(new, 3)
    end
    return total / count
end

# Prepare any device-specific sweep data once per BP update.
bp_stepper(ref, bp, H, check) = staged_bp_stepper(bp, H, check)
function staged_bp_stepper(bp, H, check)
    function step!()
        check || return (sweep!(bp, H); nothing)
        previous = Dict(D => copy(A) for (D, A) in H)
        sweep!(bp, H)
        change = message_change(H, previous)
        foreach(release!, values(previous))
        return change
    end
    return step!
end

# Run the update `alg` on the cache in place with batched sweeps. Returns whether it did: `false`
# leaves the cache as it was, for the sequential update.
function batched_update!(alg::Algorithm"bp", bpc::BeliefPropagationCache)
    use_batched_bp(alg, bpc) || return false
    ψ = network(bpc)
    T = scalartype(ψ)
    T <: LinearAlgebra.BlasFloat || return false
    any(v -> isgraded(ψ[v]), vertices(ψ)) && return batched_symmetric_update!(alg, bpc)
    ref = device_reference(ψ)
    tolerance = alg.kwargs.tolerance
    bp = BatchedBP(ψ, ref, T; check_convergence = !isnothing(tolerance))
    isnothing(bp) && return false
    H = batched_messages(bp, bpc, ref, T)
    isnothing(H) && return false

    step! = bp_stepper(ref, bp, H, !isnothing(tolerance))
    iterate_to_convergence(step!, alg.kwargs.maxiter, tolerance; name = "BP", verbose = alg.kwargs.verbose)

    for (e, b, slot) in zip(bp.edges, bp.bonds, bp.slots)
        setmessage!(bpc, e, wrap_array(matrix_slice(H[dim(b)], slot), (prime(b), b)))
    end
    # the stacked site tensors are spent; the messages keep their own hold on the stacks they are in
    for stage in bp.stages, group in stage
        release!(group.X)
    end
    return true
end
batched_update!(alg, bpc) = false
