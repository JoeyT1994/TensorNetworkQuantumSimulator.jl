# Belief propagation and gate layers for tensors with a symmetry, on batches of tensors (see
# `TensorInterface.batch`). Unlike the arrays of batched_bp.jl and batched_gates.jl, these can hold
# tensors of any sizes and charges. Neighbouring steps have the same shape in both: weight or absorb
# every external leg in turn, then close the tensor or split it.
using .TensorInterface: batch, batched_contract, batched_inner, batched_scale, batched_qr

# The outgoing messages of some vertices, as a range of the batch of all messages
struct MessageGroup
    outs::UnitRange{Int}
    tensors::Vector{Int}        # the position of the vertex each leaves from
    ins::Vector{Vector{Int}}    # per external leg: its incoming message for each member
end

# Unit norm, with the phase that makes the trace of the message, as a positive matrix, positive
function normalize_messages(ms, identities, plans)
    n = sqrt.(real.(batched_inner(ms, ms; plans)))
    s = batched_inner(identities, ms; plans)
    tol = sqrt(eps(real(scalartype(ms))))
    return batched_scale(ms, ifelse.(iszero.(n), one(eltype(s)), ifelse.(abs.(s) .> tol .* n, conj.(s) ./ abs.(s), one(eltype(s))) ./ n); plans)
end

# As `batched_update!`, for a network in which some tensor has a symmetry.
function batched_symmetric_update!(alg::Algorithm"bp", bpc::BeliefPropagationCache)
    ψ = network(bpc)
    g = graph(ψ)
    vs = collect(vertices(g))
    isempty(edges(g)) && return false
    ref = device_reference(ψ)
    # The sweep needs kets, bras, factors, products and messages. The initial
    # inner products temporarily pad every site to the largest site size.
    sizes = [sizeof(ψ[v]) for v in vs]
    required = max(12 * sum(sizes), 6 * length(vs) * maximum(sizes))
    required <= TensorInterface.free_memory(ref) || return false

    # Every message has a place in one batch, by stage and degree.
    colour = vertex_colouring(g)
    position = Dict(v => k for (k, v) in enumerate(vs))
    es = sort!(collect(directed_edges(g)); by = e -> (colour[src(e)], degree(g, src(e))))
    slot = Dict(e => k for (k, e) in enumerate(es))
    stages = [MessageGroup[] for _ in 1:maximum(values(colour))]
    for members in split_by(k -> (colour[src(es[k])], degree(g, src(es[k]))), eachindex(es))
        incoming = [[slot[Edge(n => src(es[k]))] for n in neighbors(g, src(es[k])) if n != dst(es[k])] for k in members]
        ins = [getindex.(incoming, j) for j in eachindex(first(incoming))]
        push!(stages[colour[src(es[first(members)])]], MessageGroup(members, [position[src(es[k])] for k in members], ins))
    end

    identities = batch(Tensor[default_message(ψ, e) for e in es])
    ms = batch(Tensor[message(bpc, e) for e in es])
    scalartype(ms) == scalartype(ψ) || return false
    # As in BatchedBP, remove the arbitrary site scales before the first sweep.
    sites = batch(Tensor[ψ[v] for v in vs])
    norms = sqrt.(real.(batched_inner(sites, sites)))
    kets = batched_scale(sites, ifelse.(iszero.(norms), one(eltype(norms)), inv.(norms)))
    release!(sites)
    virtual = [reduce(vcat, [commoninds(ψ[v], ψ[n]) for n in neighbors(g, v)]; init = Index[]) for v in vs]
    bras = dag(prime(kets, virtual))
    plans = Dict{Any, Any}()

    function step!()
        previous = isnothing(alg.kwargs.tolerance) ? nothing : copy(ms)
        for stage in stages
            # every message of the stage is computed before any is written
            updated = map(stage) do group
                t = kets[group.tensors]
                for ins in group.ins
                    next = batched_contract(t, ms[ins]; plans)
                    t === kets || release_step!(t, kets)
                    t = next
                end
                new = batched_contract(t, bras[group.tensors]; plans)
                release_step!(t, kets)
                normalize_messages(new, identities[group.outs], plans)
            end
            foreach((group, new) -> (ms[group.outs] = new; release!(new)), stage, updated)
        end
        isnothing(previous) && return nothing
        overlap = batched_inner(ms, previous; plans)
        a² = real.(batched_inner(ms, ms; plans))
        b² = real.(batched_inner(previous, previous; plans))
        return sum(message_distance.(overlap, a², b²)) / length(es)
    end
    iterate_to_convergence(step!, alg.kwargs.maxiter, alg.kwargs.tolerance; name = "BP", verbose = alg.kwargs.verbose)

    foreach((e, m) -> setmessage!(bpc, e, m), es, ms)
    foreach(release!, (kets, bras, identities))
    return true
end
release_step!(t, source) = TensorInterface.shares_data(t, source) || release!(t)

# The runs of equal f(k) in the range `ks`
function split_by(f, ks)
    runs = UnitRange{Int}[]
    for k in ks
        isempty(runs) || f(k) != f(first(runs[end])) ? push!(runs, k:k) : (runs[end] = first(runs[end]):k)
    end
    return runs
end

# One side of a gate: its site tensor, the messages into the other legs, and the legs that stay with
# the gate.
struct SymmetricSide{V}
    vertex::V
    tensor::Tensor
    messages::Vector{Tensor}
    kept::Vector{Index}
end
function SymmetricSide(bpc, gate, v, w)
    t = network(bpc)[v]
    ms = Tensor[message(bpc, Edge(n => v)) for n in neighbors(graph(bpc), v) if n != w]
    return SymmetricSide(v, t, ms, unioninds(commoninds(t, network(bpc)[w]), commoninds(t, gate)))
end

# Vertex-disjoint two-site gates as one batch: the simple update of simple_update.jl, step by step.
# The contractions and the QR run on the device, the small factorisations threaded on the CPU in
# double precision. Returns the truncation errors.
function apply_symmetric_gate_batch!(
        bpc::BeliefPropagationCache, gates, gate_vertices;
        maxdim = nothing, cutoff = nothing, normalize_tensors = true, sqrt_cutoff = nothing, randomized::Bool = false,
    )
    ψ = network(bpc)
    T = scalartype(ψ)
    W = promote_type(T, Float64)
    adapt_batch = tensor_adapter(ψ)
    sqrt_cutoff = something(sqrt_cutoff, 10 * eps(real(T)))
    sides = reduce(vcat, [[SymmetricSide(bpc, o, v, w), SymmetricSide(bpc, o, w, v)] for (o, (v, w)) in zip(gates, gate_vertices)])
    groups = pairs(group_by(k -> length(sides[k].messages), eachindex(sides)))
    weights = Dict{Int, Any}()
    Qs = Dict{Int, Any}()
    Rs = Vector{Tensor}(undef, length(sides))
    for (z, members) in groups
        t = batch(Tensor[sides[k].tensor for k in members])
        weights[z] = map(1:z) do j
            ms = to_cpu(batch(Tensor[sides[k].messages[j] for k in members]), W)
            roots = Vector{NTuple{2, Tensor}}(undef, length(members))
            threaded_slices(k -> (roots[k] = pseudo_sqrt_inv_sqrt(ms[k]; cutoff = sqrt_cutoff)), length(members))
            return adapt_batch(batch(first.(roots))), adapt_batch(dag(batch(last.(roots))))
        end
        for (root, _) in weights[z]
            next = batched_contract(t, root)
            release!(t)
            release!(root)
            t = next
        end
        Q, R = batched_qr(t, [uniqueinds(t[i], sides[k].kept) for (i, k) in enumerate(members)]; reduce_only = true)
        release!(t)
        Qs[z] = Q
        Rs[members] = collect(R)
    end

    factors = Vector{Any}(undef, length(gates))
    threaded_slices(length(gates)) do i
        a, b = Rs[2i - 1], Rs[2i]
        o = to_cpu(gates[i])
        rows = unioninds(uniqueinds(a, sides[2i - 1].tensor, b), commoninds(sides[2i - 1].tensor, o))
        X, Y, s, err = factorize_svd(apply(o, a * b), rows; ortho = "none", maxdim, cutoff, randomized)
        normalize_tensors && (s = normalize_gate_result(s))
        factors[i] = (X, Y, bond_messages(s, noprime(X))..., err)
    end

    for (z, members) in groups
        x = adapt_batch(batch(Tensor[factors[cld(k, 2)][isodd(k) ? 1 : 2] for k in members]))
        t = batched_contract(Qs[z], x)
        release!(x)
        release!(Qs[z])
        for (_, inverse) in weights[z]
            next = batched_contract(t, inverse)
            release!(t)
            release!(inverse)
            t = next
        end
        if normalize_tensors
            n = sqrt.(real.(batched_inner(t, t)))
            minimum(n) > 0 || throw(DomainError(0, "Cannot normalize a zero gate result. Use normalize_tensors = false to keep it."))
            scaled = batched_scale(t, inv.(n))
            release!(t)
            t = scaled
        end
        foreach((k, new) -> setindex_preserve!(bpc, new, sides[k].vertex), members, noprime(t))
    end
    ms = adapt_batch(batch(Tensor[f[j] for f in factors for j in (3, 4)]))
    for (i, (v, w)) in enumerate(gate_vertices)
        setmessage!(bpc, Edge(v => w), ms[2i - 1])
        setmessage!(bpc, Edge(w => v), ms[2i])
    end
    return [Float64(last(f)) for f in factors]
end
