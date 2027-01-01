# A layer of vertex-disjoint two-site gates applied as one batch. The split is the simple update's:
# weight the external legs by the square roots of the messages, reduce tall sides, SVD of the gate on
# the two R factors, un-weight Q. The weighting, the QR and the tensor updates are one device call
# per shape of site tensor; the small factorisations run threaded on the CPU in double precision.

# Keyword arguments of the simple update that a batched layer honours.
const BATCHED_GATE_KWARGS = (:maxdim, :cutoff, :normalize_tensors, :sqrt_cutoff, :randomized)

# Above this many elements per site tensor the QR is large enough for the device's own blocked
# routine to keep it busy, and a batch gains nothing over one gate at a time.
const BATCHED_GATE_MAX_ELEMENTS = 2^18

# One side of a two-site gate: the legs of its site tensor, and the tensors to read at stacking time.
struct GateSide{V}
    vertex::V
    tensor::Tensor
    ext::Vector{Index}
    bond::Index
    site::Index
    messages::Vector{Tensor}
end

side_shape(s::GateSide) = (dim.(s.ext)..., dim(s.bond), dim(s.site))
# (ext..., bond, site)
side_tensor(s::GateSide) = (s.tensor, Index[s.ext..., s.bond, s.site])
# M[e, e′]
side_message(s::GateSide, j) = (s.messages[j], (s.ext[j], prime(s.ext[j])))

# The side of the gate on `v => w` at `v`, or `nothing` if a batch cannot take it.
function gate_side(bpc::BeliefPropagationCache, v, w, ::Type{T}) where {T}
    ψ = network(bpc)
    t = ψ[v]
    sites = siteinds(ψ, v)
    length(sites) == 1 || return nothing
    nbrs = [n for n in neighbors(graph(bpc), v) if n != w]
    length(inds(t)) == length(nbrs) + 2 || return nothing
    any(isgraded, inds(t)) && return nothing
    scalartype(t) == T && dim(t) <= BATCHED_GATE_MAX_ELEMENTS || return nothing
    bonds = commoninds(t, ψ[w])
    length(bonds) == 1 || return nothing
    ext, ms = Index[], Tensor[]
    for n in nbrs
        es = commoninds(t, ψ[n])
        length(es) == 1 || return nothing
        e = only(es)
        m = message(bpc, Edge(n => v))
        m isa Tensor && issetequal(inds(m), (e, prime(e))) || return nothing
        promote_type(scalartype(m), T) == T || return nothing
        push!(ext, e)
        push!(ms, m)
    end
    return GateSide{vertextype(ψ)}(v, t, ext, only(bonds), only(sites), ms)
end

# Forward and inverse square roots of a stack of Hermitian messages, as the simple update takes
# them: eigenvalues at or below `cutoff` are dropped. `nothing` if a message is not positive.
function message_roots(M::Array{<:Number, 3}, ::Type{T}, cutoff) where {T}
    F, Finv = zeros(T, size(M)), zeros(T, size(M))
    W = promote_type(eltype(M), Float64)
    positive = Threads.Atomic{Bool}(true)
    threaded_slices(size(M, 3)) do k
        m = view(M, :, :, k)
        diagonal = isdiag(m)
        λ, U = diagonal ? (Float64.(real.(diag(m))), I) : eigen(Hermitian(W.(m)))
        lo, hi = extrema(λ)
        if !(isfinite(lo) && isfinite(hi) && lo >= -cutoff)
            positive[] = false
            return
        end
        d = map(x -> x <= cutoff ? 0.0 : sqrt(x), λ)
        dinv = map(x -> iszero(x) ? 0.0 : inv(x), d)
        if diagonal
            F[:, :, k] = Diagonal(d)
            Finv[:, :, k] = Diagonal(dinv)
        else
            F[:, :, k] = (U * Diagonal(d)) * U'
            Finv[:, :, k] = (U * Diagonal(dinv)) * U'
        end
    end
    return positive[] ? (F, Finv) : nothing
end

function robust_svd(Θ)
    try
        return svd(Θ)
    catch
        return svd(Θ; alg = LinearAlgebra.QRIteration())
    end
end

# The gate `G[s1′, s2′, s1, s2]` on the R factors `R1[r1, (bond, s1)]` and `R2[r2, (bond, s2)]` of
# its two sides, split again by SVD with a square root of the singular values on each side.
# Returns the new factors `X1[r1, (s1′, k)]` and `X2[r2, (s2′, k)]`, the singular values and the
# discarded weight.
function reduced_update(G, R1, R2, D, d1, d2; maxdim, cutoff, randomized::Bool = false)
    r1, r2 = size(R1, 1), size(R2, 1)
    A = reshape(R1, r1, D, d1)
    B = reshape(R2, r2, D, d2)
    AB = reshape(permutedims(A, (1, 3, 2)), r1 * d1, D) * reshape(permutedims(B, (2, 1, 3)), D, r2 * d2)
    AB = permutedims(reshape(AB, r1, d1, r2, d2), (1, 3, 2, 4))
    GAB = reshape(AB, r1 * r2, d1 * d2) * transpose(reshape(G, d1 * d2, d1 * d2))
    Θ = reshape(permutedims(reshape(GAB, r1, r2, d1, d2), (1, 3, 2, 4)), r1 * d1, r2 * d2)
    F = randomized ? TensorInterface.randomized_svd(Θ, maxdim; cutoff) : nothing
    if isnothing(F)
        F = robust_svd(Θ)
        k, err = kept_singular_values(F.S, maxdim, cutoff)
    else
        k, err = length(F.S), F.err
    end
    s = F.S[1:k]
    root = Diagonal(sqrt.(s))
    return reshape(F.U[:, 1:k] * root, r1, d1 * k), reshape(transpose(F.Vt[1:k, :]) * root, r2, d2 * k), s, err
end

# A batch of gates ready to apply: per gate its two sides and its matrix on the CPU.
struct GateBatch{V, W}
    sides::Vector{GateSide{V}}      # sides[2i - 1], sides[2i] belong to gate i
    gates::Vector{Array{W, 4}}
end
Base.length(b::GateBatch) = length(b.gates)

# The gate as `G[s1′, s2′, s1, s2]` on the CPU, or `nothing` if it has other legs.
function gate_array(gate::Tensor, s1::Index, s2::Index, ::Type{W}) where {W}
    legs = (prime(s1), prime(s2), s1, s2)
    issetequal(inds(gate), legs) || return nothing
    return convert(Array{W, 4}, TensorInterface.array(to_cpu(gate), legs...))
end

"""
    apply_gate_layer!(ψ_bpc, gates, gate_vertices; apply_kwargs, batched)

Apply vertex-disjoint two-site gates to the cache in place and return their truncation errors.
With `batched`, the gates a batch can take are applied together; the others one at a time.
"""
function apply_gate_layer!(ψ_bpc::BeliefPropagationCache, gates::Vector, gate_vertices::Vector; apply_kwargs, batched::Bool)
    errs = zeros(length(gates))
    serial = collect(eachindex(gates))
    ψ = network(ψ_bpc)
    if batched && length(gates) > 1 && ψ isa TensorNetworkState && all(in(BATCHED_GATE_KWARGS), keys(apply_kwargs))
        T = scalartype(ψ)
        W = promote_type(T, Float64)
        if all(v -> isgraded(ψ[v]), vertices(ψ)) && T <: LinearAlgebra.BlasFloat && (T <: Complex || all(o -> scalartype(o) <: Real, gates))
            chunk_size = max(2, floor(Int, length(gates) * free_memory_share(ψ, gate_vertices)))
            for chunk in Iterators.partition(serial, chunk_size)
                errs[chunk] = apply_symmetric_gate_batch!(ψ_bpc, gates[chunk], gate_vertices[chunk]; apply_kwargs...)
            end
            return errs
        end
        taken = Int[]
        sides = GateSide{vertextype(ψ)}[]
        arrays = Array{W, 4}[]
        if T <: LinearAlgebra.BlasFloat
            for (i, (gate, vs)) in enumerate(zip(gates, gate_vertices))
                v, w = vs
                T <: Complex || scalartype(gate) <: Real || continue
                a, b = gate_side(ψ_bpc, v, w, T), gate_side(ψ_bpc, w, v, T)
                (isnothing(a) || isnothing(b)) && continue
                G = gate_array(gate, a.site, b.site, W)
                isnothing(G) && continue
                push!(taken, i)
                push!(sides, a, b)
                push!(arrays, G)
            end
        end
        # each chunk of the layer has to fit on the device several times over
        ref = device_reference(ψ)
        budget = TensorInterface.free_memory(ref) ÷ 8
        first_gate = 1
        while first_gate <= length(taken)
            last_gate, bytes = first_gate, 0
            while last_gate <= length(taken)
                bytes += sizeof(T) * (dim(sides[2last_gate - 1].tensor) + dim(sides[2last_gate].tensor))
                bytes > budget && last_gate > first_gate && break
                last_gate += 1
            end
            chunk = first_gate:(last_gate - 1)
            first_gate = last_gate
            length(chunk) > 1 || continue
            batch = GateBatch(sides[(2first(chunk) - 1):(2last(chunk))], arrays[chunk])
            chunk_errs = apply_gate_batch!(ψ_bpc, batch, ref, T; apply_kwargs...)
            isnothing(chunk_errs) && continue
            errs[taken[chunk]] = chunk_errs
            setdiff!(serial, taken[chunk])
        end
    end
    if !isempty(serial)
        adapt_gate = tensor_adapter(ψ)
        for i in serial
            _, errs[i] = apply_gate!(adapt_gate(gates[i]), ψ_bpc; v⃗ = gate_vertices[i], apply_kwargs)
        end
    end
    return errs
end

# The share of a layer that fits on the device several times over
function free_memory_share(ψ, gate_vertices)
    bytes = sum(vs -> sum(v -> sizeof(ψ[v]), vs), gate_vertices)
    return min(1, TensorInterface.free_memory(device_reference(ψ)) / (12 * bytes))
end

# Apply the batch in place and return the truncation errors, or `nothing` (with the cache
# untouched) if a message is not positive. The gates are then applied one at a time, which throws a
# `DomainError` at a gate next to such a message.
function apply_gate_batch!(
        bpc::BeliefPropagationCache, batch::GateBatch{V, W}, ref, ::Type{T};
        maxdim = nothing, cutoff = nothing, normalize_tensors = true, sqrt_cutoff = nothing, randomized::Bool = false,
    ) where {V, W, T}
    sides = batch.sides
    ng = length(batch)
    sqrt_cutoff = something(sqrt_cutoff, 10 * eps(real(T)))
    groups = Dict{Any, Vector{Int}}()
    for (i, s) in enumerate(sides)
        push!(get!(Vector{Int}, groups, side_shape(s)), i)
    end

    # Weighted QR of every side, by shape. Keep the reflectors on the device.
    Rs = Vector{Matrix{W}}(undef, 2ng)
    Ks = Vector{Matrix{W}}(undef, 2ng)
    work = Dict{Any, Any}()
    for (shape, members) in groups
        nb = length(members)
        next = length(shape) - 2
        n = shape[end - 1] * shape[end]
        Ms = [stack_tensors(ref, T, [side_message(sides[i], j) for i in members], (shape[j], shape[j])) for j in 1:next]
        roots = [message_roots(to_cpu(M), T, sqrt_cutoff) for M in Ms]
        any(isnothing, roots) && return nothing
        F = [copyto!(similar(Ms[j]), roots[j][1]) for j in 1:next]
        Finv = [copyto!(similar(Ms[j]), roots[j][2]) for j in 1:next]
        stacked = stack_tensors(ref, T, [side_tensor(sides[i]) for i in members], shape)
        X = reshape(stacked, shape[1:next]..., n, nb)
        weighted = mode_products('T', X, F)
        A = reshape(weighted, :, n, nb)
        # with no external legs the weighted batch is the stack itself
        weighted === X || release_unless(A, stacked, X)
        foreach(release!, Ms)
        foreach(release!, F)
        rows = size(A, 1)
        r = min(rows, n)
        if rows <= n
            # A = I * A. The split needs an isometry and does not use triangularity.
            top = to_cpu(A)
            for (k, i) in enumerate(members)
                Rs[i] = W.(view(top, :, :, k))
            end
            release_unless(nothing, weighted, stacked, X, A)
            work[shape] = (nothing, Finv)
            continue
        end
        τ = batched_qr!(A)
        top = to_cpu(A[1:r, :, :])
        Vr = reflectors(A, r)
        release_unless(nothing, weighted, stacked, X, A)
        S = to_cpu(batched_mul('C', 'N', Vr, Vr))
        threaded_slices(nb) do k
            i = members[k]
            Rs[i], Ks[i] = qr_factors(W.(view(top, :, :, k)), W.(view(S, :, :, k)), W.(view(τ, :, k)))
        end
        work[shape] = (Vr, Finv)
    end

    # The gate on the two R factors of each bond.
    results = Vector{Any}(undef, ng)
    threaded_slices(ng) do i
        a, b = sides[2i - 1], sides[2i]
        results[i] = reduced_update(batch.gates[i], Rs[2i - 1], Rs[2i], dim(a.bond), dim(a.site), dim(b.site); maxdim, cutoff, randomized)
    end
    # Check the singular values on the host before normalizing any output on the device.
    if normalize_tensors && any(result -> iszero(first(result[3])), results)
        throw(DomainError(0, "Cannot normalize a zero gate result. Use normalize_tensors = false to keep it."))
    end
    newdim(i) = length(results[i][3])
    newbonds = [Index(newdim(i), tags(sides[2i - 1].bond)) for i in 1:ng]

    # Q times the new factors, un-weighted: Q X = [X; 0] - V (K X).
    for (shape, members) in groups
        nb = length(members)
        next = length(shape) - 2
        d = shape[end]
        Vr, Finv = work[shape]
        rows = prod(shape[1:next])
        r = isnothing(Vr) ? rows : size(Vr, 2)
        χmax = maximum(i -> newdim(cld(i, 2)), members)
        Xc = zeros(T, r, d * χmax, nb)
        KXc = isnothing(Vr) ? nothing : zeros(T, size(Xc))
        for (k, i) in enumerate(members)
            x = results[cld(i, 2)][isodd(i) ? 1 : 2]
            Xc[:, 1:size(x, 2), k] = x
            isnothing(Vr) || (KXc[:, 1:size(x, 2), k] = -(Ks[i] * x))
        end
        if isnothing(Vr)
            Z = copyto!(similar(ref, T, size(Xc)), Xc)
        else
            Z = batched_mul('N', 'N', Vr, copyto!(similar(Vr, size(KXc)), KXc))
            view(Z, 1:r, :, :) .+= copyto!(similar(Vr, size(Xc)), Xc)
            release!(Vr)
        end
        Zt = reshape(Z, shape[1:next]..., d * χmax, nb)
        unweighted = mode_products('T', Zt, Finv)
        New = reshape(unweighted, rows * d, χmax, nb)
        unweighted === Zt || release_unless(New, Z, Zt)
        foreach(release!, Finv)
        normalize_tensors && (New ./= sqrt.(sum(abs2, New; dims = (1, 2))))
        for (k, i) in enumerate(members)
            s = sides[i]
            χ = newdim(cld(i, 2))
            slice = matrix_slice(New, k)
            out = slice
            if χ < χmax
                out = slice[:, 1:χ]
                release!(slice)
            end
            t = wrap_array(reshape(out, shape[1:next]..., d, χ), (s.ext..., s.site, newbonds[cld(i, 2)]))
            setindex_preserve!(bpc, t, s.vertex)
        end
        # the new tensors keep their own hold on the batch they are slices of
        release_unless(nothing, New, unweighted, Zt, Z)
    end

    # The singular values are the new messages on the gate bonds, stacked by bond dimension.
    by_dim = Dict{Int, Vector{Int}}()
    for i in 1:ng
        push!(get!(Vector{Int}, by_dim, newdim(i)), i)
    end
    for (χ, members) in by_dim
        M = zeros(T, χ, χ, length(members))
        for (k, i) in enumerate(members)
            s = results[i][3]
            M[:, :, k] = Diagonal(normalize_tensors ? s / norm(s) : s)
        end
        M = copyto!(similar(ref, T, size(M)), M)
        for (k, i) in enumerate(members)
            a, b = sides[2i - 1], sides[2i]
            m = wrap_array(matrix_slice(M, k), (prime(newbonds[i]), newbonds[i]))
            setmessage!(bpc, Edge(a.vertex => b.vertex), m)
            setmessage!(bpc, Edge(b.vertex => a.vertex), m)
        end
    end
    return [results[i][4] for i in 1:ng]
end
