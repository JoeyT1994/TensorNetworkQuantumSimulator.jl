# Fused double-layer BP kernels on dense data. Each incoming message is absorbed along its bond into
# a pair of reused buffers, and conj(ψ) is folded into the closing GEMM, so the peak is ψ plus two
# buffers of ψ's size. On the CPU ψ's data is viewed as (pre, D, post) and middle bonds are absorbed
# slice by slice, with no permutations. On other devices (GPUs) the many small GEMMs are slow, so the
# bond is instead permuted to the front and absorbed by one GEMM (the "rotated" chain). Structures
# not recognised return `nothing`. Data is passed flat, with its dimensions alongside, so the kernels
# compile once per element type rather than once per element type and tensor rank.

# ψ's data, flat in the order of `inds(ψ)` (aliasing its storage), and its dimensions; or nothing.
function fused_data(ψ::Tensor)
    TI.isgraded(ψ) && return nothing
    a = flat_data(ψ)
    a isa StridedVector || return nothing
    return a, flat_dims(ψ)
end

# The sizes (pre, D, post) of the legs before, at and after position k.
@views split_dims(dims, k) = (prod(dims[1:(k - 1)]; init = 1), dims[k], prod(dims[(k + 1):end]; init = 1))

# A message (b, b′) or site operator (s′, s) acts on a single leg of ψ.
function fused_message_slot(m::Tensor, ψinds::Vector{<:Index})
    (ndims(m) == 2 && !TI.isgraded(m)) || return nothing
    i, j = TI.inds(m)
    reversed = TI.plev(i) != 0
    b, bp = reversed ? (j, i) : (i, j)
    (TI.plev(b) == 0 && bp == TI.prime(b)) || return nothing
    k = findfirst(==(b), ψinds)
    k === nothing && return nothing
    # Read the stored order directly. BP usually returns (b′, b), so asking
    # for (b, b′) would copy the matrix each time the message is used.
    M = stored_matrix(m)
    M isa StridedArray || return nothing
    return k, reversed ? transpose(M) : M
end

# Two buffers for the chain intermediates, pooled in the kernel workspace if one is open (see
# `TI.with_kernel_workspace`), by storage family (Array, CuArray, ...) and element type. Kernels
# never return a buffer.
function fused_buffers(ref::AbstractArray, ::Type{T}, n::Integer) where {T}
    pool = TI.kernel_workspace()
    isnothing(pool) && return (similar(ref, T, n), similar(ref, T, n))
    key = (TI.storage_family(typeof(ref)), T)
    bufs = get(pool, key, nothing)
    if bufs === nothing || length(bufs[1]) < n
        bufs = (similar(ref, T, n), similar(ref, T, n))
        pool[key] = bufs
    end
    return bufs
end

# out[a, b′, c] = Σ_b cur[a, b, c] · M[b, b′] along leg k of `dims`, on the CPU. For small `pre` a
# single GEMM with kron(Mᵀ, 𝟙_pre) beats `post` tiny per-slice GEMMs despite the extra flops.
function absorb_dim!(out::AbstractVector, cur::AbstractVector, M::AbstractMatrix, dims, k::Integer)
    pre, D, post = split_dims(dims, k)
    C = reshape(cur, pre, D, post); O = reshape(out, pre, D, post)
    if pre == 1
        LinearAlgebra.mul!(reshape(O, D, post), transpose(M), reshape(C, D, post))
    elseif post == 1
        LinearAlgebra.mul!(reshape(O, pre, D), reshape(C, pre, D), M)
    elseif pre <= 4 && post > 8
        K = kron(transpose(M), Matrix{eltype(M)}(I, pre, pre))
        LinearAlgebra.mul!(reshape(O, pre * D, post), K, reshape(C, pre * D, post))
    else
        for c in 1:post
            LinearAlgebra.mul!(view(O, :, :, c), view(C, :, :, c), M)
        end
    end
    return out
end

function chain_eltype(a, slots)
    T = eltype(a)
    for (_, M) in slots
        T = promote_type(T, eltype(M))
    end
    return T
end

# Absorb the (k, M) `slots` into ψ's flat data `a` (never written). Returns a pooled buffer, or the
# data itself when there is nothing to absorb.
function fused_chain(a::AbstractVector, dims, slots::Vector)
    T = chain_eltype(a, slots)
    cur = T == eltype(a) ? a : T.(a)
    isempty(slots) && return cur
    n = length(a)
    b1, b2 = fused_buffers(a, T, n)
    buf1, buf2 = view(b1, 1:n), view(b2, 1:n)
    out = buf1
    for (k, M) in slots
        absorb_dim!(out, cur, M, dims, k)
        cur, out = out, (out === buf1 ? buf2 : buf1)
    end
    return cur
end

# `src`, with its legs in `order` (positions in `inds(ψ)`), permuted to `neworder` into `dst`.
function permute_into!(dst::AbstractVector, src::AbstractVector, dims, order, neworder)
    perm = [findfirst(==(l), order) for l in neworder]
    permutedims!(reshape(dst, dims[neworder]...), reshape(src, dims[order]...), perm)
    return dst
end

# As `fused_chain`, with every absorption a single GEMM out[b′, rest] = Mᵀ C[b, rest] on a bond
# first permuted to the front. The leg `kout` (if any) is kept last throughout. Returns the chain
# and ψ's data, both flat with their legs in the same order (ψ permuted into the free buffer).
function rotated_chain(a::AbstractVector, dims, slots::Vector, kout)
    T = chain_eltype(a, slots)
    a = T == eltype(a) ? a : T.(a)
    n = length(a)
    b1, b2 = fused_buffers(a, T, n)
    bufs = (view(b1, 1:n), view(b2, 1:n))
    cur = a
    order = collect(1:length(dims))
    free() = cur === bufs[1] ? bufs[2] : bufs[1]
    function reorder!(neworder)
        cur = permute_into!(free(), cur, dims, order, neworder)
        order = neworder
        return nothing
    end
    if kout !== nothing && last(order) != kout
        reorder!([filter(!=(kout), order); kout])
    end
    for (k, M) in slots
        first(order) == k || reorder!([k; filter(!=(k), order)])
        D = dims[k]
        out = free()
        Mt = eltype(M) == T ? transpose(M) : transpose(T.(M))
        LinearAlgebra.mul!(reshape(out, D, n ÷ D), Mt, reshape(cur, D, n ÷ D))
        cur = out
    end
    Ψ = order == 1:length(dims) ? a : permute_into!(free(), a, dims, collect(1:length(dims)), order)
    return cur, Ψ
end

# R[b′, b] = Σ_{a,c} conj(Ψ[a, b′, c]) T[a, b, c] over the split (pre, D, post) of the outgoing bond.
# Small `pre`: one (pre·D)² GEMM over c followed by a partial trace over a; large `pre`: c-slices.
function close_bond!(R::AbstractMatrix, Ψ3::AbstractArray{<:Any, 3}, T3::AbstractArray{<:Any, 3})
    pre, D, post = size(Ψ3)
    T = eltype(R)
    if post == 1
        LinearAlgebra.mul!(R, adjoint(reshape(Ψ3, pre, D)), reshape(T3, pre, D))
    elseif pre == 1
        # The outgoing leg is first. There is no partial trace to take.
        LinearAlgebra.mul!(R, reshape(Ψ3, D, post), adjoint(reshape(T3, D, post)))
        conj!(R)
    elseif pre <= 8
        # G[(a, b′), (a2, b)] = Σ_c Ψ T̄, then a partial trace over a, using conj(Ψ) T = conj(Ψ T̄)
        G = reshape(Ψ3, pre * D, post) * adjoint(reshape(T3, pre * D, post))
        fill!(R, zero(T))
        G4 = reshape(G, pre, D, pre, D)
        for a in 1:pre
            R .+= conj.(view(G4, a, :, a, :))
        end
    else
        fill!(R, zero(T))
        for c in 1:post
            LinearAlgebra.mul!(R, adjoint(view(Ψ3, :, :, c)), view(T3, :, :, c), one(T), one(T))
        end
    end
    return R
end

# The (k, M) slots of `incoming` on ψ's legs and the covered positions; nothing when a message is
# not a doubled one or two messages share a bond.
function fused_slots(ψinds::Vector{<:Index}, incoming::Vector)
    slots = Vector{Tuple{Int, AbstractMatrix}}(undef, length(incoming))
    covered = fill(false, length(ψinds))
    for (j, m) in enumerate(incoming)
        m isa Tensor || return nothing
        sl = fused_message_slot(m, ψinds)
        sl === nothing && return nothing
        covered[sl[1]] && return nothing
        covered[sl[1]] = true
        slots[j] = sl
    end
    return slots, covered
end

# ψ's flat data and dimensions, its legs, and the slots and covered legs of `incoming`; nothing if
# either is unsupported.
function fused_setup(ψ::Tensor, incoming::Vector)
    data = fused_data(ψ)
    data === nothing && return nothing
    ψinds = TI.inds(ψ)
    ψinds isa Vector || (ψinds = collect(Index, ψinds))
    sc = fused_slots(ψinds, incoming)
    sc === nothing && return nothing
    return data..., ψinds, sc...
end

function TI.fused_norm_message(ψ::Tensor, sinds, incoming::Vector)
    setup = fused_setup(ψ, incoming)
    isnothing(setup) && return nothing
    a, dims, ψinds, slots, covered = setup
    kout = nothing
    for k in eachindex(ψinds)
        (covered[k] || ψinds[k] in sinds) && continue
        isnothing(kout) || return nothing
        kout = k
    end
    isnothing(kout) && return nothing
    D = dims[kout]
    if a isa Array
        Tm, Ψ = fused_chain(a, dims, slots), a
        pre, _, post = split_dims(dims, kout)
    else
        Tm, Ψ = rotated_chain(a, dims, slots, kout)   # with the outgoing bond last
        pre, post = length(a) ÷ D, 1
    end
    R = close_bond!(similar(a, eltype(Tm), D, D), reshape(Ψ, pre, D, post), reshape(Tm, pre, D, post))
    bout = ψinds[kout]
    return TI.wrap_array(R, Index[TI.prime(bout), bout])
end

# Single-vertex closure ψ·Πm·(ops)·ψ̄ → scalar; `ops` are (s′, s) operator tensors on site legs.
function TI.fused_norm_scalar(ψ::Tensor, sinds, incoming::Vector, ops::Vector)
    setup = fused_setup(ψ, incoming)
    isnothing(setup) && return nothing
    a, dims, ψinds, slots, covered = setup
    for o in ops
        slot = o isa Tensor ? fused_message_slot(o, ψinds) : nothing
        isnothing(slot) && return nothing
        k, _ = slot
        (ψinds[k] in sinds && !covered[k]) || return nothing
        covered[k] = true
        push!(slots, slot)
    end
    all(k -> covered[k] || ψinds[k] in sinds, eachindex(ψinds)) || return nothing
    Tm, Ψ = a isa Array ? (fused_chain(a, dims, slots), a) : rotated_chain(a, dims, slots, nothing)
    return LinearAlgebra.dot(Ψ, Tm)   # Σ conj(ψ) T
end
