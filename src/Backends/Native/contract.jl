is_identity(p) = all(k -> @inbounds(p[k] == k), eachindex(p))

# The entries of `src`, of dimensions `dims`, with leg `p[k]` moved to position `k`.
permute(src::AbstractVector, dims, p) = vec(permutedims(reshape(src, dims...), p))
permute(src::Vector, dims, p) = permute!(similar(src), src, dims, p)

# On the CPU, with the rank a run-time value: legs that stay adjacent are fused, and the loop runs
# over blocks spanned by the leading output leg and the leg with unit stride in the input.
function permute!(dst::Vector{T}, src::Vector{T}, dims::Vector{Int}, p::Vector{Int}) where {T}
    length(dst) == length(src) == prod(dims; init = 1) || throw(DimensionMismatch("Wrong number of entries."))
    strides = cumprod([1; dims])
    ds, ss = Int[], Int[]       # dimensions and input strides of the fused output legs
    for i in p
        dims[i] == 1 && continue
        if !isempty(ds) && strides[i] == ss[end] * ds[end]
            ds[end] *= dims[i]
        else
            push!(ds, dims[i])
            push!(ss, strides[i])
        end
    end
    length(ds) <= 1 && return copyto!(dst, src)
    # the output leg that is contiguous in the input, brought next to the leading one
    outs = cumprod([1; ds])
    u = something(findfirst(==(1), ss), 1)
    if u == 1
        return permute_runs!(dst, src, ds, ss)
    end
    others = [k for k in 2:length(ds) if k != u]
    outer_loop!(dst, src, ds[1], ss[1], ds[u], outs[u], ds[others], ss[others], outs[others])
    return dst
end

# The leading output leg is contiguous in the input too: copy runs.
function permute_runs!(dst, src, ds, ss)
    n = ds[1]
    counter = zeros(Int, length(ds))
    offset = 0
    for o in 0:n:(length(dst) - 1)
        copy_run!(dst, o, src, offset, n)
        k = 2
        @inbounds while k <= length(ds)
            counter[k] += 1
            offset += ss[k]
            counter[k] < ds[k] && break
            offset -= ss[k] * ds[k]
            counter[k] = 0
            k += 1
        end
    end
    return dst
end

@inline function copy_run!(dst, o, src, i, n)
    n >= 32 && return copyto!(dst, o + 1, src, i + 1, n)
    @inbounds @simd for k in 1:n
        dst[o + k] = src[i + k]
    end
    return dst
end

# Transposes of (n1, n2) blocks, over every position of the other legs. Tiles keep both the reads
# and the writes of a large block in the cache.
const PERMUTE_TILE = 16
function outer_loop!(dst, src, n1, s1, n2, o2, ds, ss, os)
    counter = zeros(Int, length(ds))
    i, o = 0, 0
    for _ in 1:prod(ds; init = 1)
        for b0 in 0:PERMUTE_TILE:(n2 - 1), a0 in 0:PERMUTE_TILE:(n1 - 1)
            for b in b0:min(b0 + PERMUTE_TILE, n2) - 1
                @inbounds @simd for a in a0:min(a0 + PERMUTE_TILE, n1) - 1
                    dst[o + b * o2 + a + 1] = src[i + a * s1 + b + 1]
                end
            end
        end
        k = 1
        @inbounds while k <= length(ds)
            counter[k] += 1
            i += ss[k]
            o += os[k]
            counter[k] < ds[k] && break
            i -= ss[k] * ds[k]
            o -= os[k] * ds[k]
            counter[k] = 0
            k += 1
        end
    end
    return dst
end

# Whether positions `p` are the run starting at `first`.
isrun(p, first) = all(k -> @inbounds(p[k] == first + k - 1), eachindex(p))

# One operand as a matrix with its contracted legs `c` on one side and the free legs `f` on the
# other. Returns the data and whether the contracted legs come first. Copies only if they must move.
function operand(t::Tensor, c, f)
    n = length(c)
    isrun(c, 1) && isrun(f, n + 1) && return t.data, true
    isrun(f, 1) && isrun(c, length(f) + 1) && return t.data, false
    first_side = !isempty(c) && c[1] == 1       # keep the leading leg in place
    return permute(t.data, leg_dims(t.legs), first_side ? [c; f] : [f; c]), first_side
end
needs_copy(c, f) = !((isrun(c, 1) && isrun(f, length(c) + 1)) || (isrun(f, 1) && isrun(c, length(f) + 1)))

# The places of the contracted (c) and free (f) legs of two tensors
function match_legs(as::Vector{Index}, bs::Vector{Index})
    ca, cb = Int[], Int[]
    fa, fb = Int[], Int[]
    for (k, i) in enumerate(as)
        m = findfirst(==(i), bs)
        isnothing(m) ? push!(fa, k) : (push!(ca, k); push!(cb, m))
    end
    for m in eachindex(bs)
        m in cb || push!(fb, m)
    end
    return ca, fa, cb, fb
end

function Base.:*(a::Tensor, b::Tensor)
    # a tensor without legs is a number, which can be on the CPU when the other one is not
    isempty(a.legs) && return b * TI.scalar(a)
    isempty(b.legs) && return a * TI.scalar(b)
    ca, fa, cb, fb = match_legs(a.legs, b.legs)
    isnothing(a.layout) && isnothing(b.layout) || return contract_blocks(a, ca, fa, b, cb, fb)
    all(k -> a.legs[ca[k]].dim == b.legs[cb[k]].dim, eachindex(ca)) || throw(DimensionMismatch("Cannot contract $a with $b."))
    if !issorted(cb)
        # The contracted legs can follow the order of either operand: copy the smaller one.
        order = sortperm(cb)
        cost(x, y) = needs_copy(x, fa) * length(a) + needs_copy(y, fb) * length(b)
        if cost(ca[order], cb[order]) < cost(ca, cb)
            ca, cb = ca[order], cb[order]
        end
    end
    A, a_first = operand(a, ca, fa)
    B, b_first = operand(b, cb, fb)
    legs = Index[a.legs[fa]; b.legs[fb]]
    n = prod(k -> a.legs[k].dim, ca; init = 1)
    T = promote_type(eltype(a), eltype(b))
    data = multiply(in_type(T, A), a_first, in_type(T, B), b_first, length(a) ÷ n, n, length(b) ÷ n)
    return Tensor(data, legs)
end

# Layouts in the same symmetry for two tensors of which one, or both, can be dense
function common_layouts(as, la, bs, lb)
    symmetry = isnothing(la) ? (isnothing(lb) ? U1 : lb.symmetry) : la.symmetry
    return isnothing(la) ? layout(as, symmetry) : la, isnothing(lb) ? layout(bs, symmetry) : lb
end
function check_arrows(as, la::Layout, ca, bs, lb::Layout, cb)
    for (i, j) in zip(ca, cb)
        (sa, outa), (sb, outb) = la.kinds[i], lb.kinds[j]
        sa == sb || throw(DimensionMismatch("Cannot contract $(as[i]) with $(bs[j]): their charges differ."))
        outa != outb || all(==(NEUTRAL), sa.charges) ||
            throw(ArgumentError("Cannot contract $(as[i]) with $(bs[j]): their arrows agree. Take the dag of one side."))
    end
    return
end

# The contraction of graded tensors: one matrix product for every charge that the contracted legs
# carry together.
function contract_blocks(a::Tensor, ca, fa, b::Tensor, cb, fb)
    la, lb = common_layouts(a.legs, a.layout, b.legs, b.layout)
    check_arrows(a.legs, la, ca, b.legs, lb, cb)
    symmetry = la.symmetry
    if length(a) < length(b) && !issorted(cb)       # keep the order of the larger operand
        order = sortperm(cb)
        ca, cb = ca[order], cb[order]
    end
    legs = Index[a.legs[fa]; b.legs[fb]]
    lc = layout(legs, symmetry)
    # The columns of B are those of the result, which so needs no signs.
    A, B = fusion(la, [fa; ca], length(fa)), fusion(lb, [cb; fb], length(cb); ordered = true)
    C = fusion(lc, collect(eachindex(legs)), length(fa); ordered = true)
    T = promote_type(eltype(a), eltype(b))
    # Only the result leaves this function, so the matrices can live in pooled buffers.
    x = as_matrices(in_type(T, a.data), A, n -> pooled(a.data, T, n, 1))
    y = as_matrices(in_type(T, b.data), B, n -> pooled(a.data, T, n, 2))
    out = similar(a.data, T, lc.length)
    if C.copies.identity
        multiply_blocks!(out, C, x, A, y, B)
    else
        to_a!(out, multiply_blocks!(pooled(a.data, T, lc.length, 3), C, x, A, y, B), C.copies)
    end
    return Tensor(out, legs, any(TI.isgraded, legs) ? lc : nothing)
end

# A buffer of at least `n` entries, kept in the kernel workspace if one is open.
function pooled(ref::AbstractVector, ::Type{T}, n, slot) where {T}
    pool = TI.kernel_workspace()
    isnothing(pool) && return similar(ref, T, n)
    key = (:blocks, slot, TI.device_key(ref), T)
    buffer = get(pool, key, nothing)
    if isnothing(buffer) || length(buffer) < n
        buffer = pool[key] = similar(ref, T, n)
    end
    return buffer
end

# The entries of a tensor as the matrices of a fusion, one after another, and back.
as_matrices(data, F::Fusion, buffer = n -> similar(data, n)) = F.copies.identity ? data : to_b!(buffer(length(data)), data, F.copies)
from_matrices(data, F::Fusion) = F.copies.identity ? data : to_a!(similar(data), data, F.copies)
charge_position(F::Fusion, c) = (r = searchsorted(F.charges, c); isempty(r) ? 0 : first(r))

function multiply_blocks!(data::AbstractVector{T}, C::Fusion, a::AbstractVector{T}, A::Fusion, b::AbstractVector{T}, B::Fusion) where {T}
    TI.batched_device(data) && return multiply_on_device!(data, C, a, A, b, B)
    for (k, c) in enumerate(C.charges)
        i, j = charge_position(A, c), charge_position(B, c)
        if i == 0 || j == 0
            fill!(view(data, (C.offsets[k] + 1):C.offsets[k + 1]), 0)
        else
            block_product!(data, C.offsets[k], a, A.offsets[i], b, B.offsets[j], C.sizes[k]..., A.sizes[i][2])
        end
    end
    return data
end

# On a device every BLAS call has a fixed cost, so all small products share one call in which each entry of
# the result is a sum of its own. Column p of their table holds how many entries come before product p, the
# offsets of the three matrices, m and n.
const DEVICE_SUM_LENGTH = 256
const DEVICE_SUM_WORK = 2^18
function multiply_on_device!(data::AbstractVector{T}, C::Fusion, a, A::Fusion, b, B::Fusion) where {T}
    table, entries, large = plan!(() -> device_products(C, A, B, data), C.products, (TI.device_key(data), A, B))
    TI.parallel_for(sum_entry!, data, entries, data, a, b, table)
    part(x, o, m, n) = reshape(view(x, (o + 1):(o + m * n)), m, n)
    for (o, i, j, m, k, n) in large
        TI.matrix_mul!(part(data, o, m, k), part(a, i, m, n), part(b, j, n, k))
    end
    return data
end
function device_products(C::Fusion, A::Fusion, B::Fusion, ref)
    small, large = NTuple{6, Int}[], NTuple{6, Int}[]
    entries = 0
    for (p, c) in enumerate(C.charges)
        i, j = charge_position(A, c), charge_position(B, c)
        m, k = C.sizes[p]
        n = i == 0 || j == 0 ? 0 : A.sizes[i][2]        # without a term the entry is zero
        if n <= DEVICE_SUM_LENGTH && m * k * n <= DEVICE_SUM_WORK
            push!(small, (entries, C.offsets[p], n == 0 ? 0 : A.offsets[i], n == 0 ? 0 : B.offsets[j], m, n))
            entries += m * k
        else
            push!(large, (C.offsets[p], A.offsets[i], B.offsets[j], m, k, n))
        end
    end
    # A small product can sit after a large block in any of the three tensors.
    I = device_index_type(max(A.offsets[end], B.offsets[end], C.offsets[end]))
    table = I[small[p][r] for r in 1:6, p in eachindex(small)]
    return copyto!(similar(ref, I, size(table)), table), entries, large
end
@inline function sum_entry!(e, c, a, b, table)
    I = eltype(table)
    @inbounds begin
        p = block_of(e, table)
        rest = (e % I) - one(I) - table[1, p]
        m, n = table[5, p], table[6, p]
        column, row = divrem(rest, m)
        i, j = table[3, p] + row + one(I), table[4, p] + column * n
        x = zero(eltype(c))
        for l in one(I):n
            x += a[i] * b[j + l]
            i += m
        end
        c[table[2, p] + rest + one(I)] = x
    end
    return
end

# c[m×k] = a[m×n] b[n×k], each starting after its offset. BLAS costs more than the smallest products.
function block_product!(c, co, a, ao, b, bo, m, k, n)
    part(x, o, sizes...) = reshape(view(x, (o + 1):(o + prod(sizes))), sizes)
    LinearAlgebra.mul!(part(c, co, m, k), part(a, ao, m, n), part(b, bo, n, k))
    return
end
function block_product!(c::Vector{T}, co, a::Vector{T}, ao, b::Vector{T}, bo, m, k, n) where {T <: LinearAlgebra.BlasFloat}
    if m * k * n > 200
        part(x, o, sizes...) = reshape(view(x, (o + 1):(o + prod(sizes))), sizes)
        LinearAlgebra.BLAS.gemm!('N', 'N', one(T), part(a, ao, m, n), part(b, bo, n, k), zero(T), part(c, co, m, k))
        return
    end
    @inbounds for j in 0:(k - 1)
        for i in 1:m
            c[co + j * m + i] = zero(T)
        end
        for l in 0:(n - 1)
            x = b[bo + j * n + l + 1]
            @simd for i in 1:m
                c[co + j * m + i] += a[ao + l * m + i] * x
            end
        end
    end
    return
end

in_type(::Type{T}, A::AbstractVector{T}) where {T} = A
in_type(::Type{T}, A::AbstractVector) where {T} = convert.(T, A)

# The product of an m×n and an n×k matrix, each stored transposed if its contracted side comes first
# (for the left operand) or last (for the right).
function multiply(A::AbstractVector{T}, a_first::Bool, B::AbstractVector{T}, b_first::Bool, m, n, k) where {T}
    data = similar(A, T, m * k)
    C = reshape(data, m, k)
    MA = a_first ? reshape(A, n, m) : reshape(A, m, n)
    MB = b_first ? reshape(B, n, k) : reshape(B, k, n)
    matmul!(C, a_first, MA, !b_first, MB)
    return data
end

function matmul!(C::Matrix{T}, ta::Bool, A::Matrix{T}, tb::Bool, B::Matrix{T}) where {T <: LinearAlgebra.BlasFloat}
    return LinearAlgebra.BLAS.gemm!(ta ? 'T' : 'N', tb ? 'T' : 'N', one(T), A, B, zero(T), C)
end
function matmul!(C, ta::Bool, A, tb::Bool, B)
    ta && tb && return LinearAlgebra.mul!(C, transpose(A), transpose(B))
    ta && return LinearAlgebra.mul!(C, transpose(A), B)
    tb && return LinearAlgebra.mul!(C, A, transpose(B))
    return LinearAlgebra.mul!(C, A, B)
end

# Contract a list, in the order of `sequence` (nested positions) or else from left to right.
function TI.contract(ts::AbstractVector; sequence = nothing)
    isempty(ts) && throw(ArgumentError("Nothing to contract."))
    return isnothing(sequence) ? reduce(*, ts) : contract_nested(ts, sequence)
end
contract_nested(ts, k::Integer) = ts[k]
contract_nested(ts, seq) = mapreduce(s -> contract_nested(ts, s), *, seq)

# Apply an operator with legs (s′, s): contract its input legs s and relabel its outputs. On another
# operator, the input legs meet the outputs s′ of `t`.
function TI.apply(o::Tensor, t::Tensor)
    sites = Index[i for i in o.legs if TI.prime(i) in o.legs && i in t.legs]
    outs = TI.prime(sites)
    if any(in(t.legs), outs)
        inner_legs = TI.sim(sites)
        return TI.replaceinds(o, sites, inner_legs) * TI.replaceinds(t, outs, inner_legs)
    end
    return TI.replaceinds(o * t, outs, sites)
end
