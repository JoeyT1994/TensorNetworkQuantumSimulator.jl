module TensorNetworkQuantumSimulatorCUDAExt

using CUDA: CUDA, CuArray
import TensorNetworkQuantumSimulator as TN
const TI = TN.TensorInterface

# Pack a whole batch in one launch, even when the permutation differs per
# member. The table contains device views and source strides in output order.
function TN.stack_tensors(ref::CuArray, T, batch, shape)
    dims = Tuple(map(TI.dim, first(batch)[2]))
    if length(batch) < 4 || length(dims) > 8 || prod(dims) != prod(shape) || any(b -> TI.isgraded(first(b)), batch)
        return TN.stack_individually(ref, T, batch, shape)
    end
    arrays = [TI.array(t) for (t, _) in batch]
    if !all(a -> a isa CuArray{T} && CUDA.context(a) == CUDA.context(), arrays)
        return TN.stack_individually(ref, T, batch, shape)
    end
    out = pack_batch(ref, T, batch, arrays, dims, shape)
    return isnothing(out) ? TN.stack_individually(ref, T, batch, shape) : out
end

function pack_batch(ref, T, batch, arrays, dims::NTuple{N, Int}, shape) where {N}
    # Keep the owning arrays live until the device views have been consumed.
    GC.@preserve arrays begin
        V = typeof(CUDA.cudaconvert(vec(first(arrays))))
        table = Vector{Tuple{V, NTuple{N, Int}}}(undef, length(batch))
        for (k, (t, order)) in enumerate(batch)
            a = arrays[k]
            ndims(a) == length(order) == N || return nothing
            legs = TI.inds(t)
            p = ntuple(j -> something(findfirst(==(order[j]), legs), 0), Val(N))
            isperm(p) && ntuple(j -> size(a, p[j]), Val(N)) == dims || return nothing
            table[k] = (CUDA.cudaconvert(vec(a)), ntuple(j -> stride(a, p[j]), Val(N)))
        end
        X = similar(ref, T, shape..., length(batch))
        device_table = CuArray(table)
        TI.parallel_for(pack_entry!, X, length(X), X, device_table, prod(dims), dims)
        TI.release!(device_table)
        return X
    end
end

function pack_entry!(i, X, table, len, dims)
    k, at = divrem(i - 1, len)
    a, steps = @inbounds table[k + 1]
    from = 1
    for j in eachindex(dims)
        at, pos = divrem(at, dims[j])
        from += pos * steps[j]
    end
    @inbounds X[i] = a[from]
    return
end

# The topology is fixed throughout a BP update. Upload the slot maps only once.
function device_group(group)
    slots = CuArray(hcat(group.ins..., group.outs))
    return (group, [view(slots, :, j) for j in eachindex(group.ins)], view(slots, :, size(slots, 2)))
end

function TN.bp_stepper(::CuArray, bp, H, check)
    stages = [map(device_group, stage) for stage in bp.stages]
    changes = check ? CuArray{Float64}(undef, length(bp.edges)) : nothing
    return () -> sweep!(stages, H, changes)
end

# Adjacent vertices have different colours. No update reads a slot written by
# its own stage, and each directed edge is written exactly once per sweep.
# We can therefore compare with the old message in place, before replacing it.
function sweep!(stages, H, changes)
    offset = 0
    for stage in stages, (group, inputs, outputs) in stage
        X = group.X
        D, nb = group.out_dim, length(outputs)
        Y = apply_messages(X, group.in_dims, inputs, H)
        ket, bra = reshape(Y, :, D, nb), reshape(X, :, D, nb)
        A = TI.batched_mul('C', 'N', bra, ket)
        CUDA.@cuda threads = (32, 4) blocks = cld(nb, 4) store_messages!(H[D], A, outputs, changes, offset, D * D)
        TN.release_unless(X, bra, ket, Y, A)
        offset += nb
    end
    return isnothing(changes) ? nothing : sum(changes) / length(changes)
end

function apply_messages(X, dims, inputs, H)
    isempty(dims) && return X
    # Small matrices benefit from combining gather, multiply and axis rotation.
    # Larger products amortize the extra reads and launches of batched cuBLAS.
    if maximum(dims) > 8
        incoming = [@inbounds(H[d][:, :, slots]) for (d, slots) in zip(dims, inputs)]
        Y = TN.mode_products('N', X, incoming)
        foreach(TI.release!, incoming)
        return Y
    end
    external = prod(dims)
    count = length(X) ÷ size(X, ndims(X))
    src = X
    for (d, slots) in zip(dims, inputs)
        dest = similar(X)
        TI.parallel_for(apply_entry!, X, length(X), dest, src, H[d], slots, d, external ÷ d, count)
        src === X || TI.release!(src)
        src = dest
    end
    return src
end

# Apply the first external leg and rotate it behind the other external legs.
# Once all legs have been visited the original ordering is restored.
function apply_entry!(i, dest, src, stack, slots, d, rest, count)
    batch, at = divrem(i - 1, count)
    col, a = divrem(at, rest * d)
    row, r = divrem(a, rest)
    slot = @inbounds slots[batch + 1]
    from = batch * count + (col * rest + r) * d
    v = zero(eltype(src))
    @inbounds for j in 1:d
        v += stack[row + 1, j, slot] * src[from + j]
    end
    @inbounds dest[i] = v
    return
end

@inline function warp_sum(x)
    for offset in (16, 8, 4, 2, 1)
        x += CUDA.shfl_xor_sync(0xffffffff, x, offset)
    end
    return x
end

# One full warp per message, including for matrices with fewer than 32 entries.
# Match normalize_messages! in storage precision and message_change in double.
function store_messages!(H, A, outs, changes, offset, len)
    k = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().y + CUDA.threadIdx().y
    k > length(outs) && return
    lane = CUDA.threadIdx().x
    T = eltype(H)
    W = promote_type(T, Float64)
    slot = @inbounds outs[k]
    a2, s = zero(real(T)), zero(T)
    @inbounds for i in lane:32:len
        x = A[(k - 1) * len + i]
        a2 += abs2(x)
        s += x
    end
    n = sqrt(warp_sum(a2))
    z = warp_sum(s)
    phase = abs(z) > sqrt(eps(real(T))) * n ? z / abs(z) : one(T)
    scale = iszero(n) ? one(T) : n * phase
    ab, aa, bb = zero(W), 0.0, 0.0
    @inbounds for i in lane:32:len
        p = (slot - 1) * len + i
        val = A[(k - 1) * len + i] / scale
        if !isnothing(changes)
            a, b = W(val), W(H[p])
            ab += conj(a) * b
            aa += abs2(a)
            bb += abs2(b)
        end
        H[p] = val
    end
    if !isnothing(changes)
        dist = TN.message_distance(warp_sum(ab), warp_sum(aa), warp_sum(bb))
        lane == 1 && (@inbounds changes[offset + k] = dist)
    end
    return
end

end
