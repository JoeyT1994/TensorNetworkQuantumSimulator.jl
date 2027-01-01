# Array helpers shared by the batched gate layers and batched belief propagation. A batch is an
# array whose last dimension runs over tensors of one shape, so that one device call serves them all.
using .TensorInterface: batched_mul, batched_qr!, qr_factors, reflectors, batched_device, threaded_slices, wrap_array, release!

# Use the stored entries directly. Converting a graded tensor to an array would
# allocate every zero block just to find out which device holds it.
device_reference(tn) = device_storage(tn[first(vertices(tn))])
device_storage(t::Tensor) = t.data
device_storage(t) = TensorInterface.array(t)
device_reference(form::AbstractForm) = device_reference(ket(form))

# Stack equally sized arrays along a new last dimension, on the device of `ref` with scalar type `T`.
function stack_slices(ref, ::Type{T}, arrays) where {T}
    dims = size(first(arrays))
    len = prod(dims)
    X = similar(ref, T, dims..., length(arrays))
    for (k, a) in enumerate(arrays)
        copyto!(X, (k - 1) * len + 1, eltype(a) == T ? a : T.(a), 1, len)
    end
    return X
end

# Pack labelled tensors in the requested leg order. A BP site can have several
# physical legs that are combined into a single axis in the resulting batch.
stack_tensors(ref, T, batch, shape) = stack_individually(ref, T, batch, shape)
function stack_individually(ref, T, batch, shape)
    arrays = [reshape(TensorInterface.array(t, order...), shape) for (t, order) in batch]
    return stack_slices(ref, T, arrays)
end

# Slice `k` of a batch of matrices as an array of its own. On a device a contiguous view is already
# such an array, so nothing is copied.
function matrix_slice(X::AbstractArray{<:Any, 3}, k::Integer)
    v = view(X, :, :, k)
    return v isa DenseArray ? v : copy(v)
end

# Multiply the leading legs of every tensor in the batch `X`, of size (legs..., rest..., members),
# by its own matrix: leg `j` by `op(Ms[j][:, :, member])` with `op` as `t` says ('N' or 'T').
#
# The intermediate arrays are released as soon as they are spent: a batch can be a large share of
# the device's memory, which would otherwise fill up with them between garbage collections.
function mode_products(t::Char, X, Ms)
    k = length(Ms)
    nb = size(X, ndims(X))
    Y = X
    for j in 1:k
        dims = size(Y)
        flat = reshape(Y, dims[1], :, nb)
        Z = batched_mul(t, 'N', Ms[j], flat)
        release_unless(X, flat, Y)
        Y = reshape(Z, dims)
        if k > 1
            # bring the next leg to the front; after the last one the legs are back in order
            P = TensorInterface.permute_axes(Y, (2:k..., 1, (k + 1):length(dims)...))
            release!(Y)
            release!(Z)
            Y = P
        else
            release_unless(Y, Z)
        end
    end
    return Y
end

# Release each of `arrays` that is not the very array `keep`.
function release_unless(keep, arrays...)
    for A in arrays
        A === keep || release!(A)
    end
    return nothing
end

# Greedy vertex colouring in breadth-first order: neighbours never share a colour. Two colours on
# a bipartite graph, at most one more than the largest degree in general.
function vertex_colouring(g::AbstractGraph)
    colour = Dict{vertextype(g), Int}()
    for root in vertices(g)
        haskey(colour, root) && continue
        queue = vertextype(g)[root]
        colour[root] = 1
        while !isempty(queue)
            v = popfirst!(queue)
            for n in neighbors(g, v)
                haskey(colour, n) && continue
                used = Set(get(colour, m, 0) for m in neighbors(g, n))
                colour[n] = first(c for c in 1:(length(used) + 1) if c ∉ used)
                push!(queue, n)
            end
        end
    end
    return colour
end
