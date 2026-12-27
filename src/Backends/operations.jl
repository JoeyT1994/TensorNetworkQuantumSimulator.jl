# Only calls made through TNQS consult the selector. In particular there are
# no overrides of Base.* or LinearAlgebra methods for another package's types.
import LinearAlgebra

function contract(a::Tensor, b::Tensor)
    name = tensor_backend()
    name === :tnqstensors && return a * b
    (isempty(a.legs) || isempty(b.legs)) && return a * b
    ca, fa, cb, fb = NativeBackend.match_legs(a.legs, b.legs)
    backend = Val(name)
    if !isnothing(a.layout) || !isnothing(b.layout)
        multiply! = (args...) -> multiply_charge_blocks!(backend, args...)
        return NativeBackend.contract_blocks(a, ca, fa, b, cb, fb, multiply!)
    end
    for k in eachindex(ca)
        a.legs[ca[k]].dim == b.legs[cb[k]].dim ||
            throw(DimensionMismatch("Contracted index dimensions differ."))
    end
    data = backend_contract(backend, a, b, ca, fa, cb, fb)
    return Tensor(data, Index[a.legs[fa]; b.legs[fb]], nothing)
end

# Preserve the caller's contraction tree, including fermionic leg ordering.
contract(a::Tensor, b::Tensor, c::Tensor) = contract(contract(a, b), c)
function contract(ts::AbstractVector; sequence = nothing)
    # Native multiplication can recycle intermediates. Custom products may retain them.
    tensor_backend() === :tnqstensors && return TensorInterface.contract(ts; sequence)
    return TensorInterface.contract(ts; sequence, product = contract)
end
apply(o::Tensor, t::Tensor) = TensorInterface.apply(o, t; product = contract)

# For graded products contract_blocks allocates the result in TNQSTensors
# and copies each backend block into it. Dense adapters return external storage.
@static if isdefined(NativeBackend, :owns_product)
    function NativeBackend.owns_product(::typeof(contract), a::Tensor, b::Tensor)
        return (!isnothing(a.layout) || !isnothing(b.layout)) && NativeBackend.owns_product(*, a, b)
    end
end

# TNQSTensors computes the fusion plans and signs. The extension sees
# the matrix slices belonging to one compatible charge at a time.
function multiply_charge_blocks!(backend, data, C, a, A, b, B)
    part(x, F, p) = reshape(view(x, (F.offsets[p]+1):F.offsets[p+1]), F.sizes[p])
    for (k, c) in enumerate(C.charges)
        i = NativeBackend.charge_position(A, c)
        j = NativeBackend.charge_position(B, c)
        dst = part(data, C, k)
        if i == 0 || j == 0
            fill!(dst, 0)
        else
            copyto!(dst, backend_matmul(backend, part(a,A,i), part(b,B,j)))
        end
    end
    return data
end

# Supply a matrix routine explicitly so scoped choices cannot affect
# factorizations performed by the caller or by unrelated packages.
function svd_options()
    name = tensor_backend()
    name === :tnqstensors && return (;)
    return (; matrix_svd = M -> backend_svd(Val(name), M))
end
function qr_options(reduce_only = false)
    name = tensor_backend()
    if name === :tnqstensors
        return reduce_only ? (; matrix_qr = TensorInterface.isometric_split) : (;)
    end
    factor = M -> backend_qr(Val(name), M)
    reduce_only || return (; matrix_qr = factor)
    return (; matrix_qr = M -> TensorInterface.isometric_split(M, factor))
end

tensor_qr(t, rows; kw...) = LinearAlgebra.qr(t, rows; kw..., qr_options()...)
# Gate and gauge updates only need an isometry and its complementary factor.
reduced_split(t, rows) = LinearAlgebra.qr(t, rows; qr_options(true)...)
tensor_svd(t, rows; kw...) = LinearAlgebra.svd(t, rows; kw..., svd_options()...)
factorize_svd(t, rows; kw...) = TensorInterface.factorize_svd(t, rows; kw..., svd_options()...)
truncated_svd(t, rows; kw...) = TensorInterface.truncated_svd(t, rows; kw..., svd_options()...)
tensor_factorize(t, rows...; kw...) =
    LinearAlgebra.factorize(t, rows...; kw..., qr_options(true)..., svd_options()...)
