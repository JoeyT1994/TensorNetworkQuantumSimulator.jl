# The messages left by earlier gates are often diagonal. Otherwise read the
# same Hermitian triangle as safe_eigen, including for (b′, b) storage.
function environment_roots(M::AbstractMatrix{T}, cutoff) where {T}
    reversed = M isa LinearAlgebra.Transpose
    stored = TI.to_cpu(reversed ? parent(M) : M)
    if LinearAlgebra.isdiag(stored)
        λ = real.(diag(stored))
        U = I
    else
        W = convert(Matrix{promote_type(T, Float64)}, stored)
        values, vectors = LinearAlgebra.eigen(LinearAlgebra.Hermitian(W); sortby = x -> -abs(x))
        λ = real(T).(values)
        U = convert(Matrix{T}, vectors)
        reversed && LinearAlgebra.conj!(U)
    end
    # Leave indefinite environments to the generic implementation.
    all(x -> isfinite(x) && x >= -cutoff, λ) || return nothing
    d = map(x -> x <= cutoff ? zero(T) : T(sqrt(x)), λ)
    root(v) = U === I ? LinearAlgebra.Diagonal(v) : (U * LinearAlgebra.Diagonal(v)) * U'
    return (;
        forward = root(d),
        inverse = root(map(x -> iszero(x) ? x : inv(x), d)),
        invertible = all(!iszero, d),
    )
end

# Keep the small eigensolves on the CPU. Upload only the weights we use,
# and only the diagonal for diagonal messages.
site_weight(data, W) = data isa Vector ? W : copyto!(similar(data, size(W)), W)

# Absorb a weight on the first leg and move that leg to the end.
function apply_weight!(dest, src, ref, M; take_adjoint = false)
    d = size(M, 1)
    X = transpose(reshape(src, d, :))
    Y = reshape(dest, :, d)
    if M isa LinearAlgebra.Diagonal
        # Both diagonal roots are real, even for complex tensors.
        Y .= X .* transpose(site_weight(ref, M.diag))
    else
        W = site_weight(ref, M)
        LinearAlgebra.mul!(Y, X, take_adjoint ? W' : W)
    end
end

function TI.fused_gauged_qr(ψ::ITensor, right, envs::Vector, cutoff)
    isempty(envs) && return nothing
    setup = fused_setup(ψ, envs)
    isnothing(setup) && return nothing
    data, dims, legs, slots, covered = setup
    data isa DenseVector{<:LinearAlgebra.BlasFloat} && !isempty(data) || return nothing
    # CUDA.jl dispatches the LAPACK calls below to cuSOLVER and rdiv! to cuBLAS.
    (data isa Vector || NDTensors.iscu(data)) || return nothing
    rest = legs[.!covered]
    issetequal(rest, right) || return nothing
    all(slot -> eltype(last(slot)) == eltype(data), slots) || return nothing

    weights = [environment_roots(M, cutoff) for (_, M) in slots]
    any(isnothing, weights) && return nothing
    left = first.(slots)
    order = [left; findall(!, covered)]
    buffers = fused_buffers(data, eltype(data), length(data))
    Q, R = weighted_qr(data, dims, order, weights, buffers)
    q = Index(size(R, 1), "Link,qr")
    return ITensors.itensor(Q, legs[left]..., q), ITensors.itensor(R, q, rest...)
end

function weighted_qr(data::DenseVector{T}, dims, order, weights, (a, b)) where {T}
    n = length(data)
    x, y = view(a, 1:n), view(b, 1:n)
    pack!(dest) = permutedims!(reshape(dest, dims[order]...), reshape(data, dims...), order)
    pack!(x)
    rows::Int = 1
    for w in weights
        apply_weight!(y, x, data, w.forward)
        rows *= size(w.forward, 1)
        x, y = y, x
    end

    # The gate and bond indices now come first. Transpose into the other
    # buffer so QR can overwrite its input without modifying the state.
    A = reshape(y, rows, :)
    LinearAlgebra.transpose!(A, reshape(x, :, rows))
    _, τ = LinearAlgebra.LAPACK.geqrf!(A)
    k = length(τ)
    R = LinearAlgebra.triu!(A[1:k, :])
    Q = similar(data, rows, k)

    # Wψ = QR implies W⁻¹Q = ψ/R when no directions were discarded.
    # Skip the solve if the estimated loss exceeds a quarter of the digits.
    if k == size(R, 2) && all(w -> w.invertible, weights)
        # Only the small triangular factor needs to visit the CPU for this check.
        host_R = LinearAlgebra.UpperTriangular(TI.to_cpu(R))
        if LinearAlgebra.cond(host_R, 1) < eps(real(T))^(-0.25)
            pack!(Q)
            return LinearAlgebra.rdiv!(Q, LinearAlgebra.UpperTriangular(R)), R
        end
    end

    # Otherwise form the thin Q and apply the pseudo-inverses explicitly.
    LinearAlgebra.LAPACK.orgqr!(view(A, :, 1:k), τ)
    x, y = view(y, 1:(rows * k)), view(x, 1:(rows * k))
    for w in weights
        apply_weight!(y, x, data, w.inverse; take_adjoint = true)
        x, y = y, x
    end
    LinearAlgebra.transpose!(Q, reshape(x, k, rows))
    return Q, R
end
