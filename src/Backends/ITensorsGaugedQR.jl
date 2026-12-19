# Diagonal messages need no eigensolve. On the GPU use one reduction,
# rather than scanning the off-diagonal entries on the host.
diagonal_message(M::Matrix) = LinearAlgebra.isdiag(M)
function diagonal_message(M)
    return mapreduce((x, i) -> i[1] == i[2] || iszero(x), &, M, CartesianIndices(M); init = true)
end

# Preserve the CPU eigensolve and its eigenvalue ordering.
function message_eigen(M::Matrix{T}, cutoff) where {T}
    W = convert(Matrix{promote_type(T, Float64)}, M)
    values, vectors = LinearAlgebra.eigen(LinearAlgebra.Hermitian(W); sortby = x -> -abs(x))
    return real(T).(values), convert(Matrix{T}, vectors)
end

# On the device, take single-precision eigenpairs as candidates and test each
# against the original matrix, relative to its distance from the cutoff. A large
# residual can change the rank or the inverse root.
function message_eigen(M::AbstractMatrix{T}, cutoff) where {T}
    real(T) === Float32 || return LinearAlgebra.eigen(LinearAlgebra.Hermitian(M))
    A = similar(M)
    A .= LinearAlgebra.Hermitian(M)
    s, U = LinearAlgebra.eigen(LinearAlgebra.Hermitian(A))
    gap = abs.(abs.(s) .- Float32(cutoff))
    # Target roughly two thirds of the working precision in the scaled residual.
    tol = cbrt(eps(Float32))^2
    if all(gap .> tol .* abs.(s))
        residual = A * U
        residual .= (residual .- U .* transpose(s)) ./ transpose(gap)
        LinearAlgebra.norm(residual) < tol && return s, U
    end

    # Recompute from the original message in double precision on the GPU.
    W = promote_type(T, Float64).(M)
    values, vectors = LinearAlgebra.eigen(LinearAlgebra.Hermitian(W))
    return Float32.(values), T.(vectors)
end

on_device(ref, x::AbstractArray) = copyto!(similar(ref, eltype(x), size(x)), x)
on_device(ref, x::LinearAlgebra.Diagonal) = LinearAlgebra.Diagonal(on_device(ref, x.diag))

# Read the same Hermitian triangle as safe_eigen, including for (b′, b) storage.
# The roots take the scalar type `T` of the site tensor: a gate leaves real
# singular values as the message on its bond, even in a complex state.
function environment_roots(M::AbstractMatrix, cutoff, ::Type{T} = eltype(M)) where {T}
    reversed = M isa LinearAlgebra.Transpose
    stored = reversed ? parent(M) : M
    if !(stored isa Matrix) && size(stored, 1) < DEVICE_EIGEN_MINDIM
        # Each device call has a fixed cost. Compute small roots on the CPU.
        host = Array(stored)
        w = environment_roots(reversed ? transpose(host) : host, cutoff, T)
        isnothing(w) && return nothing
        return (; forward = on_device(stored, w.forward), inverse = on_device(stored, w.inverse), w.invertible)
    end
    if diagonal_message(stored)
        λ = real.(diag(stored))
        U = I
    else
        λ, U = message_eigen(stored, cutoff)
        reversed && (U .= conj.(U))
        eltype(U) == T || (U = T.(U))
    end
    lo, hi = extrema(λ)
    isfinite(lo) && isfinite(hi) && lo >= -cutoff || return nothing
    d = map(x -> x <= cutoff ? zero(T) : T(sqrt(x)), λ)
    root(v) = U === I ? LinearAlgebra.Diagonal(v) : (U * LinearAlgebra.Diagonal(v)) * U'
    return (;
        forward = root(d),
        inverse = root(map(x -> iszero(x) ? x : inv(x), d)),
        invertible = lo > cutoff,
    )
end

# The CPU has LAPACK's triangular condition estimator. On CUDA, compute
# the one-norm condition number using the free QR buffer for the inverse.
qr_condition(R::Matrix, scratch) = LinearAlgebra.cond(LinearAlgebra.UpperTriangular(R), 1)
function qr_condition(R::AbstractMatrix{T}, scratch) where {T}
    any(iszero, diag(R)) && return real(T)(Inf)
    Rinv = reshape(view(scratch, 1:length(R)), size(R))
    copyto!(Rinv, I)
    LinearAlgebra.rdiv!(Rinv, LinearAlgebra.UpperTriangular(R))
    return LinearAlgebra.opnorm(R, 1) * LinearAlgebra.opnorm(Rinv, 1)
end

# Absorb a weight on the first leg and move that leg to the end.
function apply_weight!(dest, src, M; take_adjoint = false)
    d = size(M, 1)
    X = transpose(reshape(src, d, :))
    Y = reshape(dest, :, d)
    if M isa LinearAlgebra.Diagonal
        # Both diagonal roots are real, even for complex tensors.
        Y .= X .* transpose(M.diag)
    else
        LinearAlgebra.mul!(Y, X, take_adjoint ? M' : M)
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
    T = eltype(data)
    compatible(M) = promote_type(eltype(M), T) == T && NDTensors.iscu(M) == NDTensors.iscu(data)
    all(slot -> compatible(last(slot)), slots) || return nothing

    weights = [environment_roots(M, cutoff, T) for (_, M) in slots]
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
        apply_weight!(y, x, w.forward)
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
    if k == size(R, 2) && all(w -> w.invertible, weights) &&
            qr_condition(R, x) < eps(real(T))^(-0.25)
        pack!(Q)
        return LinearAlgebra.rdiv!(Q, LinearAlgebra.UpperTriangular(R)), R
    end

    # Otherwise form the thin Q and apply the pseudo-inverses explicitly.
    LinearAlgebra.LAPACK.orgqr!(view(A, :, 1:k), τ)
    x, y = view(y, 1:(rows * k)), view(x, 1:(rows * k))
    for w in weights
        apply_weight!(y, x, w.inverse; take_adjoint = true)
        x, y = y, x
    end
    LinearAlgebra.transpose!(Q, reshape(x, k, rows))
    return Q, R
end
