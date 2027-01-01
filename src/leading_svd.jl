# The `k` largest singular values of a matrix and their vectors, to the accuracy of a full SVD. If `k` is
# small this takes much less time: the bases grow from a random block by block Lanczos steps until the
# triplets are converged. Use the full SVD if the basis gets too wide, or if there may be a missed value
# or no gap at the cut.
const LANCZOS_OVERSAMPLING = 8

function leading_svd(M::AbstractMatrix{T}, k::Integer) where {T}
    d = minimum(size(M))
    width = k + LANCZOS_OVERSAMPLING
    T <: LinearAlgebra.BlasFloat && 8 * width <= d || return robust_svd(M)
    like_M(A) = copyto!(similar(M, eltype(A), size(A)), A)     # from the CPU to where M is
    rng = Xoshiro(901)
    random_block() = M * like_M(randn(rng, T, size(M, 2), width))
    U = orthonormal!(random_block())
    V = orthonormal!(M' * U)
    MV = M * V
    while true
        F = robust_svd(to_cpu(U' * MV))
        (all(isfinite, F.S) && F.S[1] > 0) || return robust_svd(M)
        S, u, v = F.S[1:k], F.U[:, 1:k], F.V[:, 1:k]
        # Mᴴ U = V S holds by construction, so only M V = U S can be off
        residual = MV * like_M(v) - U * like_M(u * Diagonal(S))
        noise = sqrt(d) * eps(real(T)) * S[1]
        if norm(residual) <= sqrt(k) * noise
            # Nearly equal values at the cut are left to the full SVD, so that truncation sees the whole group.
            S[k] > noise && S[k] - F.S[k + 1] <= noise && return robust_svd(M)
            # A converged triplet need not be a leading one. If R is the part of M outside the span of U, no
            # other singular value exceeds √(S[k + 1]² + ‖R‖²). The norm of R times a random block is larger
            # than ‖R‖, except with negligible probability, and unlike ‖M‖² - ‖S‖² it is not lost to roundoff.
            R = random_block()
            R -= U * (U' * R)
            hypot(F.S[k + 1], norm(R)) <= max(S[k], sqrt(width) * noise) || return robust_svd(M)
            return (; U = U * like_M(u), S = like_M(S), Vt = (V * like_M(v))')
        end
        3 * (size(U, 2) + width) <= d || return robust_svd(M)
        new_U = orthonormal!(MV[:, (end - width + 1):end], U)
        new_V = orthonormal!(M' * new_U, V)
        U, V, MV = hcat(U, new_U), hcat(V, new_V), hcat(MV, M * new_V)
    end
end

# Orthonormal columns with the span of those of Y, which has at least as many rows, and, if given, orthogonal
# to those of Q.
function orthonormal!(Y)
    _, τ = LinearAlgebra.LAPACK.geqrf!(Y)
    return LinearAlgebra.LAPACK.orgqr!(Y, τ)
end
function orthonormal!(Y, Q)
    for _ in 1:2
        Y = orthonormal!(mul!(Y, Q, Q' * Y, -1, 1))
    end
    return Y
end
