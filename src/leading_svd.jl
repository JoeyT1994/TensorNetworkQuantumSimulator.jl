# The `k` largest singular values of a matrix and their vectors, to the accuracy of a full SVD. If `k` is
# small this takes much less time: the bases grow from a random block by block Lanczos steps until the
# triplets are converged. Use the full SVD if the basis gets too wide or
# the projected spectrum cannot certify a gap at the cut.
const LANCZOS_OVERSAMPLING = 8

function leading_svd(M::AbstractMatrix{T}, k::Integer) where {T}
    d = minimum(size(M))
    width = k + LANCZOS_OVERSAMPLING
    T <: LinearAlgebra.BlasFloat && 8 * width <= d || return robust_svd(M)
    like_M(A) = copyto!(similar(M, eltype(A), size(A)), A)     # from the CPU to where M is
    U = orthonormal!(M * like_M(randn(Xoshiro(901), T, size(M, 2), width)))
    V = orthonormal!(M' * U)
    MV = M * V
    while true
        F = robust_svd(to_cpu(U' * MV))
        (all(isfinite, F.S) && F.S[1] > 0) || return robust_svd(M)
        S, u, v = F.S[1:k], F.U[:, 1:k], F.V[:, 1:k]
        # Mᴴ U = V S holds by construction, so only M V = U S can be off
        residual = MV * like_M(v) - U * like_M(u * Diagonal(S))
        tol = sqrt(d) * eps(real(T))
        if norm(residual) <= tol * S[1]
            # A converged triplet need not be a leading one. Each singular
            # value of U' M V is a lower bound on the corresponding one of M.
            # If M had another value >= S[k], its Frobenius norm would be
            # at least the norm below. Leave room for roundoff and defer
            # ties to the full spectrum so truncation can see the whole group.
            bound = copy(F.S)
            bound[k + 1] = S[k]
            norm(M) < (1 - 8tol) * norm(bound) || return robust_svd(M)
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
