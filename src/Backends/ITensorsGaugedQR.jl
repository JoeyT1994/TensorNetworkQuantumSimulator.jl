# The messages left by earlier gates are often diagonal. Otherwise read the
# same Hermitian triangle as safe_eigen, including for (b′, b) storage.
function environment_roots(M::AbstractMatrix{T}, cutoff) where {T}
    if LinearAlgebra.isdiag(M)
        λ = real.(diag(M))
        U = I
    else
        reversed = M isa LinearAlgebra.Transpose
        W = convert(Matrix{promote_type(T, Float64)}, reversed ? parent(M) : M)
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

# Absorb a weight on the first leg and move that leg to the end.
function apply_weight!(dest, src, M)
    d = size(M, 1)
    LinearAlgebra.mul!(reshape(dest, :, d), transpose(reshape(src, d, :)), M)
end

function TI.fused_gauged_qr(ψ::ITensor, right, envs::Vector, cutoff)
    isempty(envs) && return nothing
    setup = fused_setup(ψ, envs)
    isnothing(setup) && return nothing
    data, dims, legs, slots, covered = setup
    data isa Vector{<:LinearAlgebra.BlasFloat} && !isempty(data) || return nothing
    rest = legs[.!covered]
    issetequal(rest, right) || return nothing
    all(slot -> eltype(last(slot)) == eltype(data), slots) || return nothing

    weights = [environment_roots(M, cutoff) for (_, M) in slots]
    any(isnothing, weights) && return nothing
    left = first.(slots)
    order = [left; findall(!, covered)]
    Q, R = weighted_qr(data, dims, order, weights)
    q = Index(size(R, 1), "Link,qr")
    return ITensors.itensor(Q, legs[left]..., q), ITensors.itensor(R, q, rest...)
end

function weighted_qr(data::Vector{T}, dims, order, weights) where {T}
    n = length(data)
    a, b = fused_buffers(data, T, n)
    x, y = view(a, 1:n), view(b, 1:n)
    pack!(dest) = permutedims!(reshape(dest, dims[order]...), reshape(data, dims...), order)
    pack!(x)
    rows = 1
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
    Q = Matrix{T}(undef, rows, k)

    # Wψ = QR implies W⁻¹Q = ψ/R when no directions were discarded.
    # Skip the solve if the estimated loss exceeds a quarter of the digits.
    if k == size(R, 2) && all(w -> w.invertible, weights)
        upper = LinearAlgebra.UpperTriangular(R)
        if LinearAlgebra.cond(upper, 1) < eps(real(T))^(-0.25)
            pack!(Q)
            return LinearAlgebra.rdiv!(Q, upper), R
        end
    end

    # Otherwise form the thin Q and apply the pseudo-inverses explicitly.
    LinearAlgebra.LAPACK.orgqr!(view(A, :, 1:k), τ)
    x, y = view(y, 1:(rows * k)), view(x, 1:(rows * k))
    for w in weights
        apply_weight!(y, x, w.inverse')
        x, y = y, x
    end
    LinearAlgebra.transpose!(Q, reshape(x, k, rows))
    return Q, R
end
