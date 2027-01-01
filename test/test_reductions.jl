@eval module $(gensym())
using LinearAlgebra, Random, Test
using TensorNetworkQuantumSimulator
import TNQSTensors as LT
const TN = TensorNetworkQuantumSimulator

@testset "Wide and tall gate sides" begin
    rng = Xoshiro(532)
    for m in (2, 4, 7)
        i, b, s = LT.Index(m), LT.Index(2), LT.Index(2)
        M = randn(rng, ComplexF64, m, 4)
        a = LT.from_array(reshape(M, m, 2, 2), (i, b, s))
        q, r, link = TN.split_reduced(a, [b, s])
        @test q * r ≈ a
        @test LT.dim(link) == min(m, 4)
        if m <= 4
            @test LT.array(q) == I
        else
            @test istriu(reshape(LT.array(r), 4, 4))
        end
        # A singular environment must still project out its null space.
        w = collect(1.0:m)
        w[1] = 0
        env = LT.from_array(Matrix(Diagonal(w)), (i, LT.prime(i)))
        q, r = TN.gauged_qr(a, [b, s], [env], 1e-12)
        expected = copy(M)
        expected[1, :] .= 0
        @test reshape(LT.array(q * r, i, b, s), m, 4) ≈ expected
        if m <= 4
            @test reshape(LT.array(r), m, 4) ≈ Diagonal(sqrt.(w)) * M
        end
        @test reshape(LT.array(a), m, 4) == M
    end
end

@testset "Randomized gate truncation" begin
    rng = Xoshiro(88)
    # Identity gate on a large bond. The reported error includes the
    # component of the input outside the estimated singular subspace.
    D = 96
    r1, r2 = (randn(rng, ComplexF64, D, 2D) for _ in 1:2)
    gate = reshape(Matrix{ComplexF64}(I, 4, 4), 2, 2, 2, 2)
    side(R) = reshape(permutedims(reshape(R, D, D, 2), (1, 3, 2)), 2D, D)
    A = side(r1) * transpose(side(r2))
    for randomized in (false, true)
        x, y, s, err = TN.reduced_update(gate, r1, r2, D, 2, 2; maxdim = 12, cutoff = 1e-12, randomized)
        @test length(s) == 12
        @test err ≈ norm(A - reshape(x, 2D, 12) * transpose(reshape(y, 2D, 12)))^2 / norm(A)^2
    end

    ψ = random_tensornetworkstate(ComplexF64, chain(4); bond_dimension = 3)
    gates = [("Rxx", [1, 2], 0.1), ("Ryy", [3, 4], 0.2)]
    for batched in (false, true)
        original, e = apply_gates(gates, ψ; batched, apply_kwargs = (; maxdim = 2))
        candidate, f = apply_gates(gates, ψ; batched, apply_kwargs = (; maxdim = 2, randomized = true))
        @test e ≈ f
        @test expect(original, ("Z", 2); alg = "exact") ≈ expect(candidate, ("Z", 2); alg = "exact")
    end
end

@testset "Leading singular values" begin
    rng = Xoshiro(525)
    k = 6
    for T in (Float32, ComplexF64), (m, n) in ((300, 200), (200, 300))
        d = min(m, n)
        orthonormal(m) = Matrix(qr(randn(rng, T, m, d)).Q)
        U, V = orthonormal(m), orthonormal(n)
        tol = 100 * eps(real(T))
        # decaying, equal in groups of four (one is cut), of rank three, and flat (left to the full SVD)
        for s in (exp.(-(0:(d - 1)) / 2), exp.(-((0:(d - 1)) .÷ 4)), [3; 2; 1; zeros(d - 3)], 1 .- (0:(d - 1)) / 10d)
            M = Matrix{T}(U * Diagonal(s) * V')
            F = TN.leading_svd(M, k)
            A = F.U[:, 1:k] * Diagonal(F.S[1:k]) * F.Vt[1:k, :]
            @test F.S[1:k] ≈ s[1:k] atol = tol
            @test opnorm(M - A) ≈ s[k + 1] atol = tol
            @test F.U[:, 1:k]' * F.U[:, 1:k] ≈ I && F.Vt[1:k, :] * F.Vt[1:k, :]' ≈ I
        end
        @test iszero(TN.leading_svd(zeros(T, m, n), k).S)
    end
end

@testset "Leading singular values by charge, symmetry $symmetry" for symmetry in (nothing, "U1")
    rng = Xoshiro(526)
    leg(d) = isnothing(symmetry) ? LT.Index(3d) : LT.new_index(3d; symmetry, charges = repeat(0:2; inner = d))
    i, j, k = leg(130), leg(130), leg(10)
    # rank 30, with a fast decaying spectrum
    D = LT.from_array(Matrix(Diagonal(exp.(-(1.0:30)))), (LT.dag(k), k'))
    C = LT.random_tensor(rng, ComplexF64, [i, k]) * D * LT.random_tensor(rng, ComplexF64, [LT.dag(k'), LT.dag(j)])
    trunc = TN.truncation_strategy(; maxdim = 7, rtol = 1.0e-12)
    full = TN.truncated_svd(C, [i]; trunc)
    leading = TN.truncated_svd(C, [i]; trunc, matrix_svd = M -> TN.leading_svd(M, 7))
    @test TN.contract(collect(leading)) ≈ TN.contract(collect(full))
end

@testset "Leading SVD certifies the cut" begin
    d, k = 160, 3
    # Hide a dominant singular vector from the starting block. The other
    # Ritz triplets can have zero residual even though the largest is missing.
    Q = Matrix(qr(randn(Xoshiro(901), d, k + TN.LANCZOS_OVERSAMPLING)).Q)
    v = randn(Xoshiro(1), d)
    for _ in 1:2
        v -= Q * (Q' * v)
    end
    normalize!(v)
    M = I + v * v'
    @test TN.leading_svd(M, k).S[1:k] ≈ [2, 1, 1]
    # A rank-one matrix has an exact gap and converges in the first block.
    rankone = zeros(d, d)
    rankone[1, 1] = 1
    @test TN.leading_svd(rankone, 1).S ≈ [1.0]
    # An exact tie through maxdim must be visible to the truncation rule.
    i, j, l = LT.Index(d), LT.Index(d), LT.Index(d)
    A = LT.from_array(Matrix{Float64}(I, d, d), [i, l])
    spectrum = [1.; 0.7; fill(0.25, 4); zeros(d - 6)]
    B = LT.from_array(Matrix(Diagonal(spectrum)), [l, j])
    _, _, w = TN.projector_pair([A], [B], [l], 4)
    @test LT.dim(w) == 2

    # The same tie inside a charge sector must survive the global cutoff.
    leg() = LT.new_index(d + 1; symmetry = "U1", charges = [zeros(Int, d); 1])
    i, j = leg(), leg()
    C = LT.from_array(Matrix(Diagonal([spectrum; 0.1])), [i, LT.dag(j)])
    trunc = TN.truncation_strategy(; maxdim = 4, rtol = 1.0e-12)
    _, S, _ = TN.truncated_svd(C, [i]; trunc, matrix_svd = M -> TN.leading_svd(M, 4))
    @test TN.diagonal(S) ≈ [1.0, 0.7]
end

@testset "Leading SVD settles for the leading values, $T" for T in (Float32, ComplexF32, Float64, ComplexF64)
    # The kept values are a small part of the norm, as on the cuts of CTMRG: in single precision the
    # norm of the matrix cannot tell whether one of them was missed. More than k values are a full SVD.
    d, k = 400, 10
    rng = Xoshiro(527)
    U, V = (Matrix(qr(randn(rng, T, d, d)).Q) for _ in 1:2)
    s = exp.(-(0:(d - 1)) .* 0.9)
    F = TN.leading_svd(Matrix{T}(U * Diagonal(s) * V'), k)
    @test length(F.S) == k
    @test F.S ≈ s[1:k] atol = 100 * eps(real(T))
end

@testset "Negligible entries are dropped, $T" for T in (Float32, Float64)
    i = LT.Index(4)
    small, tiny = T(1.0e-10), sqrt(floatmin(T)) / 2
    for scale in (one(T), sqrt(floatmin(T)), inv(sqrt(floatmin(T))))       # whatever the scale of the tensor
        t = LT.from_array(scale * [1, small, tiny, 0], [i])
        before = copy(LT.array(t, i))
        @test LT.array(TN.drop_negligible(t), i) == scale * [1, small, 0, 0]
        @test LT.array(t, i) == before
    end
    z = LT.from_array([1, complex(small, tiny), complex(tiny, -small), 0], [i])
    @test LT.array(TN.drop_negligible(z), i) == [1, small, complex(0, -small), 0]
    t = LT.from_array(T[1, small, 0, 0], [i])
    @test TN.drop_negligible(t) === t
end

@testset "A subnormal local norm can belong to a normalized state" begin
    for T in (Float32, Float64)
        ψ = zerostate(T, chain(2))
        c = sqrt(floatmin(T) / 2)
        ψ[1] = c * ψ[1]
        ψ[2] = inv(c) * ψ[2]
        @test norm_sqr(ψ; alg = "bp") ≈ 1
        @test expect(ψ, ("Z", 1); alg = "bp") ≈ 1
    end
end
end
