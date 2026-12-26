@eval module $(gensym())
using LinearAlgebra, Random, Test
using TensorNetworkQuantumSimulator
import LabelledTensors as LT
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

@testset "CTMRG finishes with exact projectors" begin
    Random.seed!(525)
    ψ = random_tensornetworkstate(ComplexF64, grid((4, 4)), "S=1/2"; bond_dimension = 4)
    cache = CTMRGCache(ψ, 16)
    z(c) = expect(c, ("Z", (2, 2)))
    # Pass two uses a 256 × 256 split. Even a permissive stopping rule
    # must then run both exact finishing passes.
    a = update(cache; randomized = true, tolerance = Inf, maxiter = 4)
    b = update(cache; randomized = true, tolerance = nothing, maxiter = 4)
    ref = update(cache; tolerance = nothing, maxiter = 4)
    @test z(a) ≈ z(b)
    @test z(a) ≈ z(ref) atol = 1e-5
    @test isempty(cache.projectors)
end
end
