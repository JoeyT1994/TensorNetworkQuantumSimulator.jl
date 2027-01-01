@eval module $(gensym())
using Random
using TensorNetworkQuantumSimulator
using Test: @testset, @test


@testset "Test forms" begin
    Random.seed!(123)
    g = grid((3, 3))
    s = siteinds("S=1/2", g)

    @testset "A quadratic form absorbs its scale once, including the phase" begin
        ψ = zerostate(ComplexF64, chain(2))
        ψ[1] = 2ψ[1]
        for phase in (1, -1, im)
            f = QuadraticForm(ψ)
            o = TensorNetworkQuantumSimulator.operator(f)
            o[1] = phase * o[1]
            cache = update(BeliefPropagationCache(f))
            @test partitionfunction(rescale(cache)) ≈ 1
            @test partitionfunction(cache) ≈ 4phase
        end
    end

    #Quadratic Form
    for eltype in [Float32, Float64, ComplexF32, ComplexF64]
        ψ = random_tensornetworkstate(eltype, g, s; bond_dimension = 2)
        ψ = normalize(ψ; alg = "bp")
        ψψ = QuadraticForm(ψ)
        @test ψψ isa QuadraticForm
        @test scalartype(ψψ) == eltype
        @test graph(ψψ) == g

        ψψ_bpc = update(BeliefPropagationCache(ψψ))
        @test partitionfunction(ψψ_bpc) ≈ norm_sqr(ψ; alg = "bp")

        env_maxdim = 16
        ψψ_bmps = update(BoundaryMPSCache(ψψ, env_maxdim))
        @test partitionfunction(ψψ_bmps) ≈ norm_sqr(ψ; alg = "exact")
    end

    #BiLinear Form
    g = comb_tree((3, 3))
    s = siteinds("S=1/2", g)
    for eltype in [Float32, Float64, ComplexF32, ComplexF64]
        ψ = random_tensornetworkstate(eltype, g, s; bond_dimension = 3)
        ϕ = random_tensornetworkstate(eltype, g, s; bond_dimension = 4)
        ψ, ϕ = normalize(ψ; alg = "bp"), normalize(ϕ; alg = "bp")
        ψϕ = BilinearForm(ψ, ϕ)
        @test ψϕ isa BilinearForm
        @test scalartype(ψϕ) == eltype
        @test graph(ψϕ) == g

        ψϕ_bpc = update(BeliefPropagationCache(ψϕ))

        @test partitionfunction(ψϕ_bpc) ≈ inner(ψ, ϕ; alg = "bp")
    end

end

end
