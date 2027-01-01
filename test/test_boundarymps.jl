@eval module $(gensym())
using TensorNetworkQuantumSimulator: datatype
using LinearAlgebra: norm
using Random
using TensorNetworkQuantumSimulator
using Test: @testset, @test
const TNQS = TensorNetworkQuantumSimulator


@testset "Test BoundaryMPS" begin
    Random.seed!(123)
    g = grid((3, 3))

    @testset "A partition sweep shares geometry and isolates its messages" begin
        cache = BoundaryMPSCache(zerostate(grid((8, 3))), 2)
        p = TNQS.partitions(cache)[3]
        work = TNQS.partition_workspace(cache, p)
        @test network(work) === network(cache)
        @test TNQS.supergraph(work) === TNQS.supergraph(cache)
        @test length(messages(work)) == 6
        @test all(e -> first(dst(e)) == 3, keys(messages(work)))
        TNQS.update_partition!(work, p)
        @test length(messages(work)) == 10
        @test length(messages(cache)) == 42
    end

    @testset "Truncated density fit is stable under roundoff" begin
        ψ = tensornetworkstate(ComplexF64, v -> v == (2, 2) ? "2" : "0", g, "Boson"; nmax = 2)
        gates = trotter_gates(Hamiltonian("BoseHubbard", g; J = 1.0, U = 4.0), siteinds(ψ), -0.08im)
        cache = BeliefPropagationCache(ψ)
        for _ in 1:4
            cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim = 4, cutoff = 1e-10))
        end
        ψ = network(cache)
        obs = [("N", v) for v in vertices(g)]
        density(b) = real.(expect(update(b), obs))
        initial = BoundaryMPSCache(ψ, 8)
        rng = Xoshiro(1)
        perturbed = TNQS.map_messages(initial) do m
            m + 1e-14 * TNQS.random_tensor(rng, ComplexF64, TNQS.inds(m))
        end
        n = density(initial)
        @test maximum(abs, n - density(perturbed)) < 1e-10
        @test maximum(abs, n - density(BoundaryMPSCache(ψ, 8))) < 1e-10
        @test maximum(abs, n - real.(expect(ψ, obs; alg = "exact"))) < 1e-4
    end

    #BMPS Cache
    for eltype in [Float32, Float64, ComplexF32, ComplexF64]
        ψ = random_tensornetwork(eltype, g; bond_dimension = 2)
        ψ_BMPS = BoundaryMPSCache(ψ, 4)
        @test network(ψ_BMPS) isa TensorNetwork
        @test ψ_BMPS isa BoundaryMPSCache
        @test graph(ψ_BMPS) == g
        @test datatype(ψ_BMPS) == datatype(ψ)
        @test scalartype(ψ_BMPS) == scalartype(ψ)

        @test isempty(TNQS.contraction_sequences(ψ_BMPS))
        ψ_BMPS = update(ψ_BMPS)
        @test isempty(TNQS.contraction_sequences(ψ_BMPS))
        z_bmps = partitionfunction(ψ_BMPS)
        @test z_bmps ≈ contract(ψ; alg = "exact")
        @test z_bmps ≈ contract(ψ; alg = "boundarymps", env_maxdim = 4)
    end

    #BMPS Cache
    s = siteinds("S=1", g)
    for eltype in [Float32, Float64, ComplexF32, ComplexF64]
        ψ = random_tensornetworkstate(eltype, g; bond_dimension = 2)
        ψ_BMPS = BoundaryMPSCache(ψ, 4)
        @test network(ψ_BMPS) isa TensorNetworkState
        @test ψ_BMPS isa BoundaryMPSCache
        @test graph(ψ_BMPS) == g
        @test datatype(ψ_BMPS) == datatype(ψ)
        @test scalartype(ψ_BMPS) == scalartype(ψ)

        ψ_BMPS = update(ψ_BMPS)
        # contraction orders are memoised only while a cache updates: none are left behind
        @test isempty(TNQS.contraction_sequences(ψ_BMPS))
        @test isempty(TNQS.contraction_sequences(TNQS.update_partition(ψ_BMPS, first(TNQS.partitions(ψ_BMPS)))))
        z_bmps = partitionfunction(ψ_BMPS)
        @test z_bmps ≈ norm_sqr(ψ; alg = "exact")
        @test z_bmps ≈ norm_sqr(ψ; alg = "boundarymps", env_maxdim = 4)

        vs = [(2, 1), (2, 3)]
        ρ_bmps_1 = rdm(ψ_BMPS, vs)
        ρ_bmps_2 = reduced_density_matrix(ψ, vs; alg = "boundarymps", env_maxdim = 4)
        ρ_exact = reduced_density_matrix(ψ, vs; alg = "exact")
        @test norm(ρ_bmps_1 - ρ_bmps_2) <= 10 * eps(real(eltype))
        @test norm(ρ_bmps_1 - ρ_exact) <= 10 * eps(real(eltype))

        s_exact = von_neumann_entanglement_entropy(ψ, vs; alg = "exact")
        s_bmps_1 = von_neumann_entanglement_entropy(ψ, vs; alg = "boundarymps", env_maxdim = 4)
        s_bmps_2 = TNQS.renyi_entropy(ρ_bmps_2; α = 1)
        @test abs(s_bmps_1 - s_exact) <= 10 * eps(real(eltype))
        @test abs(s_bmps_1 - s_bmps_2) <= 10 * eps(real(eltype))
    end
end

end
