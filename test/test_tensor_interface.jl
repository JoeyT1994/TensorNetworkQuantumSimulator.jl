@eval module $(gensym())
using Adapt: adapt
using Dictionaries: Dictionary
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TensorInterface as TI
using Test
import ITensors as IT
const TNQS = TensorNetworkQuantumSimulator

@testset "Network and cache storage" begin
    g = named_grid((2, 2))
    # Each vector has the concrete index type returned by the backend.
    vs = collect(vertices(g))
    sites = Dictionary(vs, [[TI.new_index(2; tags = "S=1/2")] for _ in vs])
    ψ = zerostate(g, sites)
    @test siteinds(ψ) === sites
    @test typeof(siteinds(copy(ψ))) === typeof(sites)
    V = eltype(vs)
    tn = TensorNetwork{V}(TNQS.tensors(ψ), g)
    @test siteinds(TensorNetworkState{V}(tn, sites)) === sites
    @test_throws MethodError TensorNetwork(Dictionary(vs, ones(Int, length(vs))), g)
    @test_throws MethodError TensorNetworkState(tn, Dictionary(vs, [[1] for _ in vs]))

    e = first(edges(g))
    @test_throws MethodError BeliefPropagationCache(ψ, Dictionary{TNQS.NamedEdge, Int}([e], [1]))
    for form in (QuadraticForm(ψ), BilinearForm(ψ, ψ))
        cache = BeliefPropagationCache(form)
        m = message(cache, e)
        TNQS.setmessage!(cache, e, [m])
        converted = adapt(Float32, cache)
        @test eltype(only(message(converted, e))) == Float32
        @test all(t -> eltype(t) == Float32, TNQS.bp_factors(network(converted), first(vs)))
        @test eltype(only(message(cache, e))) == Float64
        @test eltype(ψ[first(vs)]) == Float64
    end

    ctm = CTMRGCache(ψ, 2)
    @test eltype(messages(ctm)) === eltype(TNQS.tensors(ψ))
    @test typeof(copy(ctm)) === typeof(ctm)
    @test eltype(first(values(adapt(Float32, ctm).corners))) == Float32
end

@testset "Matrix ordering, diagonal and SVD" begin
    i, j, k = TI.new_index.((2, 3, 2))
    a = reshape(ComplexF32.(1:12, 12:-1:1), 2, 3, 2)
    t = TI.from_array(a, (i, j, k))
    m = TI.matrix(t, (k, i), (j,))
    @test m == reshape(permutedims(a, (3, 1, 2)), 4, 3)
    @test eltype(m) == ComplexF32
    @test TI.to_host(m) === m
    @test TI.scalartype(TI.to_host(t, ComplexF64)) == ComplexF64
    @test_throws ArgumentError TI.diagonal(t)

    ρ = TI.from_array([3.0 0; 0 1], (i, TI.prime(i)))
    @test TI.diagonal(ρ) == [3, 1]
    @test TNQS.renyi_entropy(ρ, i; α = 2) ≈ -log(10 / 16)
    L, R, S, err = TI.factorize_svd(ρ, [i]; maxdim = 1, ortho = "none")
    @test TI.diagonal(S) ≈ [3]
    @test err ≈ 0.1
    @test TI.matrix(L * R, (i,), (TI.prime(i),)) ≈ [3 0; 0 0]
    @test TI.same_space(i, TI.sim(i))
    @test !TI.same_space(i, j)
    @test TI.dim(TI.directsum(i, j)) == 5
end

@testset "Sector information at dense boundaries" begin
    i = IT.Index(IT.QN(0) => 1, IT.QN(1) => 1)
    j = TI.dag(TI.prime(i))
    t = TI.delta(i, j)
    @test TI.isgraded(TI.directsum(i, i))
    @test !TI.same_space(i, TI.new_index(2))
    @test !TI.same_space(i, TI.dag(i))
    @test TI.fused_norm_message(t, [i], IT.ITensor[]) === nothing
    @test_throws ArgumentError TI.directsum(i, TI.new_index(2))
    @test TI.matrix(t, [i], [j]) == [1 0; 0 1]
    @test TI.diagonal(t) == [1, 1]
    ρ = IT.ITensor([3.0 0; 0 2], i, j)
    @test TI.matrix(ρ, [i], [j]) == [3 0; 0 2]
    @test TI.diagonal(ρ) == [3, 2]
    @test_throws ArgumentError TI.truncated_svd(t, [i]; trunc = TI.truncation_strategy(; maxdim = 1))
end
end
