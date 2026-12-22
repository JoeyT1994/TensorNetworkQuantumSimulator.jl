@eval module $(gensym())
using Test
using Adapt: adapt
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TensorInterface as TI, bp_factors, setmessage!
import ITensors as IT
const ITENSORS = TensorNetworkQuantumSimulator.TENSOR_BACKEND == "itensors"

@testset "Converting a cache preserves the original" begin
    ψ = zerostate(chain(2))
    e = only(edges(ψ))
    for form in (QuadraticForm(ψ), BilinearForm(ψ, ψ))
        cache = BeliefPropagationCache(form)
        setmessage!(cache, e, [message(cache, e)])
        converted = adapt(Float32, cache)
        @test eltype(only(message(converted, e))) == Float32
        @test all(t -> eltype(t) == Float32, bp_factors(network(converted), src(e)))
        @test eltype(only(message(cache, e))) == Float64
    end
    @test eltype(ψ[src(e)]) == Float64
end

@testset "Array extraction and SVD" begin
    i, j, k = TI.new_index.((2, 3, 2))
    a = reshape(ComplexF32.(1:12), 2, 3, 2)
    t = TI.from_array(a, (i, j, k))
    @test TI.matrix(t, (k, i), (j,)) == reshape(permutedims(a, (3, 1, 2)), 4, 3)

    # A forced conversion to Array would discard the input's storage.
    ρ = TI.from_array(GenericArray([3.0 0; 0 1]), (i, k))
    m = TI.matrix(ρ, (i,), (k,))
    @test parent(m) isa GenericArray
    @test TI.diagonal(ρ) isa GenericArray
    @test TI.to_cpu(m) isa Matrix
    L, R, S, err = TI.factorize_svd(TI.to_cpu(ρ), [i]; maxdim = 1, ortho = "none")
    @test TI.diagonal(S) ≈ [3]
    @test err ≈ 0.1
    @test TI.matrix(L * R, (i,), (k,)) ≈ [3 0; 0 0]
end

ITENSORS && @testset "Symmetry sectors" begin
    i = IT.Index(IT.QN(0) => 1, IT.QN(1) => 1)
    j = TI.dag(TI.prime(i))
    ρ = IT.ITensor([3.0 0; 0 2], i, j)
    @test TI.matrix(ρ, [i], [j]) == [3 0; 0 2]
    @test TI.diagonal(ρ) == [3, 2]
    @test_throws ArgumentError TI.truncated_svd(ρ, [i]; trunc = TI.truncation_strategy(; maxdim = 1))
end

ITENSORS && @testset "ITensors functions on package objects" begin
    ψ = random_tensornetworkstate(ComplexF64, chain(3); bond_dimension = 2)
    tn = random_tensornetwork(Float64, chain(3); bond_dimension = 2)
    @test IT.contract(tn; alg = "exact") ≈ TensorNetworkQuantumSimulator.contract(tn; alg = "exact")
    @test IT.inner(ψ, ψ; alg = "exact") ≈ inner(ψ, ψ; alg = "exact")
    @test IT.datatype(ψ) == TensorNetworkQuantumSimulator.datatype(ψ)
end
end
