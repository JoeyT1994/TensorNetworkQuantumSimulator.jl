@eval module $(gensym())
using Test
import LabelledTensors as LT
using Adapt: adapt
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TensorInterface as TI, bp_factors, setmessage!

@testset "Default tensor backend" begin
    @test tensor_backend() === :labelledtensors
    @test with_tensor_backend(tensor_backend, LT) === :labelledtensors
    @test_throws ArgumentError set_tensor_backend!(:unknown)
    @test tensor_backend() === :labelledtensors
end

@testset "The tensor library stays behind the interface" begin
    for (root, _, files) in walkdir(joinpath(@__DIR__, "..", "src")), file in files
        path = joinpath(root, file)
        endswith(file, ".jl") && !occursin("Backends", path) || continue
        @test !occursin(r"NativeBackend|\bITensors\b|\.(layout|legs|sectors)\b", read(path, String))
    end
end

@testset "Shared tensor types and operations" begin
    @test TensorNetworkQuantumSimulator.Index === LT.Index
    @test TensorNetworkQuantumSimulator.Tensor === LT.Tensor
    @test TI === LT.TensorInterface
    @test contract === LT.contract
    i = LT.Index(2)
    a = LT.from_array([1.0, 2.0], (i,))
    b = LT.from_array([3.0, 4.0], (i,))
    tn = TensorNetwork([a, b])
    @test contract(tn; alg = "exact") ≈ LT.scalar(a * b) ≈ 11
    ψ = zerostate(chain(2))
    @test ψ[1] isa LT.Tensor
    @test LT.commonind(ψ[1], ψ[2]) == only(virtualinds(ψ, only(edges(ψ))))
end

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
end
