# julia --project=benchmarks/gpu test/gpu_bp.jl
using Test, Random, LinearAlgebra
using TensorNetworkQuantumSimulator
using Adapt: adapt
import CUDA
const LT = TensorNetworkQuantumSimulator.LabelledTensors

const TN = TensorNetworkQuantumSimulator
CUDA.functional() || error("GPU tests require a CUDA device")
CUDA.allowscalar(false)

@testset "CUDA dense packing" begin
    rng = Xoshiro(841)
    i, j, k = LT.Index.((2, 3, 5))
    orders = [(k, i, j), (j, k, i), (i, j, k), (k, j, i), (i, k, j)]
    batch = [(adapt(CUDA.CuArray, LT.random_tensor(rng, ComplexF64, collect(order))), (i, j, k)) for order in orders]
    ref = LT.array(first(batch)[1])
    for T in (ComplexF64, ComplexF32)
        expected = TN.stack_individually(ref, T, batch, (6, 5))
        @test Array(TN.stack_tensors(ref, T, batch, (6, 5))) == Array(expected)
    end
    # Same flattened shape, different number of physical legs.
    a, b = LT.Index.((6, 5))
    t = adapt(CUDA.CuArray, LT.random_tensor(rng, ComplexF64, [b, a]))
    mixed = Any[batch..., (t, (a, b))]
    @test Array(TN.stack_tensors(ref, ComplexF64, mixed, (6, 5))) ==
        Array(TN.stack_individually(ref, ComplexF64, mixed, (6, 5)))
end

function check_sweeps(ψ, T)
    ref = TN.device_reference(ψ)
    bp = TN.BatchedBP(ψ, ref, T)
    cache = BeliefPropagationCache(ψ)
    H = TN.batched_messages(bp, cache, ref, T)
    for (d, stack) in H
        @test all(m -> m ≈ Matrix{T}(I, d, d) * T(1 / sqrt(d)), eachslice(Array(stack); dims = 3))
    end
    expected = Dict(d => copy(a) for (d, a) in H)
    checked! = TN.bp_stepper(ref, bp, H, true)
    fixed! = TN.bp_stepper(ref, bp, H, false)
    for pass in 1:4
        if pass == 4
            # Exercise zero norms as well as nonzero and zero overlaps.
            for h in (expected, H)
                fill!(view(first(values(h)), :, :, 1), zero(T))
            end
        end
        previous = Dict(d => copy(a) for (d, a) in expected)
        TN.sweep!(bp, expected)
        if pass == 3
            @test isnothing(fixed!())
        else
            @test checked!() ≈ TN.message_change(expected, previous) atol = (real(T) == Float32 ? 3e-6 : 1e-11)
        end
        for d in keys(H)
            @test Array(H[d]) ≈ Array(expected[d])
        end
    end
    # A partially filled cache still needs identities for all missing edges.
    e, b = first(bp.edges), first(bp.bonds)
    d = LT.dim(b)
    m = CUDA.zeros(T, d, d)
    TN.setmessage!(cache, e, LT.from_array(m, (LT.prime(b), b)))
    partial = TN.batched_messages(bp, cache, ref, T)
    @test iszero(Array(view(partial[d], :, :, 1)))
    @test Array(view(partial[d], :, :, 2)) ≈ Matrix{T}(I, d, d) * T(1 / sqrt(d))
end

@testset "CUDA BP versus staged reference" begin
    @test !isnothing(Base.get_extension(TN, :TensorNetworkQuantumSimulatorCUDAExt))
    Random.seed!(815)
    for (T, d) in ((ComplexF64, 4), (ComplexF32, 3), (Float32, 2), (Float64, 9), (ComplexF64, 16))
        # A third colour and a leaf exercise stage ordering and empty input lists.
        g = chain(6)
        add_edge!(g, 1, 5)
        ψ = random_tensornetworkstate(T, g; bond_dimension = d)
        check_sweeps(adapt(CUDA.CuArray, ψ), T)
    end
    g = grid((3, 3))
    ψ = random_tensornetworkstate(ComplexF64, g; bond_dimension = 3)
    check_sweeps(adapt(CUDA.CuArray, ψ), ComplexF64)
    ψ, _ = apply_gates([("Rxx", [(1, 1), (1, 2)], 0.7)], ψ; apply_kwargs = (; maxdim = 5))
    @test length(unique(LT.dim(only(virtualinds(ψ, e))) for e in edges(g))) > 1
    check_sweeps(adapt(CUDA.CuArray, ψ), ComplexF64)
end
