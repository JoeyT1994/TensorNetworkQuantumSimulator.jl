# julia --project=benchmarks/gpu test/gpu_gates.jl
using Test, LinearAlgebra, Random
using Adapt: adapt
import CUDA
import TensorNetworkQuantumSimulator as TNQS
const LT = TNQS.TNQSTensors

CUDA.functional() || error("GPU tests require a CUDA device")
CUDA.allowscalar(false)

function check_result(t, ref)
    @test t.data isa CUDA.CuArray
    @test eltype(t) == eltype(ref)
    @test LT.to_cpu(t) ≈ ref
end

@testset "Weighted gate sides on CUDA" begin
    rng = Xoshiro(532)
    for T in (ComplexF32, ComplexF64), m in (2, 4, 7)
        i, b, s = LT.Index.((m, 2, 2))
        M = randn(rng, T, m, 4)
        site(A) = LT.from_array(reshape(A, m, 2, 2), (i, b, s))
        # A singular weight tests the inverse on Q even when Q starts as I.
        weights = T.(0:(m - 1))
        env = LT.from_array(Matrix(Diagonal(weights)), (i, LT.prime(i)))
        a = adapt(CUDA.CuArray, site(M))
        q, r = TNQS.gauged_qr(a, [b, s], [adapt(CUDA.CuArray, env)], 1e-6)
        @test q.data isa CUDA.CuArray && r.data isa CUDA.CuArray
        projected = copy(M)
        projected[1, :] .= 0
        check_result(q * r, site(projected))
        check_result(a, site(M))
        if m <= 4
            @test reshape(LT.array(LT.to_cpu(r)), m, 4) ≈ Diagonal(sqrt.(weights)) * M
        end
    end
end
