# Run with the same environment as benchmarks/gpu/backends.jl plus LabelledTensors.
using Test, LinearAlgebra, Random
using Adapt: adapt
import CUDA, ITensors, TensorKit
import LabelledTensors as LT
import TensorNetworkQuantumSimulator as TNQS

CUDA.functional() || error("GPU tests require a CUDA device")
CUDA.allowscalar(false)

function check_result(t, ref)
    @test t.data isa CUDA.CuArray
    @test eltype(t) == eltype(ref)
    @test LT.to_cpu(t) ≈ ref
end

function check_backend(name, T)
    rng = Xoshiro(919)
    i, j, k, l = LT.Index.((18, 2, 7, 6))
    a = LT.random_tensor(rng, T, [i,k,j])
    b = LT.random_tensor(rng, T, [l,k])
    ref = a*b
    scalar_ref = a*a
    x, y = adapt(CUDA.CuArray,a), adapt(CUDA.CuArray,b)
    TNQS.with_tensor_backend(name) do
        @testset "interleaved" begin
            check_result(TNQS.contract(x,y), ref)
        end
        @testset "complete contraction" begin
            check_result(TNQS.contract(x,x), scalar_ref)
        end
        @testset "QR" begin
            q,r = TNQS.tensor_qr(x,[i,j])
            @test q.data isa CUDA.CuArray && r.data isa CUDA.CuArray
            check_result(q*r, a)
        end
        @testset "SVD" begin
            u,s,v = TNQS.tensor_svd(x,[i,j])
            @test all(t -> t.data isa CUDA.CuArray, (u,s,v))
            check_result(u*s*v, a)
        end
    end
    @testset "U(1)" begin
        leg() = LT.new_index(6; charges=[0,0,1,1,1,2])
        i,j,k,l,m,n = ntuple(_ -> leg(),6)
        a = LT.random_tensor(rng, T, [i,j,LT.dag(k),LT.dag(l)])
        b = LT.random_tensor(rng, T, [k,l,LT.dag(m),LT.dag(n)])
        ref = a*b
        TNQS.with_tensor_backend(name) do
            check_result(TNQS.contract(adapt(CUDA.CuArray,a), adapt(CUDA.CuArray,b)), ref)
        end
    end
end

@testset "Backend selection on CUDA" begin
    @testset "$name $T" for name in (:labelledtensors,:itensors,:tensorkit), T in (ComplexF64, ComplexF32)
        println("Testing $name $T")
        flush(stdout)
        check_backend(name,T)
    end
    @test TNQS.tensor_backend() === :labelledtensors
end
