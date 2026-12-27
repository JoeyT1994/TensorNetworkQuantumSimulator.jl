# Run in an environment with TNQS, TNQSTensors, ITensors and TensorKit.
using Test
using TensorNetworkQuantumSimulator
using Random, LinearAlgebra
import TensorNetworkQuantumSimulator as TNQS
import TNQSTensors as LT

@testset "Optional adapters require an import" begin
    @test_throws ArgumentError set_tensor_backend!(:itensors)
    @test_throws ArgumentError set_tensor_backend!(:tensorkit)
end
import ITensors, TensorKit

@testset "Backend selection across a TNQS calculation" begin
    @test tensor_backend() == :tnqstensors
    @test_throws ArgumentError set_tensor_backend!(:unknown)
    g = chain(3)
    initial = zerostate(ComplexF64, g)
    charged = tensornetworkstate(ComplexF64, v -> v == 2 ? "↓" : "↑", g,
        siteinds("S=1/2", g; symmetry = "U1"))
    for (ψ, gates) in (
        (initial, [("Ry", 1, 0.8), ("CNOT", [1,2]), ("Rx", 2, -0.3), ("CNOT", [2,3])]),
        (charged, [("Rxxyy", [1,2], 0.4), ("Rxxyy", [2,3], -0.3)]),
    )
        # Keep the global norm so the unitary circuit has unit overlap.
        evolve(s) = first(apply_gates(gates, s; apply_kwargs = (; maxdim = 4,
            cutoff = 1e-12, normalize_tensors = false)))
        ref = evolve(ψ)
        @test norm_sqr(ref; alg = "exact") ≈ 1
        obs = expect(ref, ("Z", 2); alg = "exact")
        for backend in (:itensors, :tensorkit)
            result = with_tensor_backend(backend) do
                @test tensor_backend() == backend
                @test expect(ref, ("Z", 2); alg = "exact") ≈ obs
                state = evolve(ψ)
                @test expect(state, ("Z", 2); alg = "bp") ≈ obs
                @test expect(state, ("Z", 2); alg = "exact") ≈ obs
                @test_throws ArgumentError apply_gates(gates, ψ; batched = true)
                state
            end
            @test tensor_backend() == :tnqstensors
            @test norm_sqr(result; alg = "exact") ≈ 1
            @test inner(ref, result; alg = "exact") ≈ 1
        end
    end
end

function check_backend(name)
    rng = Xoshiro(123)
    @test TNQS.tensor_backend() == name
    for sym in (nothing, "U1", "fZ2")
        leg() = isnothing(sym) ? LT.Index(3) : LT.new_index(3; charges = [0,1,0], symmetry = sym)
        i,j,k,l,m,n = ntuple(_ -> leg(),6)
        a = LT.random_tensor(rng, ComplexF64, [i,LT.dag(k),j,LT.dag(l)])
        b = LT.random_tensor(rng, Float64, [l,m,k,n])
        x = LT.random_tensor(rng, Float64, [m,n])
        for (left, right) in ((a,b), (a,x), (LT.dag(a),a), (x,LT.dag(x)))
            # The standalone library stays native even inside this scope.
            ref = left * right
            result = TNQS.contract(left, right)
            @test LT.inds(result) == LT.inds(ref)
            @test result ≈ ref
        end
        @test TNQS.tensor_backend() == name
        for rows in ([i],[i,j],[i,j,k])
            q,r = TNQS.tensor_qr(a,rows)
            @test q*r ≈ a
            u,s,v = TNQS.tensor_svd(a,rows)
            @test u*s*v ≈ a
            l,r = TNQS.tensor_factorize(a, rows; ortho = "right")
            @test l*r ≈ a
            p,t,_,err = TNQS.factorize_svd(a,rows;maxdim=2)
            l,r = TNQS.tensor_factorize(a, rows; maxdim = 2)
            @test norm(a-l*r)^2/norm(a)^2 ≈ err atol=1e-10
            @test norm(a-p*t)^2/norm(a)^2 ≈ err atol=1e-10
        end
    end
end
@testset "Switch tensor operations" begin
    for (mod, name) in ((ITensors,:itensors), (TensorKit,:tensorkit))
        TNQS.with_tensor_backend(mod) do
            check_backend(name)
        end
        @test TNQS.tensor_backend() === :tnqstensors
        @test_throws ErrorException TNQS.with_tensor_backend(() -> error("stop"), name)
        @test TNQS.tensor_backend() === :tnqstensors
        @test TNQS.set_tensor_backend!(string(mod)) === name
        @test TNQS.tensor_backend() === name
        @test TNQS.set_tensor_backend!(LT) === :tnqstensors
    end
end

@testset "Graded contraction results survive workspace reuse" begin
    rng = Xoshiro(3943)
    for symmetry in ("U1", "fU1")
        legs = [LT.new_index(48; charges = repeat([0, 1], 24), symmetry) for _ in 1:7]
        ts = [LT.random_tensor(rng, ComplexF64, [LT.dag(legs[j]), legs[j + 1]]) for j in 1:6]
        inputs = copy.(ts)
        reference = reduce(*, ts)
        LT.TensorInterface.with_kernel_workspace() do
            results = [TNQS.with_tensor_backend(name) do
                TNQS.contract(ts; sequence)
            end for name in (:tnqstensors, :itensors, :tensorkit) for sequence in (nothing, [[1, 2], [3, 4], [5, 6]])]
            @test all(result -> result ≈ reference, results)
            @test allunique(pointer(result.data) for result in results)
            @test ts == inputs
        end
    end
end
