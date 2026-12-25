# Run in an environment with TNQS, ITensors and TensorKit.
using Test
using TensorNetworkQuantumSimulator
import ITensors, TensorKit

@testset "Backend selection across a TNQS calculation" begin
    @test tensor_backend() == :labelledtensors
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
            @test tensor_backend() == :labelledtensors
            @test norm_sqr(result; alg = "exact") ≈ 1
            @test inner(ref, result; alg = "exact") ≈ 1
        end
    end
end
