# Run in an environment with TNQS, CUDA, ITensors and TensorKit.
include("run.jl")
import ITensors, TensorKit

CUDA.functional() || error("Backend tests require a CUDA device.")
CUDA.allowscalar(false)

@testset "TNQS backend selection on CUDA" begin
    @test tensor_backend() == :labelledtensors
    @testset "$kind $T" for kind in (:dense, :spin, :fermion), T in (ComplexF64, ComplexF32)
        m = small_circuit(kind, T)
        ref = evolve_circuit(m, m.initial, false, false)
        @testset "$name" for name in (:labelledtensors, :itensors, :tensorkit)
            println("Testing $name on $kind $T")
            flush(stdout)
            gpu = with_tensor_backend(name) do
                @test tensor_backend() == name
                evolve_circuit(m, on_gpu(m.initial), false, false)
            end
            @test tensor_backend() == :labelledtensors
            check_device(gpu.cache, T)
            err = maximum(abs, gpu.signal - ref.signal)
            println("Max difference from native CPU = ", err)
            @test err < (T == ComplexF64 ? 1e-7 : 1e-3)
        end
    end
end
