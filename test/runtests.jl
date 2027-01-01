using TensorNetworkQuantumSimulator
using Test

@testset "TensorNetworkQuantumSimulator.jl" begin
    include("test_constructors.jl")
    include("test_tensor_interface.jl")
    include("test_symmetry.jl")
    include("test_fermions.jl")
    include("test_sites.jl")
    include("test_forms.jl")
    include("test_expect.jl")
    include("test_boundarymps.jl")
    include("test_beliefpropagation.jl")
    include("test_apply.jl")
    include("test_reductions.jl")
    include("test_batched.jl")
    include("test_threaded.jl")
    include("test_full_update.jl")
    include("test_sampling.jl")
    include("test_truncate.jl")
    include("test_contraction_sequences.jl")
    include("test_ctmrg.jl")
    include("test_circuit_import.jl")
    include("test_itensors.jl")
end
