@eval module $(gensym())
using TensorNetworkQuantumSimulator
using Test: @testset

@testset "Examples" begin
    for file in readdir(joinpath(pkgdir(TensorNetworkQuantumSimulator), "examples"); join = true)
        endswith(file, ".jl") && include(file)
    end
end
end
