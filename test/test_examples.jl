@eval module $(gensym())
using TensorNetworkQuantumSimulator
using Test: @testset

# The examples guard their command-line entry points, so call them explicitly.
for file in readdir(joinpath(pkgdir(TensorNetworkQuantumSimulator), "examples"); join = true)
    endswith(file, ".jl") && include(file)
end

@testset "Examples" begin
    compare_boundary_mps(grid((3, 3)))
    compare_loop_corrections(grid((3, 3)), 7)
    thermal_state()
    show_expansion()
    show_quench()
    show_scrambling()
    eagle_z62(0.7)
end
end
