using TensorNetworkQuantumSimulator
using LinearAlgebra: norm
using Printf: @printf
using Random: seed!

# Normalize with BP. The exact norm then shows how much BP missed.
function compare_loop_corrections(g, max_configuration_size; bond_dimension = 3)
    ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension)
    ψ = normalize(ψ; alg = "bp")
    bp = norm(ψ; alg = "bp")
    corrected = norm(ψ; alg = "loopcorrections", max_configuration_size)
    exact = norm(ψ; alg = "exact")
    return (; bp = real(bp), corrected = real(corrected), exact = real(exact))
end

if abspath(PROGRAM_FILE) == @__FILE__
    seed!(1634)
    # On each lattice include loops smaller than twice the shortest loop.
    cases = (("line", grid((4, 1)), 0), ("hexagonal", hexagonal_lattice(4, 4), 11),
             ("square", grid((4, 4)), 7))
    for (name, g, limit) in cases
        (; bp, corrected, exact) = compare_loop_corrections(g, limit)
        println("$name lattice, $(nvertices(g)) sites")
        @printf("BP %.7f    corrected %.7f    exact %.7f\n", bp, corrected, exact)
    end
end
