using TensorNetworkQuantumSimulator
using LinearAlgebra: norm
using Random: seed!

# BP is exact on a chain. How much do short loops matter on a lattice?
function compare_loop_corrections(g, max_configuration_size; bond_dimension = 3)
    ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension)

    # Make the BP norm one. Any difference from the exact norm is now easy to see.
    ψ = normalize(ψ; alg = "bp")
    bp = real(norm(ψ; alg = "bp"))
    corrected = real(norm(ψ; alg = "loopcorrections", max_configuration_size))
    exact = real(norm(ψ; alg = "exact"))
    return (; bp, corrected, exact)
end

function show_norms(name, g, max_configuration_size)
    result = compare_loop_corrections(g, max_configuration_size)
    println("\n$name lattice, $(nvertices(g)) sites")
    println("BP norm             ", result.bp)
    println("With short loops    ", result.corrected)
    println("Exact norm          ", result.exact)
end

seed!(1634)
show_norms("Line", grid((4, 1)), 0)

# Include loops shorter than two hexagons (12 edges) or two squares (8 edges).
show_norms("Hexagonal", hexagonal_lattice(4, 4), 11)
show_norms("Square", grid((4, 4)), 7)
