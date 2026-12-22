using TensorNetworkQuantumSimulator
using Random: seed!

# How large a boundary MPS do we need to reproduce an exact contraction?
function compare_boundary_mps(g; bond_dimension = 2)
    ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension)

    # Measure one spin near the centre and its correlation with a neighbour.
    v = first(center(g))
    w = first(neighbors(g, v))
    observables = [("Z", [v]), ("ZZ", [v, w])]
    exact = real.(expect(ψ, observables; alg = "exact"))
    bp = real.(expect(ψ, observables; alg = "bp"))

    # Keep the state fixed and double the boundary dimension each time.
    ranks = (1, 2, 4, 8, 16, 32)
    mps = map(ranks) do env_maxdim
        values = expect(ψ, observables; alg = "boundarymps", env_maxdim)
        return real.(values)
    end
    return (; exact, bp, ranks, mps)
end

function show_boundary_mps(name, g)
    result = compare_boundary_mps(g)
    println("\n$name lattice, $(nvertices(g)) sites. Each pair gives [⟨Z⟩, ⟨ZZ⟩].")
    println("Exact  ", result.exact)
    println("BP     ", result.bp)
    for (rank, values) in zip(result.ranks, result.mps)
        println("Boundary dimension $rank  ", values)
    end
end

seed!(1634)
show_boundary_mps("Line", grid((5, 1)))
show_boundary_mps("Hexagonal", hexagonal_lattice(3, 3))
show_boundary_mps("Square", grid((5, 5)))
