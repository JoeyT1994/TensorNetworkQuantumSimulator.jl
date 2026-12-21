using TensorNetworkQuantumSimulator
using Printf: @printf
using Random: seed!

# Compare a local magnetization and a nearest-neighbour correlation on the
# same state as we increase the bond dimension of the boundary MPS.
function compare_boundary_mps(g; bond_dimension = 2)
    ψ = random_tensornetworkstate(ComplexF32, g, "S=1/2"; bond_dimension)
    v = first(center(g))
    w = first(neighbors(g, v))
    observables = [("Z", [v]), ("ZZ", [v, w])]
    exact = real.(expect(ψ, observables; alg = "exact"))
    bp = real.(expect(ψ, observables; alg = "bp"))
    ranks = (1, 2, 4, 8, 16, 32)
    mps = [real.(expect(ψ, observables; alg = "boundarymps", env_maxdim)) for env_maxdim in ranks]
    return (; exact, bp, ranks, mps)
end

if abspath(PROGRAM_FILE) == @__FILE__
    seed!(1634)
    for (name, g) in (("line", grid((5, 1))), ("hexagonal", hexagonal_lattice(3, 3)), ("square", grid((5, 5))))
        (; exact, bp, ranks, mps) = compare_boundary_mps(g)
        println("\n$name lattice, $(nvertices(g)) sites")
        println("method           ⟨Z⟩         ⟨ZZ⟩")
        @printf("exact   %12.7f %12.7f\n", exact...)
        @printf("BP      %12.7f %12.7f\n", bp...)
        for (rank, values) in zip(ranks, mps)
            @printf("MPS %3d %12.7f %12.7f\n", rank, values...)
        end
    end
end
