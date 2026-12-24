@eval module $(gensym())
using Random
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator.TensorInterface: dim
using Test: @testset, @test
const TNQS = TensorNetworkQuantumSimulator

# The batched paths are the default on CUDA only; `batched = true` runs them on the CPU.

function trotter_layers(g, n)
    circuit = []
    for _ in 1:n
        append!(circuit, ("Rx", [v], 0.4) for v in vertices(g))
        for colour in edge_coloring(g)
            append!(circuit, ("Rzz", [src(e), dst(e)], 0.3) for e in colour)
        end
    end
    return circuit
end

@testset "Batched gate layers match gates in turn" begin
    Random.seed!(1)
    tight = (; maxiter = 200, tolerance = 1.0e-15)
    for g in (grid((3, 3)), hexagonal_lattice(2, 2), triangular_lattice(3, 3), chain(5))
        ψ0 = tensornetworkstate(ComplexF64, v -> "↑", g)
        circuit = trotter_layers(g, 3)
        obs = vcat([("Z", [v]) for v in vertices(g)], [("XX", [src(e), dst(e)]) for e in edges(g)])
        # the bond dimensions differ across the lattice while it saturates
        for apply_kwargs in ((; maxdim = 4, cutoff = 1.0e-12), (; maxdim = 3), (; cutoff = 1.0e-6, normalize_tensors = false))
            for update_cache in (true, false)
                kwargs = (; apply_kwargs, update_cache, cache_update_kwargs = tight)
                a, errs_a = apply_gates(circuit, BeliefPropagationCache(ψ0); kwargs..., batched = false)
                b, errs_b = apply_gates(circuit, BeliefPropagationCache(ψ0); kwargs..., batched = true)
                @test maxvirtualdim(a) == maxvirtualdim(b)
                @test errs_a ≈ errs_b atol = 1.0e-8
                a, b = update(a; tight..., batched = false), update(b; tight..., batched = false)
                @test expect(a, obs) ≈ expect(b, obs) atol = 1.0e-6
            end
        end
    end

    # real states with real gates, and single precision
    g = grid((3, 3))
    for (T, gate) in ((Float64, "CX"), (ComplexF32, "Rzz"))
        ψ0 = random_tensornetworkstate(T, g; bond_dimension = 2)
        circuit = [gate == "CX" ? (gate, [src(e), dst(e)]) : (gate, [src(e), dst(e)], 0.3) for colour in edge_coloring(g) for e in colour]
        a, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4), batched = false)
        b, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4), batched = true)
        @test scalartype(b) == T
        obs = [("Z", [v]) for v in vertices(g)]
        @test expect(a, obs; alg = "bp") ≈ expect(b, obs; alg = "bp") atol = (T == Float64 ? 1.0e-6 : 1.0e-3)
    end
end

@testset "Batched belief propagation" begin
    Random.seed!(2)
    tight = (; maxiter = 300, tolerance = 1.0e-15)
    for g in (grid((4, 4)), hexagonal_lattice(2, 2), triangular_lattice(3, 3), comb_tree((3, 3)))
        for T in (Float64, ComplexF64)
            ψ = random_tensornetworkstate(T, g; bond_dimension = 3)
            sequential = update(BeliefPropagationCache(ψ); tight..., batched = false)
            batched = update(BeliefPropagationCache(ψ); tight..., batched = true)
            @test length(keys(messages(batched))) == 2 * length(edges(g))
            @test freenergy(batched) ≈ freenergy(sequential)
            obs = [("Z", [v]) for v in vertices(g)]
            @test expect(batched, obs) ≈ expect(sequential, obs) atol = 1.0e-6
            # a converged cache is a fixed point of a batched sweep, read back from its messages
            again = update(sequential; maxiter = 1, batched = true)
            @test expect(again, obs) ≈ expect(sequential, obs) atol = 1.0e-6
        end
    end

    # bonds of different dimensions
    g = grid((3, 3))
    ψ = tensornetworkstate(ComplexF64, v -> "↑", g)
    ψ, _ = apply_gates(trotter_layers(g, 1), ψ; apply_kwargs = (; maxdim = 4))
    ψ, _ = apply_gates([("Rxx", [(1, 1), (1, 2)], 0.7), ("Ryy", [(1, 1), (1, 2)], 0.2)], ψ; apply_kwargs = (; maxdim = 4))
    dims = unique(dim(only(virtualinds(ψ, e))) for e in edges(g))
    @test length(dims) > 1
    obs = [("X", [v]) for v in vertices(g)]
    @test expect(update(BeliefPropagationCache(ψ); tight..., batched = true), obs) ≈
        expect(update(BeliefPropagationCache(ψ); tight..., batched = false), obs) atol = 1.0e-6

    # a tree keeps its exact sequential sweep even when batching is asked for
    ψ_tree = random_tensornetworkstate(ComplexF64, comb_tree((3, 3)); bond_dimension = 2)
    @test partitionfunction(update(BeliefPropagationCache(ψ_tree); batched = true)) ≈ norm_sqr(ψ_tree; alg = "exact")

    # the CPU default is the sequential sweep
    alg = TNQS.set_default_kwargs(TNQS.Algorithm("bp"), BeliefPropagationCache(ψ))
    @test !TNQS.use_batched_bp(alg, BeliefPropagationCache(ψ))
end

end
