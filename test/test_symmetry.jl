@eval module $(gensym())
using LinearAlgebra
using Random
using Test
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TENSOR_BACKEND, TensorInterface as TI, CTMRGCache, default_message, full_update, gate_list,
    has_symmetry, incoming_messages, setmessage!, total_charge

# States in U(1) blocks against the same calculation without the symmetry. The angles are random, so
# that no two singular values at a truncation are equal.
if TENSOR_BACKEND != "native"
    @testset "Symmetry needs the native backend" begin
        @test_throws ArgumentError siteinds("S=1/2", grid((2, 2)); symmetry = "U1")
    end
else
    function brickwork(rng, g, layers)
        circuit = []
        for _ in 1:layers
            append!(circuit, [("Rz", v, randn(rng)) for v in vertices(g)])
            for es in edge_coloring(g), e in es
                push!(circuit, (rand(rng, ["Rxxyyzz", "Rxxyy", "Rzz", "CPHASE"]), e, 0.4 + 0.3 * randn(rng)))
            end
        end
        return circuit
    end

    @testset "U(1) symmetry" begin
        rng = Random.MersenneTwister(3)
        g = grid((3, 3))
        s = siteinds("S=1/2", g; symmetry = "U1")
        # six up, three down, so a total charge of 3
        ψ0 = tensornetworkstate(ComplexF64, v -> v[1] == v[2] ? "↓" : "↑", g, s)
        @test has_symmetry(ψ0) && total_charge(ψ0) == 3
        @test norm_sqr(ψ0; alg = "exact") ≈ 1
        circuit = brickwork(rng, g, 3)
        observables = [
            ("Z", (2, 2)), ("X", (1, 2)), (["Z", "Z"], [(1, 1), (1, 2)]), (["X", "X"], [(2, 2), (2, 3)]),
            (["Y", "X"], [(2, 2), (3, 2)]), (["X", "Z", "X"], [(1, 1), (2, 1), (3, 1)]),
            (["X", "X", "Y", "Y"], [(1, 1), (1, 2), (2, 2), (2, 1)]), (["X", "Z"], [(1, 1), (1, 2)]),
        ]

        @testset "Gates, maxdim = $maxdim" for maxdim in (4, 6)
            apply_kwargs = (; maxdim, cutoff = 1.0e-14)
            ψ, errors = apply_gates(circuit, ψ0; apply_kwargs)
            ϕ0 = drop_symmetry(ψ0)
            @test !has_symmetry(ϕ0) && inner(ϕ0, ϕ0; alg = "exact") ≈ 1
            ϕ, ϕ_errors = apply_gates(circuit, ϕ0; apply_kwargs)
            @test errors ≈ ϕ_errors atol = 1.0e-9
            @test maximum(errors) > 1.0e-6
            @test has_symmetry(ψ) && total_charge(ψ) == 3
            @test maxvirtualdim(ψ) == maxvirtualdim(ϕ) == maxdim

            for alg in ("exact", "bp")
                @test norm_sqr(ψ; alg) ≈ norm_sqr(ϕ; alg)
                @test expect(ψ, observables; alg) ≈ expect(ϕ, observables; alg)
                for vs in ([(2, 2)], [(1, 1), (1, 2)])
                    ρ, σ = rdm(ψ, vs; alg), rdm(ϕ, vs; alg)
                    @test TI.array(ρ, TI.inds(ρ)...) ≈ TI.array(σ, TI.ungraded.(TI.inds(ρ))...)
                end
            end
            @test expect(ψ, ("X", (1, 1)); alg = "exact") == 0
            @test abs(inner(drop_symmetry(ψ), ϕ; alg = "exact")) ≈ norm_sqr(ϕ; alg = "exact")

            for alg in ("bp", "loopcorrections")
                kwargs = alg == "bp" ? (;) : (; max_configuration_size = 4)
                @test norm_sqr(ψ; alg, kwargs...) ≈ norm_sqr(ϕ; alg, kwargs...)
            end
            e = first(edges(g))
            @test renyi_entropy(ψ, e; alg = "bp", α = 1) ≈ renyi_entropy(ϕ, e; alg = "bp", α = 1)
            @test expect(normalize(ψ; alg = "bp"), ("Z", (2, 2)); alg = "exact") ≈ expect(ϕ, ("Z", (2, 2)); alg = "exact")

            # gauging leaves the state alone, and truncation agrees
            χ = symmetric_gauge(ψ)
            @test inner(χ, ψ; alg = "exact")^2 ≈ norm_sqr(ψ; alg = "exact") * norm_sqr(χ; alg = "exact")
            ψt, ϕt = truncate(ψ; alg = "bp", maxdim = 3), truncate(ϕ; alg = "bp", maxdim = 3)
            @test maxvirtualdim(ψt) == 3
            @test expect(ψt, observables; alg = "exact") ≈ expect(ϕt, observables; alg = "exact")
        end

        @testset "Sums and overlaps" begin
            ψ, _ = apply_gates(circuit[1:15], ψ0; apply_kwargs = (; maxdim = 3))
            χ, _ = apply_gates(circuit[16:30], ψ0; apply_kwargs = (; maxdim = 3))
            total = ψ + χ
            @test has_symmetry(total) && maxvirtualdim(total) > max(maxvirtualdim(ψ), maxvirtualdim(χ))
            terms = [inner(a, b; alg = "exact") for a in (ψ, χ), b in (ψ, χ)]
            @test norm_sqr(total; alg = "exact") ≈ sum(terms)
            # Without the symmetry the first messages can pair states of different charge, so BP starts
            # from those of the symmetric network.
            form, twin = BilinearForm(ψ, χ), BilinearForm(drop_symmetry(ψ), drop_symmetry(χ))
            cache = BeliefPropagationCache(twin)
            for e in edges(g), d in (e, reverse(e))
                setmessage!(cache, d, TI.ungraded(default_message(form, d)))
            end
            @test inner(ψ, χ; alg = "bp") ≈ partitionfunction(update(cache; maxiter = 40, tolerance = 1.0e-10)) rtol = 1.0e-5
            tree = comb_tree((3, 2))
            st = siteinds("S=1/2", tree; symmetry = "U1")
            up_down = tensornetworkstate(ComplexF64, v -> isodd(sum(v)) ? "↓" : "↑", tree, st)
            a, b = [first(apply_gates(brickwork(rng, tree, 2), up_down; apply_kwargs = (; maxdim = 4))) for _ in 1:2]
            @test inner(a, b; alg = "bp") ≈ inner(a, b; alg = "exact")
            other = tensornetworkstate(ComplexF64, v -> "↑", g, s)
            @test inner(ψ, other; alg = "exact") == 0
        end

        @testset "Imaginary time" for model in ("Heisenberg", "XXZ")
            H = model == "XXZ" ? Hamiltonian("XXZ", g; J = 1, Δ = 0.3) : Hamiltonian("Heisenberg", g)
            ψ, ϕ = ψ0, drop_symmetry(ψ0)
            ψ, _ = apply_gates(trotter_gates(H, siteinds(ψ), -0.1), ψ; apply_kwargs = (; maxdim = 4))
            ϕ, _ = apply_gates(trotter_gates(H, siteinds(ϕ), -0.1), ϕ; apply_kwargs = (; maxdim = 4))
            @test expect(ψ, H; alg = "bp") ≈ expect(ϕ, H; alg = "bp")
        end

        @testset "Bosons" begin
            h = hexagonal_lattice(1, 1)
            sb = siteinds("Boson", h; nmax = 2, symmetry = "U1")
            H = Hamiltonian("BoseHubbard", h; J = 1, U = 0.7)
            vs = collect(vertices(h))
            ψ = tensornetworkstate(ComplexF64, v -> string(mod(findfirst(==(v), vs), 3)), h, sb)
            N = sum(mod(k, 3) for k in eachindex(vs))
            @test total_charge(ψ) == N
            ϕ = drop_symmetry(ψ)
            for _ in 1:2
                ψ, _ = apply_gates(trotter_gates(H, siteinds(ψ), -0.1im), ψ; apply_kwargs = (; maxdim = 8, cutoff = 1.0e-13))
                ϕ, _ = apply_gates(trotter_gates(H, siteinds(ϕ), -0.1im), ϕ; apply_kwargs = (; maxdim = 8, cutoff = 1.0e-13))
            end
            @test expect(ψ, H; alg = "exact") ≈ expect(ϕ, H; alg = "exact")
            @test sum(expect(ψ, [("N", v) for v in vs]; alg = "exact")) ≈ N
        end

        @testset "Site types" begin
            path = grid((3, 1))
            for (name, kwargs, q) in (("S=1", (;), 2), ("Spin", (; S = 3 // 2), 3), ("Boson", (; nmax = 3), 0))
                sp = siteinds(name, path; symmetry = "U1", kwargs...)
                @test first(TI.charges(only(sp[(1, 1)]))) == q
                ψ = zerostate(ComplexF64, path, sp)
                @test total_charge(ψ) == 3q && norm_sqr(ψ; alg = "bp") ≈ 1
            end
            register_site!("TestLevels"; dimension = 3)
            @test_throws ArgumentError siteinds("TestLevels", path; symmetry = "U1")
            register_site!("TestCharged"; dimension = 3, charges = d -> [0, 1, 0])
            @test TI.charges(only(siteinds("TestCharged", path; symmetry = "U1")[(1, 1)])) == [0, 1, 0]
        end

        @testset "Density matrices" begin
            sρ = siteinds("S=1/2", g; inds_per_site = 2, symmetry = "U1")
            ρ = TensorNetworkQuantumSimulator.identity_tensornetworkstate(ComplexF64, g, sρ)
            σ = drop_symmetry(ρ)
            evolve(ρ) = first(apply_gates([op("Rxxyyzz", (first(siteinds(ρ, v)) for v in (src(e), dst(e)))...; θ = -0.2im)
                for es in edge_coloring(g) for e in es], ρ; apply_kwargs = (; maxdim = 4)))
            @test norm_sqr(evolve(ρ); alg = "bp") ≈ norm_sqr(evolve(σ); alg = "bp")
        end

        @testset "Environments" begin
            ψ, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4))
            # boundary MPS measures along one row, and CTMRG on sites and edges
            measured = filter(o -> o[2] isa Tuple || allequal(first.(o[2])), observables)
            exact = expect(ψ, measured; alg = "exact")
            Z = norm_sqr(ψ; alg = "exact")
            for alg in ("boundarymps", "ctmrg")
                @test norm_sqr(ψ; alg, env_maxdim = 32) ≈ Z rtol = 1.0e-9
                @test expect(ψ, measured; alg, env_maxdim = 32) ≈ exact atol = 1.0e-9
                @test norm_sqr(ψ; alg, env_maxdim = 8) ≈ Z rtol = 1.0e-2
            end

            # Full update in the same environment starts from the same point without its gauge, which without
            # the symmetry also counts bond states that no charge allows. The sweeps can then end apart,
            # because without the symmetry they may break it for a better fidelity.
            ϕ, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4))
            cache = update(CTMRGCache(copy(ϕ), 32; projector = :svd))
            for (gate, vs) in gate_list([("Rxxyyzz", e, 0.6) for e in first(edge_coloring(g))], ϕ)
                u, v = vs
                envs = incoming_messages(cache, vs)
                _, _, d = full_update(gate, ϕ[u], ϕ[v], envs; maxdim = 4, gauge_fix = false)
                _, _, d0 = full_update(TI.ungraded(gate), TI.ungraded(ϕ[u]), TI.ungraded(ϕ[v]), TI.ungraded.(envs); maxdim = 4, gauge_fix = false)
                @test d.initial_fidelity ≈ d0.initial_fidelity atol = 1.0e-9
                @test d.initial_fidelity - 1.0e-12 <= d.fidelity <= d0.fidelity + 1.0e-6
                @test d.fidelity ≈ d0.fidelity atol = 1.0e-3
            end
            ψ, _ = apply_gates_full_update(circuit[1:21], ψ; maxdim = 4, env_maxdim = 32)
            @test has_symmetry(ψ) && maxvirtualdim(ψ) <= 4 && total_charge(ψ) == 3
        end

        @testset "Batched" begin
            tight = (; maxiter = 300, tolerance = 1.0e-15)
            ϕ, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4))
            a, b = (update(BeliefPropagationCache(ϕ); tight..., batched) for batched in (false, true))
            @test expect(a, observables) ≈ expect(b, observables) atol = 1.0e-10
            for kwargs in ((; maxdim = 5), (; maxdim = 6, cutoff = 1.0e-12))
                (a, ea), (b, eb) = (apply_gates(circuit, ϕ; apply_kwargs = kwargs, cache_update_kwargs = tight, batched) for batched in (false, true))
                @test ea ≈ eb atol = 1.0e-10
                @test has_symmetry(b) && total_charge(b) == 3 && maxvirtualdim(a) == maxvirtualdim(b)
                @test abs2(inner(a, b; alg = "exact")) ≈ norm_sqr(a; alg = "exact") * norm_sqr(b; alg = "exact")
            end
        end

        @testset "Sampling" begin
            ψ, _ = apply_gates(circuit, ψ0; apply_kwargs = (; maxdim = 4))
            for sampler in (sample_directly_certified, sample_certified)
                kwargs = sampler === sample_certified ? (; certification_env_maxdim = 32) : (;)
                samples, twins = map((ψ, drop_symmetry(ψ))) do φ
                    Random.seed!(1)
                    sampler(φ, 5; alg = "boundarymps", norm_env_maxdim = 32, projected_env_maxdim = 32, kwargs...)
                end
                @test [r.bitstring for r in samples] == [r.bitstring for r in twins]
                @test [r.poverq for r in samples] ≈ [r.poverq for r in twins]
                # without truncation p/q is the norm of the state sampled from, the same for every sample
                @test all(r -> r.poverq ≈ samples[1].poverq, samples)
                @test samples[1].poverq ≈ norm_sqr(TensorNetworkQuantumSimulator.gauge_and_scale(ψ); alg = "exact")
                @test all(r -> count(==(1), values(r.bitstring)) == 3, samples)
            end
            @test all(b -> count(==(1), values(b)) == 3, sample(ψ, 5; alg = "bp"))
        end

        @testset "What is not symmetric or not supported" begin
            @test_throws ArgumentError tensornetworkstate(v -> [1.0, 1.0], g, s)
            @test_throws ArgumentError apply_gates([("Rx", (1, 1), 0.1)], ψ0)
            @test_throws ArgumentError random_tensornetworkstate(g, s)
            @test_throws ArgumentError siteinds("S=1/2", g; symmetry = "SU2")
            @test_throws ArgumentError norm_sqr(ψ0; alg = "ctmrg", env_maxdim = 4, projector = :eig)
        end
    end
end
end
