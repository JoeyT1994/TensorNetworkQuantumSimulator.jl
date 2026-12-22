@eval module $(gensym())
using LinearAlgebra
using Random
using Test
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TENSOR_BACKEND, TensorInterface as TI, total_charge

# Fermionic states against exact evolution with Jordan-Wigner matrices.
if TENSOR_BACKEND != "native"
    @testset "Fermions need the native backend" begin
        @test_throws ArgumentError siteinds("Fermion", grid((2, 2)))
    end
else
    include("fermion_utils.jl")

    cases = [
        ("Fermion", "fZ2", grid((3, 2)), true), ("Fermion", "fU1", grid((3, 2)), false), ("Electron", "fZ2", grid((2, 2)), true),
        ("Electron", "fU1", grid((2, 2)), false), ("Electron", "fU1xfU1", grid((2, 2)), false),
    ]

    @testset "Fermions" begin
        @testset "Evolution of $site with $symmetry, $(odd ? "odd" : "even") number" for (site, symmetry, g, pairing) in cases, odd in (false, true)
            ψ, x = evolved_state(Xoshiro(1), site, symmetry, g; odd, pairing, layers = site == "Fermion" ? 2 : 1)
            @test norm_sqr(ψ; alg = "exact") ≈ norm(x)^2
            symmetry == "fU1" && @test total_charge(ψ) == (odd ? 3 : 4)
            obs = correlators(site, g; pairing)
            @test maximum(abs, expect(ψ, obs; alg = "exact") - exact_values(site, g, x, obs)) < 1.0e-10
        end

        @testset "BP on a tree, $site with $symmetry" for (site, symmetry, _, pairing) in cases, odd in (false, true)
            g = site == "Fermion" ? comb_tree((3, 2)) : grid((4, 1))
            ψ, x = evolved_state(Xoshiro(2), site, symmetry, g; odd, pairing, layers = 2, cutoff = 1.0e-24)
            obs = correlators(site, g; pairing)
            exact = exact_values(site, g, x, obs)
            @test norm_sqr(ψ; alg = "bp") ≈ norm(x)^2
            @test maximum(abs, expect(ψ, obs; alg = "bp") - exact) < 1.0e-10
            χ = symmetric_gauge(ψ)
            @test abs(inner(χ, ψ; alg = "bp"))^2 ≈ norm_sqr(ψ; alg = "bp") * norm_sqr(χ; alg = "bp")

            # the density matrix and entropy of the last site, whose modes come last in the exact state
            v = last(collect(vertices(g)))
            m = length(g_modes(site))
            X = reshape(x, 2^m, :) / norm(x)
            ρ = rdm(ψ, v; alg = "bp")
            i = only(siteinds(ψ, v))
            @test TI.matrix(ρ, [i], [i'])[local_order(site), local_order(site)] ≈ X * X' atol = 1.0e-10
            e = first(edges(subgraph(g, [v; neighbors(g, v)])))
            length(neighbors(g, v)) == 1 && @test renyi_entropy(ψ, e; alg = "bp", α = 2) ≈ -log(sum(abs2, X * X')) atol = 1.0e-9

            # truncation loses at most the weight of the Schmidt values it discards
            D = maxvirtualdim(ψ)
            D > 2 || continue
            φ = truncate(ψ; alg = "bp", maxdim = D - 1)
            lost = 1 - abs(inner(φ, ψ; alg = "bp"))^2 / real(norm_sqr(φ; alg = "bp") * norm_sqr(ψ; alg = "bp"))
            @test maxvirtualdim(φ) == D - 1 && lost < 0.2
            if site == "Electron"
                schmidt = [svdvals(reshape(x, 4^k, :)) / norm(x) for k in 1:3]
                @test -1.0e-12 < lost <= sum(p -> sum(abs2, p[D:end]; init = 0.0), schmidt) + 1.0e-12
            end
        end

        @testset "Loop corrections on one loop, $site with $symmetry" for (site, symmetry, _, pairing) in cases
            ψ, x = evolved_state(Xoshiro(3), site, symmetry, grid((2, 2)); odd = true, pairing, layers = 1)
            @test norm_sqr(ψ; alg = "loopcorrections", max_configuration_size = 4) ≈ norm(x)^2 rtol = 1.0e-8
        end

        @testset "Environments, $site with $symmetry" for (site, symmetry, _, pairing) in cases
            g = site == "Fermion" ? grid((3, 3)) : grid((3, 2))
            ψ, _ = evolved_state(Xoshiro(5), site, symmetry, g; odd = true, pairing, layers = 1, maxdim = 4, exact = false)
            obs = correlators(site, g; pairing, vs = [(1, 1), (1, 2), (2, 2), (2, 1)])
            exact = expect(ψ, obs; alg = "exact")
            Z = norm_sqr(ψ; alg = "exact")
            for alg in ("boundarymps", "ctmrg")
                @test norm_sqr(ψ; alg, env_maxdim = 32) ≈ Z rtol = 1.0e-9
                # boundary MPS measures along one row, and CTMRG on sites and edges
                measured = findall(o -> allequal(first.(o[2])) && allunique(o[2]), obs)
                @test expect(ψ, obs[measured]; alg, env_maxdim = 32) ≈ exact[measured] atol = 1.0e-9
            end
        end

        @testset "Sampling, $site with $symmetry" for (site, symmetry, g, pairing) in cases
            ψ, x = evolved_state(Xoshiro(7), site, symmetry, g; odd = true, pairing, layers = 1)
            position = invperm(local_order(site))
            d = length(position)
            probability(b) = abs2(x[1 + foldl((a, v) -> a * d + position[b[v] + 1] - 1, collect(vertices(g)); init = 0)]) / norm(x)^2
            for r in sample_directly_certified(ψ, 10; alg = "boundarymps", norm_env_maxdim = 64, projected_env_maxdim = 64)
                @test r.poverq ≈ 1 atol = 1.0e-8
                @test exp(r.logq) ≈ probability(r.bitstring) atol = 1.0e-10
            end
            # with BP only on a tree: around a loop it can break even the parity
            tree = site == "Fermion" ? comb_tree((3, 2)) : grid((3, 1))
            ψ, _ = evolved_state(Xoshiro(7), site, symmetry, tree; odd = true, pairing, layers = 1)
            fermions(b) = sum(k -> site == "Fermion" ? k : (0, 1, 1, 2)[k + 1], values(b))
            @test all(b -> isodd(fermions(b)), sample(ψ, 20; alg = "bp"))
        end

        @testset "Full update, $model" for (site, model, symmetry, g, D, kwargs) in (
                ("Fermion", "SpinlessFermions", "fU1", grid((3, 3)), 3, (; V = 1.0)),
                ("Electron", "Hubbard", "fU1xfU1", grid((2, 3)), 4, (; U = 4.0)),
            )
            H = Hamiltonian(model, g; kwargs...)
            s = siteinds(site, g; symmetry)
            up, down = site == "Fermion" ? ("1", "0") : ("↑", "↓")
            ψ = tensornetworkstate(v -> isodd(sum(v)) ? up : down, g, s)
            for _ in 1:10
                ψ, _ = apply_gates(trotter_gates(H, s, -0.1), ψ; apply_kwargs = (; maxdim = D))
            end
            φ = ψ
            for _ in 1:4
                φ, _ = apply_gates_full_update(trotter_gates(H, s, -0.1), φ; maxdim = D, env_maxdim = 16)
            end
            @test maxvirtualdim(φ) <= D
            @test real(expect(φ, H; alg = "exact")) < real(expect(ψ, H; alg = "exact"))
        end

        @testset "Batched, $site with $symmetry" for (site, symmetry, model) in (
                ("Fermion", "fZ2", "SpinlessFermions"), ("Fermion", "fU1", "SpinlessFermions"), ("Electron", "fU1xfU1", "Hubbard"))
            g = grid((3, 3))
            tight = (; maxiter = 300, tolerance = 1.0e-15)
            ψ, _ = evolved_state(Xoshiro(3), site, symmetry, g; odd = true, pairing = symmetry == "fZ2", layers = 1, maxdim = 4, exact = false)
            obs = correlators(site, g; pairing = false, vs = [(1, 1), (1, 2)])
            a, b = (update(BeliefPropagationCache(ψ); tight..., batched) for batched in (false, true))
            @test maximum(abs, expect(a, obs) - expect(b, obs)) < 1.0e-8
            layers = trotter_gates(Hamiltonian(model, g), siteinds(ψ), -0.1im)
            (a, ea), (b, eb) = (apply_gates(layers, ψ; apply_kwargs = (; maxdim = 5), cache_update_kwargs = tight, batched) for batched in (false, true))
            @test ea ≈ eb atol = 1.0e-8
            @test abs2(inner(a, b; alg = "exact")) ≈ norm_sqr(a; alg = "exact") * norm_sqr(b; alg = "exact")
        end

        @testset "Hamiltonians and errors" begin
            g = grid((2, 2))
            for (site, model, kwargs) in (("Fermion", "SpinlessFermions", (; t = 0.8, V = 0.6, μ = 0.3)), ("Electron", "Hubbard", (; t = 0.8, U = 2.0, μ = 0.3)))
                ψ, x = evolved_state(Xoshiro(4), site, "fU1", g; odd = false, pairing = false, layers = 1)
                H = Hamiltonian(model, g; kwargs...)
                h = sum(c * exact_operator(site, g, names, vs) for (names, vs, c) in H.terms)
                @test expect(ψ, H; alg = "exact") ≈ dot(x, h, x) / norm(x)^2
                # imaginary time towards the ground state
                φ = ψ
                for _ in 1:30
                    φ, _ = apply_gates(trotter_gates(H, siteinds(φ), -0.1), φ; apply_kwargs = (; maxdim = 16, cutoff = 1.0e-12))
                end
                N = sum(exact_operator(site, g, ["N"], [v]) for v in vertices(g))
                n = real(dot(x, N, x) / norm(x)^2)
                sector = findall(k -> abs(N[k, k] - n) < 1.0e-8, axes(N, 1))
                E, E0 = real(expect(φ, H; alg = "exact")), eigmin(Hermitian(Matrix(h[sector, sector])))
                @test E0 <= E <= 0.97 * E0
            end
            s = siteinds("Fermion", g)
            @test TI.symmetry(only(s[(1, 1)])) == "fZ2"
            @test_throws ArgumentError op("C", only(s[(1, 1)]))
            @test_throws ArgumentError siteinds("Fermion", g; symmetry = "U1")
            @test_throws ArgumentError drop_symmetry(tensornetworkstate(v -> "1", g, s))
            @test inner(tensornetworkstate(v -> "1", g, s), tensornetworkstate(v -> v == (1, 1) ? "0" : "1", g, s); alg = "exact") == 0
        end
    end
end
end
