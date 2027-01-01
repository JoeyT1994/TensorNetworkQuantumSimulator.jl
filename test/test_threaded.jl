# Independent work on the Julia threads, the default on the CPU if Julia has several threads and BLAS one.
# Run this with `julia -t 4` too.
module TestThreaded
using LinearAlgebra: BLAS, norm
using Random
using Test
using TensorNetworkQuantumSimulator
const TNQS = TensorNetworkQuantumSimulator

const TIGHT = (; maxiter = 300, tolerance = 1.0e-14)

function on_one_blas_thread(f)
    n = BLAS.get_num_threads()
    BLAS.set_num_threads(1)
    try
        return f()
    finally
        BLAS.set_num_threads(n)
    end
end

# `f()` on the Julia threads, and without them
with_and_without_threads(f) = on_one_blas_thread() do
    return f(), task_local_storage(f, :inside_independent_map, true)
end

same_messages(a, b) = all(e -> norm(message(a, e) - message(b, e)) < 1.0e-13, TNQS.directed_edges(a))

sites(g, symmetry) = isnothing(symmetry) ? siteinds("S=1/2", g) : siteinds("S=1/2", g; symmetry)
function evolved(g, symmetry; s = sites(g, symmetry), steps = 3, kwargs...)
    ψ = tensornetworkstate(ComplexF64, v -> isodd(hash(v)) ? "↑" : "↓", g, s)
    layer = Any[("Rz", [v], 0.3) for v in vertices(g)]
    append!(layer, ("Rxxyyzz", [src(e), dst(e)], 0.4) for es in edge_coloring(g, 4) for e in es)
    cache, errors = apply_gates(repeat(layer, steps), BeliefPropagationCache(ψ); apply_kwargs = (; maxdim = 4, cutoff = 1.0e-14), kwargs...)
    return cache, errors
end

@testset "Where threads are used" begin
    ψ = random_tensornetworkstate(Float64, grid((3, 3)); bond_dimension = 2)
    on_one_blas_thread() do
        @test TNQS.runs_on_threads(ψ) == (Threads.nthreads() > 1)
        @test TNQS.runs_on_threads(TNQS.QuadraticForm(ψ)) == (Threads.nthreads() > 1)
        @test TNQS.independent_map(x -> TNQS.runs_on_threads(ψ), ψ, 1:3) == fill(false, 3)
        BLAS.set_num_threads(2)
        @test !TNQS.runs_on_threads(ψ)
    end
end

@testset "Groups of independent messages" begin
    for g in (grid((3, 3)), named_hexagonal_lattice_graph(2, 2), grid((3, 3); periodic = true), named_comb_tree((3, 3)))
        cache = BeliefPropagationCache(random_tensornetworkstate(ComplexF64, g; bond_dimension = 2))
        es = TNQS.edge_sequence(cache)
        coloured = TNQS.coloured_edges(cache, es)
        @test issetequal(coloured, es) && allunique(coloured)
        @test length(TNQS.independent_groups(coloured)) == maximum(values(TNQS.vertex_colouring(g)))
        # an edge can come more than once
        for sequence in (es, coloured, [es; reverse(es)[1:4]; es])
            groups = TNQS.independent_groups(sequence)
            @test sort(reduce(vcat, groups); by = string) == sort(sequence; by = string)
            one_by_one, grouped = copy(cache), copy(cache)
            alg = TNQS.set_default_kwargs(TNQS.Algorithm("bp"), cache)
            for _ in 1:2
                a = TNQS.update_iteration!(alg, one_by_one, sequence; diff = true)
                b = on_one_blas_thread(() -> TNQS.update_iteration!(alg, grouped, sequence; diff = true, groups))
                @test a ≈ b atol = 1.0e-13
            end
            @test same_messages(one_by_one, grouped)
        end
    end
end

@testset "Same fixed point as the sequential sweep, symmetry $symmetry" for symmetry in (nothing, "U1")
    on_one_blas_thread() do
        g = grid((3, 3))
        obs = [("Z", v) for v in vertices(g)]
        a, errors_a = evolved(g, symmetry; cache_update_kwargs = TIGHT)
        b, errors_b = evolved(g, symmetry; cache_update_kwargs = TIGHT, batched = false)
        @test expect(a, obs) ≈ expect(b, obs) atol = 1.0e-6
        @test errors_a ≈ errors_b atol = 1.0e-6
    end
end

@testset "Same result with and without threads, symmetry $symmetry" for symmetry in (nothing, "U1")
    g = grid((4, 4))
    s = sites(g, symmetry)
    ψ, ϕ = (network(first(evolved(g, symmetry; s, steps))) for steps in (2, 1))
    obs = [[("Z", v) for v in vertices(g)]; ("ZZ", [(2, 2), (2, 3)]); ("ZZ", [(2, 1), (2, 2)], 0.0)]
    for cache in (BoundaryMPSCache(ψ, 6), CTMRGCache(ψ, 6), (isnothing(symmetry) ? (CTMRGCache(ψ, 6; projector = :eig),) : ())...)
        kwargs = cache isa CTMRGCache ? (; maxiter = 3, tolerance = nothing) : (;)
        a, b = with_and_without_threads(() -> update(cache; kwargs...))
        @test freenergy(a) ≈ freenergy(b) atol = 1.0e-10
        # the gauge of the messages is fixed too, unless an eigenvalue is degenerate
        x, y = with_and_without_threads(() -> expect(a, obs))
        @test x ≈ y atol = 1.0e-12
        @test x ≈ expect(b, obs) atol = 1.0e-10
    end
    for (alg, kwargs) in (("bp", (;)), ("loopcorrections", (; max_configuration_size = 4)))
        x, y = with_and_without_threads(() -> inner(ϕ, ψ; alg, cache_update_kwargs = TIGHT, kwargs...))
        @test x ≈ y atol = 1.0e-9 * abs(y)
    end
end

@testset "Samples do not depend on the threads" begin
    ψ = random_tensornetworkstate(ComplexF64, grid((3, 3)); bond_dimension = 2)
    for (f, kwargs) in (
            (sample, (; alg = "bp", cache_update_kwargs = TIGHT)),
            (sample, (; alg = "boundarymps", norm_env_maxdim = 8)),
            (sample_certified, (; alg = "boundarymps", norm_env_maxdim = 8, certification_env_maxdim = 8)),
        )
        a, b = with_and_without_threads(() -> (Random.seed!(5); f(ψ, 6; kwargs...)))
        bits(s) = f === sample ? s : getindex.(s, :bitstring)
        @test bits(a) == bits(b)
        f === sample || @test getindex.(a, :poverq) ≈ getindex.(b, :poverq)
        @test !allequal(bits(a))
    end
end

@testset "Disjoint gates at once" begin
    on_one_blas_thread() do
        g = grid((4, 4))
        cache, _ = evolved(g, nothing; steps = 2)
        ψ = network(cache)
        es = first(edge_coloring(g, 4))
        parsed = TNQS.toitensor([("Rzz", [src(e), dst(e)], 0.7) for e in es], g, siteinds(ψ))
        gates, supports = first.(parsed), last.(parsed)
        apply_kwargs = (; maxdim = 3)
        together, one_by_one = copy(cache), copy(cache)
        errors = TNQS.apply_disjoint_gates!(together, gates, supports; apply_kwargs)
        expected = [last(TNQS.apply_gate!(o, one_by_one; v⃗ = vs, apply_kwargs)) for (o, vs) in zip(gates, supports)]
        @test errors == expected
        obs = [("X", v) for v in vertices(g)]
        @test expect(together, obs) ≈ expect(one_by_one, obs) atol = 1.0e-12
        # a gate between vertices that share no edge is still an error
        @test_throws ErrorException apply_gates([("Rzz", [(1, 1), (3, 3)], 0.1)], cache)
    end
end
end
