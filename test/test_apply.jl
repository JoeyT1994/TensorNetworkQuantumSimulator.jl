@eval module $(gensym())
using Random
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: GATES, has_operator, state, toitensor
using TensorNetworkQuantumSimulator.TensorInterface: apply, array
using Test: @testset, @test, @test_throws

@testset "Circuit gates are their registry operators" begin
    g = named_path_graph(2)
    s = siteinds("S=1/2", g)
    s1, s2 = only(s[1]), only(s[2])
    # the first site is the most significant: CNOT, controlled on s1, flips s2
    ψ = apply(op("CNOT", s1, s2), state("1", s1) * state("0", s2))
    @test array(ψ, s1, s2) ≈ array(state("1", s1) * state("1", s2), s1, s2)
    # parameters are forwarded unchanged
    for (name, spec) in GATES
        nsites = has_operator("Qubit", spec.opname, 1) ? 1 : 2
        params = (0.37, -0.81, 0.59, 0.23)[1:length(spec.paramkeys)]
        gate = isempty(params) ? (name, collect(1:nsites)) : (name, collect(1:nsites), length(params) == 1 ? only(params) : params)
        @test first(toitensor(gate, g, s)) ≈ op(spec.opname, [s1, s2][1:nsites]...; NamedTuple{spec.paramkeys}(params)...)
    end
end

@testset "Hamiltonian time step" begin
    g = named_path_graph(2)
    s = siteinds("Boson", g; nmax = 1)
    e = only(edges(g))
    H = Hamiltonian(g)
    H += ("N", 1, 2)
    H += (["Adag", "A"], e, -1)
    H += (["Adag", "A"], reverse(e), -1)

    ψ = tensornetworkstate(v -> v == 1 ? "1" : "0", g, s)
    ϕ = tensornetworkstate(v -> v == 1 ? "0" : "1", g, s)
    @test expect(ψ, H; alg = "exact") ≈ 2
    # In the one-particle sector hopping is -X, bracketed by two half steps of 2N₁.
    for z in (-0.2im, -0.2)
        gates = trotter_gates(H, s, z; order = 2)
        @test length(gates) == 3
        ψz, _ = apply_gates(gates, ψ; apply_kwargs = (; normalize_tensors = false))
        @test inner(ψ, ψz; alg = "exact") ≈ exp(2z) * cosh(z)
        @test inner(ϕ, ψz; alg = "exact") ≈ -exp(z) * sinh(z)
    end
end

@testset "Test Apply Circuit" begin

    #Custom circuit
    circuit = [("Rx", [(1, 1)], 0.5), ("Rx", [(2, 1)], 0.2), ("CPHASE", [(1, 1), (2, 1)], -0.3)]
    g = build_graph_from_circuit(circuit)
    ψ0 = tensornetworkstate(ComplexF32, v -> "↓", g)
    apply_kwargs = (; maxdim = 2, cutoff = 1.0e-10, normalize_tensors = false)
    ψ, _ = apply_circuit(circuit, ψ0; apply_kwargs, verbose = false)

    @test ψ isa TensorNetworkState
    @test scalartype(ψ) == scalartype(ψ0)
    @test maxvirtualdim(ψ) <= 2
    @test norm_sqr(ψ; alg = "exact") ≈ 1.0

    #Ising circuit on a square grid
    Random.seed!(123)
    g = named_grid((3, 3))

    s = siteinds("S=1", g)
    ψ0 = random_tensornetworkstate(ComplexF32, g; bond_dimension = 1)
    ψ0 = normalize(ψ0; alg = "bp")

    dt = 0.25

    hx = 1.0
    hz = 0.8
    J = 0.5

    #Build a layer of the circuit. Pauli rotations are tuples like `(pauli_string, [site_labels], parameter)`
    layer = []
    append!(layer, ("Rx", [v], 2 * hx * dt) for v in vertices(g))
    append!(layer, ("Rz", v, 2 * hz * dt) for v in vertices(g))

    #For two site gates do an edge coloring to Trotterise the circuit
    ec = edge_color(g, 4)
    for colored_edges in ec
        append!(layer, ("Rzz", pair, 2 * J * dt) for pair in colored_edges)
    end

    apply_kwargs = (cutoff = 1.0e-10, normalize_tensors = false)
    ψ, errs = apply_circuit(layer, ψ0; apply_kwargs, verbose = false)

    @test ψ isa TensorNetworkState
    @test scalartype(ψ) == scalartype(ψ0)
    @test maxvirtualdim(ψ) <= 2
    @test norm_sqr(ψ; alg = "exact") ≈ 1.0
end

@testset "Custom Gate Registration" begin
    # Define a custom op: a Z-axis rotation under a non-built-in name.
    # (Same matrix as the built-in "Rz", under a new name, so we can verify
    # the registered gate dispatches correctly.)
    register_op!("MyZRot", (; θ) -> exp(-im * (θ / 2) * [1 0; 0 -1]))

    # Register the dispatch info: name "MyZRot" takes a single keyword `θ`.
    register_gate!("MyZRot"; paramkeys = (:θ,))

    # Apply both the built-in Rz and our newly-registered MyZRot to identical
    # initial states. They should produce the same expectation values.
    g = named_grid((2, 2))
    apply_kwargs = (; maxdim = 2, cutoff = 1.0e-12, normalize_tensors = false)
    θ = 0.7
    v = (1, 1)

    ψ_rz = tensornetworkstate(ComplexF64, w -> "↓", g)
    ψ_my = tensornetworkstate(ComplexF64, w -> "↓", g)
    ψ_rz, _ = apply_gates([("Rx", [v], 0.4), ("Rz", [v], θ)], ψ_rz; apply_kwargs)
    ψ_my, _ = apply_gates([("Rx", [v], 0.4), ("MyZRot", [v], θ)], ψ_my; apply_kwargs)

    @test expect(ψ_rz, ("X", [v]); alg = "exact") ≈ expect(ψ_my, ("X", [v]); alg = "exact")
    @test expect(ψ_rz, ("Y", [v]); alg = "exact") ≈ expect(ψ_my, ("Y", [v]); alg = "exact")
    @test expect(ψ_rz, ("Z", [v]); alg = "exact") ≈ expect(ψ_my, ("Z", [v]); alg = "exact")

    # Aliases work too.
    register_alias!("myzrot", "MyZRot")
    ψ_alias = tensornetworkstate(ComplexF64, w -> "↓", g)
    ψ_alias, _ = apply_gates([("Rx", [v], 0.4), ("myzrot", [v], θ)], ψ_alias; apply_kwargs)
    @test expect(ψ_alias, ("X", [v]); alg = "exact") ≈ expect(ψ_my, ("X", [v]); alg = "exact")

    # register_alias! requires the canonical name to exist.
    @test_throws ArgumentError register_alias!("foo", "DoesNotExist")

    # unregister_gate! removes the gate and any aliases pointing at it.
    unregister_gate!("MyZRot")
    ψ_post = tensornetworkstate(ComplexF64, w -> "↓", g)
    @test_throws ArgumentError apply_gates([("MyZRot", [v], θ)], ψ_post; apply_kwargs)
    @test_throws ArgumentError apply_gates([("myzrot", [v], θ)], ψ_post; apply_kwargs)

    # Built-in gates are locked: register_gate! and unregister_gate! both refuse
    # to operate on names from the canonical registry. Users can only add new
    # gates / aliases, never overwrite the library's own.
    @test_throws ArgumentError register_gate!("Rxx"; paramkeys = (:θ,))
    @test_throws ArgumentError unregister_gate!("Rxx")
    # The built-in still works after the failed attempts.
    ψ_check = tensornetworkstate(ComplexF64, w -> "↓", g)
    ψ_check, _ = apply_gates([("Rxx", [v, (1, 2)], 0.3)], ψ_check; apply_kwargs)
    @test ψ_check isa TensorNetworkState
end

end
