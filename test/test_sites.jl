@eval module $(gensym())
using Test
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator.TensorInterface: apply, array, dim, new_index

@testset "Site types with equal dimensions" begin
    g = named_path_graph(2)
    register_site!("Atom"; dimension = 2, aliases = ("Emitter",))
    register_state!("ground", [1, 0]; sitetype = "Atom")
    register_op!("N", [1 0; 0 0]; sitetype = "Atom")

    atom = only(siteinds("emitter", g)[1])
    boson = only(siteinds("Boson", g; nmax = 1)[1])
    qubit = only(siteinds("qubit", g)[1])
    @test apply(op("N", atom), state("ground", atom)) == state("ground", atom)
    @test iszero(array(apply(op("N", boson), state("0", boson))))
    @test eltype(array(state("0", qubit))) == Float64
    @test apply(op("X", qubit), state("0", qubit)) ≈ state("1", qubit)
    @test_throws ArgumentError op("X", boson)
    @test_throws ArgumentError op("CNOT", qubit, atom)
    @test_throws ArgumentError state("ground", qubit)
    @test_throws ArgumentError register_site!("Qubit"; dimension = 4)

    # An explicit site tag must be consistent, including on manually built indices.
    @test_throws ArgumentError siteinds("Atom", g, 3)
    @test_throws ArgumentError op("Sz", new_index(3; tags = "Atom"))
    @test_throws ArgumentError state("Up", new_index(3; tags = "Emitter"))
    @test_throws ArgumentError op("X", new_index(2; tags = "Atom,Qubit"))
    @test array(state("ground", new_index(2; tags = "Site,Emitter"))) == [1, 0]

    # The dimension-only API still works with plain indices.
    register_op!("TestIdentity", [1 0; 0 1]; sitedim = 2)
    i = new_index(2)
    @test op("TestIdentity", i) ≈ op("I", i)
    @test op("TestIdentity", qubit) ≈ op("I", qubit)
    @test array(state("0", only(siteinds("Qubit", g, 3)[1]))) == [0, 1, 0]
    register_op!("Scaled", (; x) -> x * [1 0; 0 1])
    @test op("Scaled", qubit; x = 2) ≈ 2 * op("I", qubit)
    @test_throws ArgumentError op("Scaled", atom; x = 2)
end

@testset "Boson occupation cutoff" begin
    g = named_path_graph(2)
    s = siteinds("Boson", g; nmax = 2)
    i = only(s[1])
    j = only(siteinds("Boson", g; nmax = 5)[1])
    @test (dim(i), dim(j)) == (3, 6)
    @test array(state("0", i)) == [1, 0, 0]
    @test array(state("0", only(siteinds("S=1", g)[1]))) == [0, 1, 0]
    @test apply(op("A", i), state("2", i)) ≈ sqrt(2) * state("1", i)
    @test iszero(array(apply(op("Adag", i), state("2", i))))
    @test_throws ArgumentError state("3", i)
    @test_throws ArgumentError siteinds("Boson", g; nmax = -1)

    ψ = tensornetworkstate(v -> "2", g, "Boson"; nmax = 2)
    @test expect(ψ, ("N²", 1); alg = "exact") ≈ 4
    ϕ, _ = apply_gates([op("Adag", i)], zerostate(g, s))
    @test expect(ϕ, ("N", 1); alg = "bp") ≈ 1
    @test expect(ϕ, ("N", 2); alg = "exact") ≈ 0
end

@testset "Integer and half-integer spins" begin
    g = named_path_graph(2)
    for S in (3//2, 2)
        i = only(siteinds("Spin", g; S)[1])
        x, y, z = (array(op(name, i)) for name in ("Sx", "Sy", "Sz"))
        @test x * y - y * x ≈ im * z
        @test x^2 + y^2 + z^2 ≈ array(op("S²", i))
        @test apply(op("Sz", i), state("Up", i)) ≈ S * state("Up", i)
    end
    i = only(siteinds("Spin", g; S = 1.5)[1])
    @test apply(op("S+", i), state("-1/2", i)) ≈ 2 * state("1/2", i)
    @test_throws ArgumentError siteinds("Spin", g; S = 1.2)
end
end
