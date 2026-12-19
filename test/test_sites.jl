@eval module $(gensym())
using Test
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: SITE_TYPES, SITE_TAGS, site_tag
using TensorNetworkQuantumSimulator.TensorInterface: apply, array, new_index

const g = named_path_graph(2)
@testset "Sites with the same dimension" begin
    register_site!("Atom"; dimension = Int32(2), aliases = ("Emitter",))
    try
        register_state!("ground", [1, 0]; sitetype = "Atom")
        register_op!("N", [1 0; 0 0]; sitetype = "Atom")
        atom = only(siteinds("emitter", g)[1])
        boson = only(siteinds("Boson", g; nmax = 1)[1])
        qubit = only(siteinds("Qubit", g)[1])
        @test apply(op("N", atom), state("ground", atom)) == state("ground", atom)
        @test iszero(array(apply(op("N", boson), state("0", boson))))
        @test_throws ArgumentError op("X", boson)
        @test_throws ArgumentError op("CNOT", qubit, atom)
        @test_throws ArgumentError siteinds("Atom", g, 3)
        # Identity exists on every site. These errors must come from the tags.
        @test_throws ArgumentError op("I", new_index(3; tags = "Emitter"))
        @test_throws ArgumentError op("I", new_index(2; tags = "Atom,Qubit"))
    finally
        delete!(SITE_TYPES, "atom")
        delete!(SITE_TYPES, "emitter")
        delete!(SITE_TAGS, site_tag("Atom"))
    end
    @test array(state("0", only(siteinds("Qubit", g, 3)[1]))) == [0, 1, 0]
end

@testset "Boson occupation numbers" begin
    s = siteinds("Boson", g; nmax = 2)
    i = only(s[1])
    @test apply(op("A", i), state("2", i)) ≈ sqrt(2) * state("1", i)
    @test iszero(array(apply(op("Adag", i), state("2", i))))
    @test_throws ArgumentError state("3", i)
    @test_throws ArgumentError siteinds("Boson", g; nmax = -1)
    s[2] = siteinds("S=1", g)[2]  # "0" is the vacuum on site 1 and Sz = 0 on site 2.
    ψ = tensornetworkstate(v -> "0", g, s)
    ϕ, _ = apply_gates([op("Adag", i)], ψ)
    @test expect(ϕ, ("N", 1); alg = "bp") ≈ 1
    @test expect(ϕ, ("Sz", 2); alg = "exact") ≈ 0
end

@testset "Integer and half-integer spins" begin
    for S in (3//2, 2)
        i = only(siteinds("Spin", g; S)[1])
        x, y, z = (array(op(name, i)) for name in ("Sx", "Sy", "Sz"))
        @test x * y - y * x ≈ im * z
        @test x^2 + y^2 + z^2 ≈ array(op("S²", i))
        @test apply(op("Sz", i), state("Up", i)) ≈ S * state("Up", i)
    end
    i = only(siteinds("Spin", g; S = 3//2)[1])
    @test apply(op("S+", i), state("-1/2", i)) ≈ 2 * state("1/2", i)
    @test_throws ArgumentError siteinds("Spin", g; S = 1.2)
end
end
