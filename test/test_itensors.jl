using Test
using ITensors: ITensors, ITensor, QN
using TensorNetworkQuantumSimulator
const TNQS = TensorNetworkQuantumSimulator

# Build with `backend`, then go back to the default for the other tests
function with_backend(f, backend)
    set_tensor_backend!(backend)
    return try
        f()
    finally
        set_tensor_backend!(:tnqstensors)
    end
end

all_itensors(tn) = all(v -> tn[v] isa ITensor, vertices(tn))

itensor_circuit(g; rxx = true) = vcat(
    [("Ry", [v], 0.3 + 0.1 * i) for (i, v) in enumerate(vertices(g))],
    rxx ? [("Rxx", [src(e), dst(e)], 0.7) for e in edges(g)] : [],
    [("CNOT", [src(e), dst(e)]) for e in edges(g)],
)

# A state evolved on a small grid, and values of it from every algorithm
function evolve_and_measure(T)
    g = grid((3, 3))
    v, e = (2, 2), first(edges(g))
    circuit = itensor_circuit(g; rxx = T <: Complex)
    ψ, _ = apply_gates(circuit, zerostate(T, g); apply_kwargs = (; maxdim = 4, cutoff = eps(real(T))))
    return ψ, [
        expect(ψ, ("Z", [v]); alg = "bp"),
        expect(ψ, ("XX", [src(e), dst(e)]); alg = "bp"),
        expect(ψ, ("Z", [v]); alg = "exact"),
        expect(ψ, ("Z", [v]); alg = "boundarymps", env_maxdim = 8),
        expect(ψ, ("Z", [v]); alg = "ctmrg", env_maxdim = 8),
        norm_sqr(ψ; alg = "bp"),
        norm_sqr(ψ; alg = "exact"),
        von_neumann_entanglement_entropy(ψ, e; alg = "bp"),
        inner(ψ, truncate(ψ; alg = "bp", maxdim = 2); alg = "exact"),
    ]
end

@testset "ITensors" begin
    @testset "Same results, $T" for T in (Float32, ComplexF64)
        ψ, native = with_backend(() -> evolve_and_measure(T), :tnqstensors)
        φ, itensor = with_backend(() -> evolve_and_measure(T), :itensor)
        @test ψ[(2, 2)] isa TNQS.Tensor
        @test all_itensors(φ) && scalartype(φ) == T && maxvirtualdim(φ) == maxvirtualdim(ψ)
        @test itensor ≈ native rtol = T == Float32 ? 1.0e-3 : 1.0e-8
    end

    @testset "The network decides" begin
        g = grid((2, 2))
        φ = with_backend(() -> zerostate(g), :itensor)
        ψ = zerostate(g)
        circuit = itensor_circuit(g)
        # φ stays a network of ITensors although new states are not
        φ, _ = apply_gates(circuit, φ; apply_kwargs = (; maxdim = 4))
        @test all_itensors(φ)
        @test ψ[(1, 1)] isa TNQS.Tensor
        s = siteinds(φ)
        @test all_itensors(random_tensornetworkstate(g, s; bond_dimension = 2))
        @test length(sample(φ, 3; alg = "boundarymps", projected_env_maxdim = 4, norm_env_maxdim = 4)) == 3

        # `ITensor` gates and assignments
        i = only(siteinds(φ, (1, 1)))
        x = ITensors.ITensor([0.0 1.0; 1.0 0.0], i', i)
        z = expect(φ, ("Z", [(1, 1)]); alg = "bp")
        χ, _ = apply_gates([x], φ)
        @test expect(χ, ("Z", [(1, 1)]); alg = "bp") ≈ -z
    end

    @testset "Unsupported" begin
        g = grid((2, 2))
        φ, ψ = with_backend(() -> zerostate(g), :itensor), zerostate(g)
        @test_throws "Cannot mix" inner(φ, ψ; alg = "exact")
        @test_throws "Cannot mix" (φ[(1, 1)] = ψ[(1, 1)])
        @test_throws "Cannot mix" (ψ[(1, 1)] = φ[(1, 1)])
        @test_throws ArgumentError apply_gates([TNQS.Tensor(φ[(1, 1)])], φ)
        @test_throws ArgumentError apply_gates(itensor_circuit(g), φ; batched = true)
        with_backend(:itensor) do
            @test_throws "not supported with ITensors" siteinds("Fermion", g)
            @test_throws "not supported with ITensors" siteinds("S=1/2", g; symmetry = "U1")
        end
        i = ITensors.Index(QN(0) => 1, QN(1) => 1)
        @test_throws "not supported with ITensors" TNQS.TensorInterface.inds(ITensors.random_itensor(QN(0), i, ITensors.dag(i)'))
        @test_throws "Unknown tensor backend" set_tensor_backend!(:other)
    end
end
