using TensorNetworkQuantumSimulator
using Statistics

function main()
    #Define the lattice
    g = heavy_hexagonal_lattice(5, 5)

    #Define an edge coloring
    ec = edge_coloring(g, 3)

    #Define the gate parametrs
    J = pi / 4
    θh = 0.4

    #Now the circuit
    Rx_layer = [("Rx", [v], θh) for v in collect(vertices(g))]
    Rzz_layer = []
    for edge_group in ec
        append!(Rzz_layer, ("Rzz", pair, 2 * J) for pair in edge_group)
    end
    layer = vcat(Rx_layer, Rzz_layer)

    #Depth of the circuit and apply parameters
    no_trotter_steps = 20
    χ = 8
    apply_kwargs = (; cutoff = 1.0e-12, maxdim = χ, normalize_tensors = true)

    #Initial state
    ψ = tensornetworkstate(ComplexF32, v -> "↑", g, "S=1/2")

    #Wrap in BP cache for the environment messages
    ψ_bpc = BeliefPropagationCache(ψ)

    #Do the evolution
    approx_fidelity = 1.0
    for i in 1:no_trotter_steps
        println("Applying gates for Trotter Step $(i)")
        ψ_bpc, errs = apply_gates(layer, ψ_bpc; apply_kwargs)
        approx_layer_fidelity = prod(1.0 .- errs)
        println("Approximate layer fidelity is $(approx_layer_fidelity)")
        approx_fidelity *= approx_layer_fidelity
    end

    println("Approximate circuit fidelity is $(approx_fidelity)")
    ntwo_site_gates = length(edges(g)) * no_trotter_steps
    println("Geometric mean approximate fidelity per two-site gate is $(approx_fidelity^(1 / ntwo_site_gates))")

    central_site = (11, 5)

    #Use BP to get an observable, as we have the BP cache with messages already in it. We can use that.
    sz_bp = expect(ψ_bpc, [("Z", [central_site])])
    println("BP measured magnetisation on central site is $(only(sz_bp))")

    #Use boundary MPS to get same observab;e
    env_maxdim = 10
    ψ = network(ψ_bpc)
    sz_bmps = expect(ψ, [("Z", [central_site])]; alg = "boundarymps", env_maxdim)

    println("Boundary MPS measured magnetisation on central site with MPS rank $(env_maxdim) MPSs is $(only(sz_bmps))")

    #Sample from q(x) and get p(x) / q(x) for each sample too
    nsamples = 50
    bitstrings = sample_directly_certified(ψ, nsamples; alg = "boundarymps", norm_env_maxdim = env_maxdim)

    st_dev = Statistics.std(first.(bitstrings))
    println("Standard deviation of p(x) / q(x) is $(st_dev)")

    #Measure observable with sample approach (use importance sampling to correct)
    sampled_sz = sum([first(b) * (-2 * last(b)[central_site] + 1) for b in bitstrings]) / Statistics.sum(first.(bitstrings))
    return println("Importance sampled value for magnetisation is $(sampled_sz)")

end

main()
