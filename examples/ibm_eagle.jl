using TensorNetworkQuantumSimulator
using Printf: @printf

# Angles in radians in the released data for Kim et al., Nature 618, Fig. 4b.
const EAGLE_ANGLES = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0, 1.5707]

# Keep IBM's qubit labels, including zero. The bridge qubits join adjacent rows.
function eagle_graph()
    rows = [0:13, 18:32, 37:51, 56:70, 75:89, 94:108, 113:126]
    # (bridge qubit, qubit in the row above, qubit in the row below)
    bridges = [
        (14, 0, 18), (15, 4, 22), (16, 8, 26), (17, 12, 30),
        (33, 20, 39), (34, 24, 43), (35, 28, 47), (36, 32, 51),
        (52, 37, 56), (53, 41, 60), (54, 45, 64), (55, 49, 68),
        (71, 58, 77), (72, 62, 81), (73, 66, 85), (74, 70, 89),
        (90, 75, 94), (91, 79, 98), (92, 83, 102), (93, 87, 106),
        (109, 96, 114), (110, 100, 118), (111, 104, 122), (112, 108, 126),
    ]
    g = Graph(collect(0:126))
    for row in rows, q in row[1:(end - 1)]
        add_edge!(g, q, q + 1)
    end
    for (b, above, below) in bridges
        add_edge!(g, above, b)
        add_edge!(g, b, below)
    end
    return g
end

function eagle_layer(g, θh)
    layer = [("Rx", [q], θh) for q in vertices(g)]
    for group in edge_coloring(g, 3)
        append!(layer, ("Rzz", [src(e), dst(e)], -π / 2) for e in group)
    end
    return layer
end

# One fresh product state per angle. The graph and the gate list stay fixed
# throughout the 20 steps at that angle.
function eagle_ising(; θh = 0.7, maxdim = 8)
    g = eagle_graph()
    ψ = tensornetworkstate(ComplexF64, q -> "↑", g, "S=1/2")
    layer = eagle_layer(g, θh)
    evolve(cache) = first(apply_gates(layer, cache; apply_kwargs = (; maxdim, cutoff = 1e-12)))
    measure(cache) = real(expect(cache, ("Z", 62)))
    return (; initial = BeliefPropagationCache(ψ), evolve, measure, g, θh)
end

function eagle_z62(θh; maxdim = 8, steps = 20)
    model = eagle_ising(; θh, maxdim)
    cache = model.initial
    for _ in 1:steps
        cache = model.evolve(cache)
    end
    return model.measure(cache)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) <= 2 || error("Usage: julia --project=. examples/ibm_eagle.jl [8,16,32,64] [plot.svg]")
    dims = isempty(ARGS) ? [8] : parse.(Int, split(first(ARGS), ','))
    all(>(0), dims) || error("Bond dimensions must be positive")
    length(ARGS) == 2 && length(dims) > 4 && error("Choose up to four bond dimensions for the plot")

    curves = map(dims) do maxdim
        println("20 steps on IBM Eagle, maxdim = $maxdim")
        println("θh (rad)      ⟨Z₆₂⟩")
        z62 = map(EAGLE_ANGLES) do θh
            z = eagle_z62(θh; maxdim)
            @printf("%8.4f   %10.6f\n", θh, z)
            return z
        end
        return "χ = $maxdim" => z62
    end
    if length(ARGS) == 2
        include(joinpath(@__DIR__, "..", "docs", "eagle_plot.jl"))
        fig = eagle_plot(EAGLE_ANGLES, curves)
        open(ARGS[2], "w") do io
            show(io, MIME"text/html"(), fig)
        end
    end
end
