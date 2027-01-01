using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: noprime, scalar, setindex_preserve!
using Statistics: mean

# How far does an X operator spread in four periods of a kicked Ising circuit on a tree?
# For U† O U, apply the ZZ gates first. The row and column rotations have
# opposite angles because Rx and Rzz are symmetric matrices.
function scrambling_gates(g, s, θ, ϕ)
    gates = [
        op("Rzz", s[src(e)][1], s[dst(e)][1]; θ = -ϕ) *
        op("Rzz", s[src(e)][2], s[dst(e)][2]; θ = ϕ)
        for group in edge_coloring(g) for e in group
    ]
    for v in vertices(g)
        row, col = s[v]
        push!(gates, op("Rx", row; θ = -θ) * op("Rx", col; θ))
    end
    return gates
end

# A tree around site 1 where every site has three neighbours, except the leaves at the given depth.
function branching_tree(depth)
    bonds, leaves, n = Edge{Int}[], [1], 1
    for level in 1:depth
        next = Int[]
        for v in leaves, _ in 1:(level == 1 ? 3 : 2)
            n += 1
            push!(bonds, Edge(v, n))
            push!(next, n)
        end
        leaves = next
    end
    return Graph(1:n, bonds)
end

function scrambling(g = branching_tree(2), origin = 1; maxdim = 4, θ = π / 3, ϕ = π / 4)
    # Start with X at the origin and the identity everywhere else.
    # Each site has two physical indices, one for the row and one for the column.
    s = siteinds("S=1/2", g; inds_per_site = 2)
    O = identity_tensornetworkstate(ComplexF64, g, s)
    X = op("X", s[origin][1])
    setindex_preserve!(O, noprime(X * O[origin]), origin)
    initial = BeliefPropagationCache(O)

    gates = scrambling_gates(g, s, θ, ϕ)
    function evolve(cache)
        cache, _ = apply_gates(gates, cache; apply_kwargs = (; maxdim, cutoff = 1e-10))
        return cache
    end

    # Probe with X at each site. A signal of zero means O still commutes with X there.
    probes = [op("X", s[v][1]) * op("X", s[v][2]) for v in vertices(g)]
    distances = [length(shortest_path(g, origin, v)) for v in vertices(g)]
    function measure(cache)
        return map(vertices(g), probes) do v, probe
            F = real(scalar(rdm(cache, v) * probe))
            return (1 - F) / 2
        end
    end
    return (; initial, evolve, measure, g, origin, distances, θ, ϕ)
end

# Average over sites the same number of hops from the origin.
function shell_means(signal, distances)
    return [mean(signal[distances .== d]) for d in 0:maximum(distances)]
end

function show_scrambling(args...; steps = 4, kwargs...)
    model = scrambling(args...; kwargs...)
    cache = model.initial
    println("Distance from the origin in hops = ", collect(0:maximum(model.distances)))
    for period in 0:steps
        if period > 0
            cache = model.evolve(cache)
        end
        signal = model.measure(cache)
        profile = shell_means(signal, model.distances)
        println("Period $period   mean signal = ", round.(profile; digits = 5))
    end
end

# Try θ = 0 to see what happens without the single-spin rotations, or another graph, such as
# show_scrambling(grid((3, 3)), (2, 2)).
show_scrambling(θ = π / 3, ϕ = π / 4, maxdim = 4, steps = 4)
