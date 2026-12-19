# Store the neighbour reached by each colour, with zero for a free colour.
# A dictionary avoids a quadratic table on graphs with a high-degree hub.
color_neighbor(table::Matrix, c, v) = table[c, v]
color_neighbor(table::Dict, c, v) = get(table, (c, v), 0)

# Free a common colour on (u, v). With a free at u and b free at v, the
# alternating path from u starts with b. Swapping a and b frees b at u unless
# the path reaches v. That would require an even path, impossible on a bipartite graph.
function free_color!(table, u, v, k, path)
    for a in 1:k
        iszero(color_neighbor(table, a, u)) || continue
        for b in 1:k
            iszero(color_neighbor(table, b, v)) || continue
            empty!(path)
            w, c = u, b
            while !iszero(w) && w != v
                push!(path, w)
                w = color_neighbor(table, c, w)
                c = c == a ? b : a
            end
            w == v && continue
            for x in path
                table[a, x], table[b, x] = color_neighbor(table, b, x), color_neighbor(table, a, x)
            end
            return b
        end
    end
    return nothing
end

function try_edge_coloring!(table, g::NamedGraph{V}, endpoints, order, k) where {V}
    path = Int[]
    for i in order
        u, v = endpoints[i]
        c = findfirst(1:k) do j
            iszero(color_neighbor(table, j, u)) && iszero(color_neighbor(table, j, v))
        end
        isnothing(c) && (c = free_color!(table, u, v, k, path))
        isnothing(c) && return nothing
        table[c, u] = v
        table[c, v] = u
    end

    # Swaps may have changed earlier edges. Read the final colours in input order.
    groups = [sizehint!(NamedEdge{V}[], cld(length(endpoints), k)) for _ in 1:k]
    for (u, v) in endpoints
        c = findfirst(j -> color_neighbor(table, j, u) == v, 1:k)
        push!(groups[c], NamedEdge{V}(NamedGraphs.decoded_vertex(g, u), NamedGraphs.decoded_vertex(g, v)))
    end
    return groups
end

function color_bonds(g, endpoints, requested = nothing)
    degrees = zeros(Int, nv(g))
    for (u, v) in endpoints
        u == v && throw(ArgumentError("Cannot edge-color a graph with self-loops."))
        degrees[u] += 1
        degrees[v] += 1
    end
    Δ = maximum(degrees; init = 0)
    # A colour covers at most floor(n/2) edges, even on a complete graph.
    lower = max(Δ, cld(length(endpoints), max(1, nv(g) ÷ 2)))
    upper = Δ + 1
    if !isnothing(requested)
        requested >= lower || error("This graph is not $requested-edge colorable")
        lower = upper = requested
    end

    indices = eachindex(endpoints)
    for k in lower:upper
        for order in (indices, reverse(indices))
            table = k <= 64 ? zeros(Int, k, nv(g)) : Dict{Tuple{Int, Int}, Int}()
            groups = try_edge_coloring!(table, g, endpoints, order, k)
            isnothing(groups) || return groups
        end
    end

    # A failed swap does not prove impossibility. Fall back to the exact solver
    # on just the active bonds if local recolouring failed for the allowed sizes.
    if length(endpoints) != ne(g)
        active = NamedGraph(collect(vertices(g)))
        for (u, v) in endpoints
            add_edge!(active, NamedGraphs.decoded_vertex(g, u), NamedGraphs.decoded_vertex(g, v))
        end
        g = active
    end
    return SimpleGraphAlgorithms.edge_color(g, upper)
end

encoded_bonds(g) = [(src(e), dst(e)) for e in edges(NamedGraphs.encoded_graph(g))]
function encoded_bonds(g, bonds)
    return [(NamedGraphs.encoded_vertex(g, src(e)), NamedGraphs.encoded_vertex(g, dst(e))) for e in bonds]
end

"""
    edge_color(g)
    edge_color(g, k)

Group the edges of `g` into layers of disjoint bonds. With no `k`, try the
maximum degree Δ first and allow Δ + 1 layers if necessary. Bipartite graphs
always use Δ layers. For other graphs the automatic result can be nonminimal.

Pass `k` to request exactly `k` groups (some may be empty). If local colour
swaps cannot find a solution, the exact solver finds one or reports failure.
"""
edge_color(g::NamedGraph) = color_bonds(g, encoded_bonds(g))
edge_color(g::NamedGraph, k::Integer) = color_bonds(g, encoded_bonds(g), Int(k))
edge_color(g, k) = SimpleGraphAlgorithms.edge_color(g, k)
