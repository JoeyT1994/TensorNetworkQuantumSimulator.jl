"""
    heavy_hexagonal_lattice(nx::Int64, ny::Int64)

Create heavy-hexagonal lattice geometry with nx columns of heavy-hexes and ny rows
"""
function heavy_hexagonal_lattice(nx::Int64, ny::Int64)
    g = named_hexagonal_lattice_graph(nx, ny)
    # create some space for inserting the new vertices
    g = rename_vertices(v -> (2 * first(v) - 1, 2 * last(v) - 1), g)
    for e in edges(g)
        vsrc, vdst = src(e), dst(e)
        v_new = ((first(vsrc) + first(vdst)) / 2, (last(vsrc) + last(vdst)) / 2)
        g = add_vertex(g, v_new)
        g = rem_edge(g, e)
        g = add_edges(g, [NamedEdge(vsrc => v_new), NamedEdge(v_new => vdst)])
    end
    return g
end

"""
    lieb_lattice(nx::Int64, ny::Int64; periodic = false)

Create a Lieb lattice geometry with `nx` columns of decorated squares and `ny` rows.
"""
function lieb_lattice(nx::Int64, ny::Int64; periodic = false)
    @assert (!periodic && isodd(nx) && isodd(ny)) || (periodic && iseven(nx) && iseven(ny))
    return without_even_even(named_grid((nx, ny); periodic))
end

# g less every (even, even) vertex
without_even_even(g) = subgraph(g, filter(v -> !all(iseven, v), collect(vertices(g))))

"""
    kagome_lattice(nx::Int64, ny::Int64)

Create a kagome lattice geometry with `nx` columns and `ny` rows of three-site unit cells.
"""
function kagome_lattice(nx::Int64, ny::Int64)
    #a square grid with one diagonal per square (a triangular lattice), less every (even, even) vertex
    g = named_grid((2 * nx + 1, 2 * ny + 1))
    for i in 1:(2 * nx), j in 1:(2 * ny)
        g = add_edge(g, NamedEdge((i, j) => (i + 1, j + 1)))
    end
    return without_even_even(g)
end

"""
    penrose_tiling(ngenerations::Int64)

Create a Penrose rhombus (P3) tiling geometry, deflated `ngenerations` times, filling the decagon inscribed in the unit circle.
Vertex names are their (x, y) positions.
"""
function penrose_tiling(ngenerations::Int64)
    φ = (1 + sqrt(5)) / 2
    # Robinson triangles (kind, A, B, C): kind 0 halves a thin rhombus, kind 1 a thick one
    tris = Tuple{Int, ComplexF64, ComplexF64, ComplexF64}[]
    for i in 0:9
        b, c = cis((2i - 1) * π / 10), cis((2i + 1) * π / 10)
        iseven(i) && ((b, c) = (c, b))
        push!(tris, (0, 0.0im, b, c))
    end
    for _ in 1:ngenerations
        next = similar(tris, 0)
        for (kind, a, b, c) in tris
            if kind == 0
                p = a + (b - a) / φ
                push!(next, (0, c, p, b), (1, p, c, a))
            else
                q = b + (a - b) / φ
                r = b + (c - b) / φ
                push!(next, (1, r, c, a), (1, q, r, b), (0, r, q, a))
            end
        end
        tris = next
    end
    # the same point is reached along different deflation paths, so merge on a fine grid
    scale = 1.0e8
    seen = Dict{Tuple{Int, Int}, Tuple{Float64, Float64}}()
    function name(z)
        k = (round(Int, real(z) * scale), round(Int, imag(z) * scale))
        for di in -1:1, dj in -1:1
            haskey(seen, (k[1] + di, k[2] + dj)) && return seen[(k[1] + di, k[2] + dj)]
        end
        seen[k] = (round(real(z); digits = 8), round(imag(z); digits = 8))
        return seen[k]
    end
    # each triangle contributes its two legs C–A and A–B; the base B–C is the rhombus diagonal
    es = Set{Tuple{Tuple{Float64, Float64}, Tuple{Float64, Float64}}}()
    for (_, a, b, c) in tris
        na, nb, nc = name(a), name(b), name(c)
        push!(es, minmax(nc, na), minmax(na, nb))
    end
    g = NamedGraph(unique(Iterators.flatten(es)))
    for (u, v) in es
        g = add_edge(g, NamedEdge(u => v))
    end
    return g
end

#Given a circuit of two-site and 1-site gates, build the graph induced by the circuit
#Entries in the circuit should be Tuple(gate_str, Vector{<:Vertices gate acts on}, optional param)
function build_graph_from_circuit(circ::Vector; qubits = unique(Iterators.flatten(gate[2] for gate in circ)))
    g = NamedGraph(collect(qubits))
    for gate in circ
        vs = gate[2]
        if length(vs) == 2
            v1, v2 = first(vs), last(vs)
            !has_edge(g, NamedEdge(v1 => v2)) && add_edge!(g, NamedEdge(v1 => v2))
        end
    end
    return g
end

# Use the graph's vertex order, since vertex labels need not be comparable.
function undirected_bond(g::NamedGraph{V}, u, v) where {V}
    return NamedGraphs.encoded_vertex(g, u) < NamedGraphs.encoded_vertex(g, v) ?
        NamedEdge{V}(u, v) : NamedEdge{V}(v, u)
end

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

# A colouring of the whole graph can be reused for any subset of its bonds.
function checked_edge_groups(g::NamedGraph{V}, bonds, groups) where {V}
    active = Set(bonds)
    seen = Set{NamedEdge{V}}()
    result = Vector{NamedEdge{V}}[]
    for group in groups
        layer = NamedEdge{V}[]
        used = Set{V}()
        for edge in group
            u, v = src(edge), dst(edge)
            has_edge(g, u, v) || throw(ArgumentError("Unknown edge $edge."))
            e = undirected_bond(g, u, v)
            e in seen && throw(ArgumentError("Repeated edge $edge."))
            (u in used || v in used) && throw(ArgumentError("Edges within a group must be disjoint."))
            push!(seen, e)
            push!(used, u, v)
            e in active && push!(layer, e)
        end
        isempty(layer) || push!(result, layer)
    end
    issubset(active, seen) || throw(ArgumentError("The edge groups omit an active bond."))
    return result
end
