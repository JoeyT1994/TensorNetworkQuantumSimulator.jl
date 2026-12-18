# Boundary MPS helpers for checking graph formats
function is_line_graph(g::AbstractGraph)
    vs = collect(vertices(g))
    nvs = length(vs)
    length(vs) == 1 && return true
    !is_tree(g) && return false
    ds = sort([degree(g, v) for v in vs])
    ds != vcat([1, 1], [2 for d in 1:(nvs - 2)]) && return false
    return true
end

function is_ring_graph(g::AbstractGraph)
    isempty(edges(g)) && return false
    g_mod = rem_edge(g, first(edges(g)))
    return is_line_graph(g_mod)
end

collect_vertices(e::NamedEdge, g::NamedGraph) = collect_vertices([src(e), dst(e)], g)

collect_vertices(es::Vector{<:NamedEdge}, g::NamedGraph) = reduce(vcat, [collect_vertices(e, g) for e in es])

function collect_vertices(verts, g::NamedGraph)
    vt = vertextype(g)
    # Coordinate tuples are single vertices. On a heterogeneous graph only
    # a vector denotes a collection.
    single = vt === Any ? !(verts isa AbstractVector) : verts isa vt
    vs = vt[]
    for v in (single ? (verts,) : verts)
        v isa vt || throw(ArgumentError("Vertex $(repr(v)) does not match the graph's vertex type $vt."))
        has_vertex(g, v) || throw(ArgumentError("Vertex $(repr(v)) is not in the graph."))
        push!(vs, v)
    end
    allunique(vs) || throw(ArgumentError("Repeated vertex in collection"))
    return vs
end

# Use the graph's vertex order, since vertex labels need not be comparable.
function undirected_bond(g::NamedGraph{V}, u, v) where {V}
    return NamedGraphs.encoded_vertex(g, u) < NamedGraphs.encoded_vertex(g, v) ?
        NamedEdge{V}(u, v) : NamedEdge{V}(v, u)
end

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
