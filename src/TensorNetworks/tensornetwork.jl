using Dictionaries: Dictionary
using Adapt

#TODO: Make this show() nicely.
struct TensorNetwork{V, T} <: AbstractTensorNetwork{V}
    tensors::Dictionary{V, T}
    graph::Graph{V}
    function TensorNetwork(tensors::Dictionary{V, T}, graph::Graph{V}) where {V, T}
        index_type(T)   # throws unless T is a tensor type
        return new{V, T}(tensors, graph)
    end
end

graph(tn::TensorNetwork) = tn.graph
tensors(tn::TensorNetwork) = tn.tensors

Base.getindex(tn::TensorNetwork, v) = getindex(tensors(tn), v)

function TensorNetwork(tensors::Dictionary)
    g = Graph(keys(tensors))
    vs = collect(vertices(g))
    for (i, v) in enumerate(vs)
        for vp in vs[(i + 1):length(vs)]
            if !isempty(commoninds(tensors[v], tensors[vp]))
                add_edge!(g, Edge(v => vp))
            end
        end
    end
    return TensorNetwork(tensors, g)
end

Base.copy(tn::TensorNetwork) = TensorNetwork(copy(tensors(tn)), copy(graph(tn)))

function TensorNetwork(tensors::Vector)
    return TensorNetwork(Dictionary([i for i in 1:length(tensors)], tensors))
end

function remove_vertex!(tn::TensorNetwork, v)
    remove_vertex!(graph(tn), v)
    delete!(tensors(tn), v)
    return tn
end

function add_tensor!(tn::TensorNetwork, tensor, v)
    vs = collect(vertices(tn))
    g = graph(tn)
    if !has_vertex(g, v)
        add_vertex!(g, v)
    else
        remove_edges!(g, incident_edges(g, v; dir = :in))
    end
    ts = tensors(tn)
    set!(ts, v, tensor)
    for vp in vs
        if !isempty(commoninds(ts[v], ts[vp])) && v != vp
            add_edge!(g, Edge(v => vp))
        end
    end
    return tn
end

function bp_factors(tn::TensorNetwork, vertex)
    return [tn[vertex]]
end

function bp_factors(tn::TensorNetwork, vertices::Vector)
    return [tn[v] for v in vertices]
end

function random_tensornetwork(eltype, g::AbstractGraph; bond_dimension::Integer = 1)
    vs = collect(vertices(g))
    I = DEFAULT_INDEX_TYPE[]
    l = edge_indices(I, g, bond_dimension)
    tensors = Dictionary{vertextype(g), tensor_type(I)}()
    for v in vs
        is = I[l[Edge(v => vn)] for vn in neighbors(g, v)]
        set!(tensors, v, random_tensor(eltype, is))
    end
    return TensorNetwork(tensors, g)
end

random_tensornetwork(g::AbstractGraph; kwargs...) = random_tensornetwork(Float64, g; kwargs...)

function siteinds(tn::TensorNetwork)
    s = Dictionary{vertextype(tn), Vector{index_type(tn)}}()
    for v in vertices(tn)
        set!(s, v, collect(index_type(tn), uniqueinds(tn, v)))
    end
    return s
end
