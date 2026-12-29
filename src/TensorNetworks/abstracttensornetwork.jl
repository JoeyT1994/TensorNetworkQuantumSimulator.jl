using Adapt

abstract type AbstractTensorNetwork{V} <: AbstractGraph{V} end

graph(tn::AbstractTensorNetwork) = not_implemented()
tensors(tn::AbstractTensorNetwork) = not_implemented()
remove_vertex!(tn::AbstractTensorNetwork, v) = not_implemented()
add_tensor!(tn::AbstractTensorNetwork, tensor, v) = not_implemented()

# The type of the tensors, and of their indices
tensor_type(tn::AbstractTensorNetwork) = eltype(tensors(tn))
index_type(tn::AbstractTensorNetwork) = index_type(tensor_type(tn))
check_same_tensors(a, b) = tensor_type(a) === tensor_type(b) || mixed_tensors(tensor_type(a), tensor_type(b))

# Batches are laid out for the tensors of TNQSTensors.
check_batching(tn) = tensor_type(tn) === Tensor || throw(ArgumentError("`batched = true` is not available with $(tensor_type(tn))s."))

# A new index of dimension `d` for every edge of `g` (tagged `tags(e)`), under both orientations.
function edge_indices(I::Type, g::AbstractGraph, d::Integer; tags = e -> "")
    l = Dictionary(collect(edges(g)), [fresh_index(I, d; tags = tags(e)) for e in edges(g)])
    return merge(l, Dictionary(reverse.(collect(edges(g))), collect(l)))
end

virtualinds(tn::AbstractTensorNetwork, e::Edge) = commoninds(tn[src(e)], tn[dst(e)])
virtualind(tn::AbstractTensorNetwork, e::Edge) = only(virtualinds(tn, e))

# The legs a BP message carries for the virtual legs `l` of an edge: `l` itself (a form's virtual
# legs already include every layer), and for a state's norm network also the bra copies `l′†`.
message_legs(tn::AbstractTensorNetwork, l) = l
message_inds(tn::AbstractTensorNetwork, e) = message_legs(tn, virtualinds(tn, e))

function default_message(tn::AbstractTensorNetwork, e::AbstractEdge, adapt_message = tensor_adapter(tn))
    return adapt_message(gram(dense(delta(message_inds(tn, e)))))
end

maxvirtualdim(tn::AbstractTensorNetwork) = maximum(e -> maximum(dim, virtualinds(tn, e)), edges(tn); init = 1)

uniqueinds(tn::AbstractTensorNetwork, v) =
    filter!(!is_charge_leg, setdiff(inds(tn[v]), (i for vn in neighbors(tn, v) for i in inds(tn[vn]))))

function setindex_preserve!(tn::AbstractTensorNetwork, value, vertex)
    tensors(tn)[vertex] = check_tensor(tensor_type(tn), value)
    return tn
end

function Base.setindex!(tn::AbstractTensorNetwork, value, vertex)
    !has_vertex(graph(tn), vertex) && error("Vertex not in tensor network")
    add_tensor!(tn, check_tensor(tensor_type(tn), value), vertex)
    return tn
end

function scalartype(tn::AbstractTensorNetwork)
    return mapreduce(v -> scalartype(tn[v]), promote_type, vertices(tn))
end

function datatype(tn::AbstractTensorNetwork)
    return mapreduce(v -> datatype(tn[v]), promote_type, vertices(tn))
end

function map_tensors!(f::Function, tn::AbstractTensorNetwork, vs = vertices(tn))
    for v in vs
        setindex_preserve!(tn, f(tn[v]), v)
    end
    return tn
end

function map_tensors(f::Function, tn::AbstractTensorNetwork)
    tn = copy(tn)
    return map_tensors!(f, tn)
end

function Adapt.adapt_structure(to, tn::AbstractTensorNetwork)
    return map_tensors(x -> adapt(to)(x), tn)
end

function insert_virtualinds!(tn::AbstractTensorNetwork; bond_dimension::Integer = 1)
    dtype = datatype(tn)
    for e in edges(tn)
        if isempty(commoninds(tn[src(e)], tn[dst(e)]))
            l = fresh_index(index_type(tn), bond_dimension)
            p = adapt(dtype)(onehot(l => 1))
            setindex_preserve!(tn, contract(tn[src(e)], p), src(e))
            setindex_preserve!(tn, contract(tn[dst(e)], p), dst(e))
        end
    end
    return tn
end

function insert_virtualinds(tn::AbstractTensorNetwork; kwargs...)
    tn = copy(tn)
    return insert_virtualinds!(tn; kwargs...)
end

function map_virtualinds!(f::Function, tn::AbstractTensorNetwork)
    for e in edges(tn)
        vinds = commoninds(tn[src(e)], tn[dst(e)])
        vinds_sim = f(vinds)
        setindex_preserve!(tn, replaceinds(tn[src(e)], vinds, vinds_sim), src(e))
        setindex_preserve!(tn, replaceinds(tn[dst(e)], vinds, vinds_sim), dst(e))
    end
    return tn
end

function map_virtualinds(f::Function, tn::AbstractTensorNetwork)
    tn = copy(tn)
    return map_virtualinds!(f, tn)
end

function combine_virtualinds!(tn::AbstractTensorNetwork)
    dtype = datatype(tn)
    for e in edges(tn)
        vinds = commoninds(tn[src(e)], tn[dst(e)])
        if length(vinds) > 1
            C = adapt(dtype)(combiner(vinds))
            setindex_preserve!(tn, tn[src(e)] * C, src(e))
            # the other end contracts the combined leg with the opposite orientation
            setindex_preserve!(tn, tn[dst(e)] * dag(C), dst(e))
        end
    end
    return tn
end

function combine_virtualinds(tn::AbstractTensorNetwork)
    tn = copy(tn)
    return combine_virtualinds!(tn)
end

"""Add two tensornetworks together. The network structures need to be have the same graph structure"""
function add(tn1::AbstractTensorNetwork, tn2::AbstractTensorNetwork)
    check_same_tensors(tn1, tn2)
    @assert graph(tn1) == graph(tn2)
    # The direct-sum sector must be shared across the entire network.
    is_connected(graph(tn1)) || throw(ArgumentError("Adding tensor networks requires a connected graph."))

    if tn1 isa TensorNetworkState && tn2 isa TensorNetworkState
        @assert siteinds(tn1) == siteinds(tn2)
    else
        @assert tn1 isa TensorNetwork && tn2 isa TensorNetwork
    end

    es = collect(edges(tn1))
    tn12 = copy(tn1)
    new_edge_indices = Dict(e => directsum(virtualind(tn1, e), virtualind(tn2, e)) for e in es)

    #Create vertices of tn12 as direct sum of tn1[v] and tn2[v]. Work out the matching indices by matching edges. Make index tags those of tn1[v]
    for v in vertices(tn1)
        es_v = filter(x -> src(x) == v || dst(x) == v, es)

        tn1v_linkinds = [only(virtualinds(tn1, e)) for e in es_v]
        tn2v_linkinds = [only(virtualinds(tn2, e)) for e in es_v]
        tn12v_linkinds = [new_edge_indices[e] for e in es_v]

        setindex_preserve!(
            tn12, directsum(
                tn12v_linkinds,
                tn1[v] => Tuple(tn1v_linkinds),
                tn2[v] => Tuple(tn2v_linkinds)
            ), v
        )
    end

    return tn12
end

Base.:+(tn1::AbstractTensorNetwork, tn2::AbstractTensorNetwork) = add(tn1, tn2)
