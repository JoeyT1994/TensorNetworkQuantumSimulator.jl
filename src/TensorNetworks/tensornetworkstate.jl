"""
    TensorNetworkState{V} <: AbstractTensorNetwork{V}

A tensor network state defined on a graph with vertices of type `V`. Wraps a `TensorNetwork` together with a dictionary of site indices (physical degrees of freedom) at each vertex.

# Fields
- `tensornetwork` holds the tensors and the graph.
- `siteinds` maps each vertex to a vector of physical indices.
"""
struct TensorNetworkState{V, S <: AbstractVector, T} <: AbstractTensorNetwork{V}
    tensornetwork::TensorNetwork{V, T}
    siteinds::Dictionary{V, S}
    function TensorNetworkState(tn::TensorNetwork{V, T}, siteinds::Dictionary{V, S}) where {V, S <: AbstractVector, T}
        tensor_type(eltype(S)) === T || mixed_tensors(T, eltype(S))
        return new{V, S, T}(tn, siteinds)
    end
end
TensorNetworkState{V}(tn::TensorNetwork{V}, s::Dictionary{V}) where {V} = TensorNetworkState(tn, s)

tensornetwork(tns::TensorNetworkState) = tns.tensornetwork
siteinds(tns::TensorNetworkState) = tns.siteinds
graph(tns::TensorNetworkState) = graph(tensornetwork(tns))
tensors(tns::TensorNetworkState) = tensors(tensornetwork(tns))

Base.copy(tns::TensorNetworkState) = TensorNetworkState(copy(tensornetwork(tns)), copy(siteinds(tns)))

TensorNetworkState(tn::TensorNetwork) = TensorNetworkState(tn, siteinds(tn))
TensorNetworkState(tensors::Dictionary, g::Graph) = TensorNetworkState(TensorNetwork(tensors, g))
TensorNetworkState(tensors::Union{Dictionary, Vector}) = TensorNetworkState(TensorNetwork(tensors))

Base.getindex(tns::TensorNetworkState, args...; kwargs...) = getindex(tensornetwork(tns), args...; kwargs...)

siteinds(tns::TensorNetworkState, v) = siteinds(tns)[v]

function Base.setindex!(tns::TensorNetworkState, value, v)
    setindex!(tensornetwork(tns), value, v)
    sinds = siteinds(tns)
    for vn in vcat(neighbors(tns, v), [v])
        set!(sinds, vn, uniqueinds(tns, vn))
    end
    return tns
end

function norm_factors(tns::TensorNetworkState, verts::Vector; op_strings::Function = v -> "I")
    factors = tensor_type(tns)[]
    for v in verts
        sinds = siteinds(tns, v)
        tnv = tns[v]
        tnv_dag = dag(prime(tnv))
        if op_strings(v) == "ρ" || isempty(sinds)
            append!(factors, [tnv, tnv_dag])
        elseif op_strings(v) == "I"
            tnv_dag = replaceinds(tnv_dag, prime.(sinds), sinds)
            append!(factors, [tnv, tnv_dag])
        else
            o = op_strings(v)
            o = adapt_like(tnv, is_tensor(o) ? o : op(o, only(sinds)))
            append!(factors, [tnv, tnv_dag, o])
        end
    end
    return factors
end

norm_factors(tns::TensorNetworkState, v; kwargs...) = norm_factors(tns, [v]; kwargs...)
bp_factors(tns::TensorNetworkState, v) = norm_factors(tns, v)

message_legs(::TensorNetworkState, l) = [collect(l); dag.(prime.(l))]

"""
    random_tensornetworkstate(eltype, g::AbstractGraph, siteinds::Dictionary; bond_dimension::Integer = 1)

Generate a random `TensorNetworkState` on graph `g` with local state indices given by `siteinds`.

# Arguments
- `eltype`: The number type of the tensor elements (e.g. `Float64`, `ComplexF32`). Default is `Float64`.
- `g::AbstractGraph`: The underlying graph of the tensor network.
- `siteinds::Dictionary`: A dictionary mapping vertices to their site indices. Defaults to spin-1/2.

# Keyword Arguments
- `bond_dimension::Integer`: The bond dimension of the virtual indices connecting neighbouring tensors (default is `1`).

# Returns
- A `TensorNetworkState` representing the random tensor network state.
"""
function random_tensornetworkstate(eltype::Type, g::AbstractGraph, siteinds::Dictionary = default_siteinds(g); bond_dimension::Integer = 1)
    vs = collect(vertices(g))
    any(isgraded, Iterators.flatten(siteinds)) &&
        throw(ArgumentError("Random states with a symmetry are not supported. Apply gates to a product state instead."))
    l = edge_indices(index_type(siteinds), g, bond_dimension)
    tensors = Dictionary{vertextype(g), tensor_type(siteinds)}()
    for v in vs
        is = vcat(siteinds[v], [l[Edge(v => vn)] for vn in neighbors(g, v)])
        set!(tensors, v, random_tensor(eltype, is))
    end
    return TensorNetworkState(TensorNetwork(tensors, g), siteinds)
end

"""
    random_tensornetworkstate(eltype, g::AbstractGraph, sitetype::String, d::Union{Nothing, Integer} = nothing; bond_dimension::Integer = 1, kwargs...)

Generate a random `TensorNetworkState` on graph `g` with local state indices generated from the `sitetype` string (e.g. `"S=1/2"`, `"S=1"`) and the local dimension `d`.

# Arguments
- `eltype`: The number type of the tensor elements (e.g. `Float64`, `ComplexF32`). Default is `Float64`.
- `g::AbstractGraph`: The underlying graph of the tensor network.
- `sitetype::String`: A string representing the type of local site (e.g. `"S=1/2"`, `"S=1"`).
- `d`: Optional local dimension. Site parameters such as `nmax` may be passed as keywords instead.

# Keyword Arguments
- `bond_dimension::Integer`: The bond dimension of the virtual indices connecting neighboring tensors (default is `1`).

# Returns
- A `TensorNetworkState` representing the random tensor network state.
"""
function random_tensornetworkstate(eltype::Type, g::AbstractGraph, sitetype::String, d::Union{Nothing, Integer} = nothing; bond_dimension::Integer = 1, kwargs...)
    return random_tensornetworkstate(eltype, g, siteinds(sitetype, g, d; kwargs...); bond_dimension)
end

"""
    tensornetworkstate(eltype, f::Function, g::AbstractGraph, siteinds::Dictionary)

Construct a `TensorNetworkState` on graph `g` where the function `f` maps vertices to local states.
The local states can be given as strings (e.g. `"↑"`, `"↓"`, `"0"`, `"1"`) or as vectors of numbers (e.g. `[1,0]`, `[0,1]`).

# Arguments
- `eltype`: The number type of the tensor elements (e.g. `Float64`, `ComplexF32`). Default is `Float64`.
- `f::Function`: A function mapping vertices of the graph to local states.
- `g::AbstractGraph`: The underlying graph of the tensor network.
- `siteinds::Dictionary`: A dictionary mapping vertices to their site indices. Defaults to spin-1/2.
  If they carry a symmetry, every local state needs a definite charge.

# Returns
- A `TensorNetworkState` representing the constructed tensor network state.
"""
function tensornetworkstate(eltype::Type, f::Function, g::AbstractGraph, siteinds::Dictionary = default_siteinds(g))
    vs = collect(vertices(g))
    local_states = map(vs) do v
        tnv = f(v)
        tnv isa String && return state_vector(tnv, only(siteinds[v]))
        tnv isa Vector{<:Number} && return tnv
        error("Unrecognized local state constructor. Currently supported: Strings and Vectors.")
    end
    if any(isgraded, Iterators.flatten(siteinds))
        return symmetric_product_state(eltype, Dictionary(vs, local_states), g, siteinds)
    end
    tensors = Dictionary{vertextype(g), tensor_type(siteinds)}(vs, [adapt(eltype)(from_array(v, [only(siteinds[k])])) for (k, v) in zip(vs, local_states)])

    # product state: a trivial bond on every edge
    for e in edges(g)
        l = fresh_index(index_type(siteinds), 1)
        tensors[src(e)] = contract(tensors[src(e)], onehot(eltype, l => 1))
        tensors[dst(e)] = contract(tensors[dst(e)], onehot(eltype, l => 1))
    end
    return TensorNetworkState(TensorNetwork(tensors, g), siteinds)
end

"""
    tensornetworkstate(eltype, f::Function, g::AbstractGraph, sitetype::String, d::Union{Nothing, Integer} = nothing; kwargs...)

Construct a `TensorNetworkState` on graph `g` where the function `f` maps vertices to local states.
The local states can be given as strings (e.g. `"↑"`, `"↓"`, `"0"`, `"1"`) or as vectors of numbers (e.g. `[1,0]`, `[0,1]`).

# Arguments
- `eltype`: The number type of the tensor elements (e.g. `Float64`, `ComplexF32`). Default is `Float64`.
- `f::Function`: A function mapping vertices of the graph to local states.
- `g::AbstractGraph`: The underlying graph of the tensor network.
- `sitetype::String`: A string representing the type of local site (e.g. `"S=1/2"`, `"S=1"`).
- `d`: Optional local dimension. Site parameters such as `nmax` may be passed as keywords instead.

# Returns
- A `TensorNetworkState` representing the constructed tensor network state.
"""
function tensornetworkstate(eltype::Type, f::Function, g::AbstractGraph, sitetype::String, d::Union{Nothing, Integer} = nothing; kwargs...)
    return tensornetworkstate(eltype, f, g, siteinds(sitetype, g, d; kwargs...))
end

function random_tensornetworkstate(g::AbstractGraph, args...; kwargs...)
    return random_tensornetworkstate(Float64, g, args...; kwargs...)
end

function tensornetworkstate(f::Function, args...; kwargs...)
    return tensornetworkstate(Float64, f, args...; kwargs...)
end

vertices(t::Tensor, tns::TensorNetworkState) = only(gate_supports([t], tns))
vertices(gates::AbstractVector{<:Tensor}, tns::TensorNetworkState) = gate_supports(gates, tns)

# Look up all gates in one pass over the sites. Return each vertex once, in network order.
function gate_supports(gates, tns::TensorNetworkState)
    vs = collect(vertices(tns))
    position = Dict(i => k for (k, v) in enumerate(vs) for i in siteinds(tns, v))
    return map(gates) do gate
        check_tensor(tensor_type(tns), gate)
        ks = Int[]
        legs = inds(gate)
        for i in legs
            iszero(plev(i)) || continue
            k = get(position, i, 0)
            iszero(k) && throw(ArgumentError("Gate index $i does not belong to this state. Build the gates with siteinds(ψ)."))
            prime(i) in legs || throw(ArgumentError("Gate is missing the primed output for $i."))
            push!(ks, k)
        end
        !isempty(ks) && length(legs) == 2 * length(ks) ||
            throw(ArgumentError("Each gate needs one matching primed output per input site index."))
        vs[unique!(sort!(ks))]
    end
end
