using Dictionaries: Dictionary, set!, delete!
using LinearAlgebra: normalize

#TODO: Make this show() nicely.
struct BeliefPropagationCache{V, N <: AbstractTensorNetwork{V}, M <: MessageDict} <:
    AbstractBeliefPropagationCache{V}
    network::N
    messages::M
    contraction_sequences::Dictionary{Pair, Vector}
    edge_sequence::Vector
end

# 1 - |⟨a, b⟩|² / (‖a‖‖b‖)², in double precision: in single precision it can't resolve below ~1e-4.
function message_diff(message_a, message_b)
    a, b = in_double(message_a), in_double(message_b)
    n_a, n_b = norm(a)::Float64, norm(b)::Float64
    # A projection can annihilate a message. Two zeros agree.
    if iszero(n_a) || iszero(n_b)
        return n_a == n_b ? 0.0 : 1.0
    end
    scale = n_a * n_b
    overlap = if isfinite(scale) && scale >= floatmin(Float64)
        dot(a, b) / scale
    else
        dot(a / n_a, b / n_b)
    end
    return max(0.0, 1 - (abs2(overlap)::Float64))
end
function in_double(t)
    T = scalartype(t)
    real(T) == Float64 && return t
    return adapt(T <: Complex ? ComplexF64 : Float64, t)
end

messages(bp_cache::BeliefPropagationCache) = bp_cache.messages
network(bp_cache::BeliefPropagationCache) = bp_cache.network
graph(bp_cache::BeliefPropagationCache) = graph(network(bp_cache))

function BeliefPropagationCache(network, messages, contraction_sequences)
    return BeliefPropagationCache(network, messages, contraction_sequences, edge_sweep(graph(network)))
end
BeliefPropagationCache(network, messages) = BeliefPropagationCache(network, messages, Dictionary{Pair, Vector}())
BeliefPropagationCache(network) = BeliefPropagationCache(network, default_messages(network))

contraction_sequences(bp_cache::BeliefPropagationCache) = bp_cache.contraction_sequences

function Base.copy(bp_cache::BeliefPropagationCache)
    return BeliefPropagationCache(copy(network(bp_cache)), copy(messages(bp_cache)), copy(contraction_sequences(bp_cache)), copy(edge_sequence(bp_cache)))
end

default_bp_maxiter(g::AbstractGraph) = is_tree(g) ? 1 : DEFAULT_BP_MAXITER

edge_sequence(bp_cache::BeliefPropagationCache) = bp_cache.edge_sequence

function edge_scalar(bp_cache::BeliefPropagationCache, edge::AbstractEdge)
    return scalar(contract(message(bp_cache, edge), message(bp_cache, reverse(edge))))
end

#Algorithmic defaults
default_update_alg(bp_cache::BeliefPropagationCache) = "bp"
default_message_update_alg(bp_cache::BeliefPropagationCache) = "contract"
function set_default_kwargs(alg::Algorithm"contract", bp_cache::AbstractBeliefPropagationCache)
    return Algorithm("contract"; merge((; normalize = true, sequence_alg = "optimal"), alg.kwargs)...)
end
function set_default_kwargs(alg::Algorithm"bp", bp_cache::BeliefPropagationCache)
    defaults = (; verbose = false, maxiter = default_bp_maxiter(bp_cache), edge_sequence = edge_sequence(bp_cache), tolerance = nothing, batched = nothing)
    kwargs = merge(defaults, alg.kwargs)
    message_update_alg = set_default_kwargs(get(kwargs, :message_update_alg, Algorithm(default_message_update_alg(bp_cache))), bp_cache)
    # An explicit sequence specifies both the subset of messages and their update order.
    batched = haskey(alg.kwargs, :edge_sequence) ? false : kwargs.batched
    return Algorithm("bp"; merge(kwargs, (; message_update_alg, batched))...)
end

# A quadratic form derives its bra from the ket. Only its operator occurs
# once, so it can absorb the full scale, including the phase.
rescale_layer(tn::AbstractTensorNetwork) = tn
rescale_layer(tn::AbstractForm) = ket(tn)
rescale_layer(tn::QuadraticForm) = operator(tn)

function rescale_vertices!(
        bpc::BeliefPropagationCache,
        vertices::Vector
    )
    tn = network(bpc)

    for v in vertices
        vn = checked_normalizer(vertex_scalar(bpc, v))
        if tn isa TensorNetworkState
            # the tensor is in both the ket and the bra
            s = isreal(vn) ? sign(vn) : one(vn)
            setindex_preserve!(tn, tn[v] * s * inv(sqrt(vn)), v)
        else
            layer = rescale_layer(tn)
            setindex_preserve!(layer, layer[v] * inv(vn), v)
        end
    end

    return bpc
end

const DEFAULT_BP_MAXITER = 25
function default_tolerance(type)
    (type == Float32 || type == ComplexF32) && return 1.0e-5
    (type == Float64 || type == ComplexF64) && return 1.0e-8
    return nothing
end

# One sweep is exact on a tree; otherwise sweep to a tolerance set by the precision.
function default_bp_update_kwargs(tn::AbstractTensorNetwork)
    tree = is_tree(tn)
    return (; maxiter = default_bp_maxiter(graph(tn)), tolerance = tree ? nothing : default_tolerance(scalartype(tn)), verbose = false)
end

default_bp_update_kwargs(bp_cache::BeliefPropagationCache) = default_bp_update_kwargs(network(bp_cache))

function rescale_messages!(bp_cache::BeliefPropagationCache, edges::Vector{<:AbstractEdge})
    for e in edges
        me, mer = normalize(message(bp_cache, e)), normalize(message(bp_cache, reverse(e)))
        n = checked_normalizer(scalar(contract(me, mer)))
        if isreal(n)
            me *= sign(n)
            n *= sign(n)
        end
        setmessage!(bp_cache, e, me * inv(sqrt(n)))
        setmessage!(bp_cache, reverse(e), mer * inv(sqrt(n)))
    end
    return bp_cache
end

#Calculate the correlation flowing around single loop of the bp cache via an eigendecomposition
function loop_correlation(bpc::BeliefPropagationCache, loop::Vector{<:Edge}, target_e::Edge)

    is_tree(bpc) && return 0

    es = vcat(loop, [target_e])
    incoming_messages = [message(bpc, e) for e in incoming_edges(bpc, es)]
    vs = unique(vcat(src.(loop), dst.(loop)))

    src_vertex = src(target_e)
    e_virtualinds = inds(message(bpc, target_e))
    e_virtualinds_sim = sim.(e_virtualinds)

    local_tensors = [replaceinds(t, e_virtualinds, e_virtualinds_sim) for t in bp_factors(bpc, src_vertex)]

    tensors = [local_tensors; reduce(vcat, [bp_factors(bpc, v) for v in setdiff(vs, [src_vertex])]); incoming_messages]
    seq = contraction_sequence(tensors; alg = "omeinsum", optimizer = GreedyMethod())
    t = contract(tensors; sequence = seq)

    transfer = to_cpu(matrix(t, e_virtualinds, e_virtualinds_sim))
    λs = reverse(sort(LinearAlgebra.eigvals(ComplexF64.(transfer)); by = abs))
    err = 1 - abs(λs[1]) / sum(abs.(λs))
    return err
end

#Calculate the correlations flowing around each of the primitive loops of the BP cache
function loop_correlations(bpc::BeliefPropagationCache, smallest_loop_size::Integer; kwargs...)
    g = graph(bpc)
    cycles = cycle_edges.(FastSimpleGraphs.cycles(g, smallest_loop_size))
    corrs = []
    for loop in cycles
        corrs = append!(corrs, loop_correlation(bpc, loop[1:(length(loop) - 1)], reverse(last(loop)); kwargs...))
    end
    return corrs
end

function loop_correlations(tn::AbstractTensorNetwork, smallest_loop_size::Integer; cache_update_kwargs = default_bp_update_kwargs(tn), kwargs...)
    return loop_correlations(update(BeliefPropagationCache(tn); cache_update_kwargs...), smallest_loop_size; kwargs...)
end
