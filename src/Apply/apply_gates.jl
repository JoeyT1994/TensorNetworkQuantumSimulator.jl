"""
    apply_gates(circuit, ψ::Union{TensorNetworkState, BeliefPropagationCache}; cache_update_kwargs = default_bp_update_kwargs(ψ), kwargs...)

Apply a sequence of gates, via simple update, to a `TensorNetworkState` or a `BeliefPropagationCache` wrapping a `TensorNetworkState`, using belief propagation to update the environment.

# Arguments
- `circuit`: A [`Circuit`](@ref), or a vector of gates as tuples `(name, vertices)` or `(name, vertices, parameters)`, or as gate tensors.
- `ψ::TensorNetworkState`: The tensor network state to which the gates will be applied.

# Keyword Arguments
- `cache_update_kwargs`: BP options for the initial environment and all subsequent updates.
- `apply_kwargs`: Keyword arguments for the gate application, such as `maxdim` and `cutoff` for bond dimension truncation.
  Set `apply_kwargs = (; maxdim, randomized = true)` to allow approximate SVD for
  aggressively truncated dense bonds. The default uses exact SVD.
- `update_cache`: Refresh BP before overlapping two-site gates and after the circuit (default `true`).
- `batched`: Batch disjoint two-site gates and BP sweeps (default on CUDA). Set
  `cache_update_kwargs = (; batched = false)` to keep sequential BP while batching gates.
  On loopy graphs, different sweep orders can reach different fixed points.

# Returns
- A tuple containing the updated `TensorNetworkState` or `BeliefPropagationCache` and a vector of truncation errors for each gate application.
"""
function apply_gates(
        circuit::Vector,
        input::Union{TensorNetworkState, BeliefPropagationCache};
        cache_update_kwargs = default_bp_update_kwargs(input),
        gate_vertices = nothing,
        batched = nothing,
        kwargs...,
    )
    isempty(circuit) && return copy(input), Float64[]
    ψ = input isa TensorNetworkState ? input : network(input)
    if is_tensor(first(circuit))
        gates, supports = circuit, gate_supports(circuit, ψ)
    else
        parsed = toitensor(circuit, graph(ψ), siteinds(ψ))
        gates, supports = first.(parsed), last.(parsed)
    end
    if !isnothing(gate_vertices)
        length(gate_vertices) == length(gates) ||
            throw(DimensionMismatch("Expected one vertex list per gate."))
        for (vs, actual) in zip(gate_vertices, supports)
            length(vs) == length(actual) && issetequal(vs, actual) ||
                throw(ArgumentError("Gate acts on $actual, got gate_vertices entry $vs."))
        end
        supports = gate_vertices
    end

    # An explicit BP choice takes precedence, including for the very first sweep.
    batched === true && check_batching(ψ)
    isnothing(batched) || (cache_update_kwargs = merge((; batched), cache_update_kwargs))
    cache = input isa TensorNetworkState ? converged_cache(Algorithm("bp"), ψ; cache_update_kwargs) : copy(input)
    batch_gates = isnothing(batched) ? batched_device(device_reference(ψ)) : batched
    cache, errors = apply_gate_sequence!(cache, gates, supports; cache_update_kwargs, batched = batch_gates, kwargs...)
    return (input isa TensorNetworkState ? network(cache) : cache), errors
end

function apply_gate_sequence!(
        ψ_bpc::BeliefPropagationCache, circuit, gate_vertices;
        cache_update_kwargs, batched,
        apply_kwargs = (;),
        update_cache = true,
        verbose = false,
    )
    ψ = network(ψ_bpc)
    # The vertices gates have acted on since the last cache update: a two-site gate touching one of
    # them needs the cache updated first.
    affected = Set{eltype(vertices(ψ))}()
    # The two-site gates waiting to be applied as one layer, and the vertices they act on.
    layer = Int[]
    layer_vertices = Set{eltype(vertices(ψ))}()
    adapt_gate = tensor_adapter(ψ)
    truncation_errors = zeros(length(circuit))
    function apply_layer!()
        isempty(layer) && return
        truncation_errors[layer] = apply_gate_layer!(ψ_bpc, circuit[layer], gate_vertices[layer]; apply_kwargs, batched)
        union!(affected, layer_vertices)
        empty!(layer)
        empty!(layer_vertices)
        return
    end
    for (ii, (gate, vs)) in enumerate(zip(circuit, gate_vertices))
        # Disjoint gates commute and read different messages, so a layer equals its gates in turn.
        any(in(layer_vertices), vs) && apply_layer!()
        if update_cache && length(vs) >= 2 && any(in(affected), vs)
            apply_layer!()
            verbose && println("Updating BP cache")
            t = @elapsed ψ_bpc = update(ψ_bpc; cache_update_kwargs...)
            verbose && println("Done in $t secs")
            empty!(affected)
        end
        if batched && length(vs) == 2
            check_gate_edge(ψ_bpc, vs)
            push!(layer, ii)
            union!(layer_vertices, vs)
        else
            ψ_bpc, truncation_errors[ii] = apply_gate!(adapt_gate(gate), ψ_bpc; v⃗ = vs, apply_kwargs)
            union!(affected, vs)
        end
    end
    apply_layer!()

    if update_cache
        ψ_bpc = update(ψ_bpc; cache_update_kwargs...)
    end

    return ψ_bpc, truncation_errors
end

function check_gate_edge(cache, vs)
    v, w = vs
    has_edge(graph(cache), Edge(v => w)) || error(
        "apply_gate!: cannot apply a two-site gate on the non-adjacent vertices $v and $w. " *
        "Simple update requires the two sites to share an edge of the tensor-network graph.",
    )
end

function apply_gate!(
        gate,
        ψ_bpc::BeliefPropagationCache;
        v⃗ = only(gate_supports([gate], network(ψ_bpc))),
        apply_kwargs
    )
    nv = length(v⃗)

    1 <= nv <= 2 || error(
        "apply_gate!: only one- and two-site gates are supported; " *
        "received a gate acting on $nv vertices: $v⃗.",
    )

    nv == 2 && check_gate_edge(ψ_bpc, v⃗)

    envs = nv == 1 ? nothing : incoming_messages(ψ_bpc, v⃗)

    ψ⃗ = [network(ψ_bpc)[v] for v in v⃗]
    updated_tensors, s_values, err = simple_update(gate, ψ⃗; envs, apply_kwargs...)
    if nv == 2
        e = Edge(first(v⃗) => last(v⃗))
        forward, backward = bond_messages(s_values, first(updated_tensors))
        setmessage!(ψ_bpc, e, forward)
        setmessage!(ψ_bpc, reverse(e), backward)
    end

    for (i, v) in enumerate(v⃗)
        setindex_preserve!(ψ_bpc, updated_tensors[i], v)
    end

    return ψ_bpc, err
end

# The messages across the bond that a gate has split, out of its first tensor and back
function bond_messages(s_values, first_tensor)
    ind2 = commonind(s_values, first_tensor)
    δuv = map_diag(sign, replaceind(dag(s_values), ind2, prime(ind2)))
    m = contract(dense(s_values), dense(δuv))
    return gram(dag(m)), gram(m)
end

const apply_circuit = apply_gates
