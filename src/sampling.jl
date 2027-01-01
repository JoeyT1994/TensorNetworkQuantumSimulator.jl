# Sample vertex v of the cache from its marginal. Returns the configuration (1, …, d), its
# probability, the trace of the unnormalised marginal and the projector onto the configuration.
function sample_vertex(rng, cache::AbstractBeliefPropagationCache, v)
    ψv = network(cache)[v]
    ρ = gram(contract_optimal([incoming_messages(cache, v); ψv; dag(prime(ψv))]))
    ρ_tr = checked_normalizer(tr(ρ))
    p = to_cpu(real.(diagonal(ρ) ./ ρ_tr))
    k = StatsBase.sample(rng, eachindex(p), Weights(p))
    return k, p[k], ρ_tr, adapt_like(ρ, basis_projector(only(inds(ρ; plev = 0)), k))
end

# A random number generator for every sample, so that they do not depend on the number of threads.
sample_rngs(nsamples) = [Xoshiro(rand(UInt64)) for _ in 1:nsamples]

# The same draw can select a different outcome if the sweep order changes
# a marginal. Keep the usual CPU order both before and inside the sample map.
function sampling_bp_kwargs(ψ, kwargs)
    isnothing(get(kwargs, :batched, nothing)) && runs_on_threads(ψ) || return kwargs
    return (; kwargs..., batched = false)
end

sampling_gauge(ψ) = gauge_and_scale(ψ; cache_update_kwargs = sampling_bp_kwargs(ψ, default_gauge_update_kwargs()))

# Each sampler also returns the state it sampled from (gauged and rescaled, if `gauge_state`), which
# is what the samples' probabilities refer to.
function sample(
        alg::Algorithm"bp",
        ψ::TensorNetworkState,
        nsamples::Integer;
        cache_update_kwargs = default_bp_update_kwargs(ψ),
        gauge_state = true,
        kwargs...,
    )
    cache_update_kwargs = sampling_bp_kwargs(ψ, cache_update_kwargs)
    bp_cache = converged_cache(alg, ψ; cache_update_kwargs)
    if gauge_state
        bp_cache = symmetrize_and_normalize(bp_cache)
    end

    #Generate the bit_strings moving left to right through the network
    probs_and_bitstrings = independent_map(ψ, sample_rngs(nsamples)) do rng
        projected_bp_cache = copy(bp_cache)
        bit_string = Dictionary{vertextype(ψ), Int}()
        for v in vertices(ψ)
            k, _, _, P = sample_vertex(rng, projected_bp_cache, v)
            # the sample itself is 0, …, d - 1
            set!(bit_string, v, k - 1)
            setindex_preserve!(projected_bp_cache, contract(network(projected_bp_cache)[v], P), v)
            v != last(vertices(ψ)) && (projected_bp_cache = update(projected_bp_cache; cache_update_kwargs...))
        end
        return (bitstring = bit_string,)
    end

    return probs_and_bitstrings, network(bp_cache)
end

# Sweep messages towards the first sample, then sample back along the chain.
# A single row (or a row with a single site) has no edges to sweep.
function sampling_path(g)
    nvertices(g) == 1 && return edgetype(g)[], collect(vertices(g))
    ends = leaves(g)
    seq = shortest_path(g, last(ends), first(ends))
    return seq, [dst.(reverse(seq)); last(ends)]
end

function sample(
        alg::Algorithm"boundarymps",
        ψ::TensorNetworkState,
        nsamples::Integer;
        norm_env_maxdim::Integer,
        projected_env_maxdim::Integer = 5 * maxvirtualdim(ψ),
        norm_cache_message_update_kwargs = (;),
        partition_by = "row",
        gauge_state = true,
        kwargs...,
    )
    gauge_state && (ψ = sampling_gauge(ψ))
    norm_bmps_cache = BoundaryMPSCache(ψ, norm_env_maxdim; partition_by)
    path, rows = sampling_path(quotient(supergraph(norm_bmps_cache)))
    seq, partitions = PartitionEdge.(path), Partition.(rows)
    norm_cache_message_update_kwargs = (; norm_cache_message_update_kwargs..., normalize = false)
    norm_bmps_cache = update(norm_bmps_cache; alg = "bp", edge_sequence = seq, maxiter = 1, message_update_alg = Algorithm("fitting"; norm_cache_message_update_kwargs...))

    #Generate the bit_strings moving left to right through the network
    probs_and_bitstrings = independent_map(ψ, sample_rngs(nsamples)) do rng
        poverq, logq, bitstring = get_one_sample(rng, norm_bmps_cache, partitions; projected_env_maxdim, kwargs...)
        return (; poverq, logq, bitstring)
    end

    return probs_and_bitstrings, network(norm_bmps_cache)
end

"""
    sample(ψ::TensorNetworkState, nsamples::Integer; alg, kwargs...)

Draw `nsamples` bitstrings from the probability distribution defined by the squared amplitudes of the tensor network state.

# Arguments
- `ψ::TensorNetworkState`: The tensor network state to sample from.
- `nsamples::Integer`: Number of samples to draw.

# Keyword Arguments
- `alg::String`: The algorithm to use for sampling (`"boundarymps"` and `"bp"` currently supported).
- For `alg = "boundarymps"`:
    - `projected_env_maxdim::Int`: Bond dimension for contracting ⟨x|ψ⟩ (default `5 * maxvirtualdim(ψ)`).
    - `norm_env_maxdim::Int`: Bond dimension of the boundary MPS messages used to contract ⟨ψ|ψ⟩.
    - `norm_cache_message_update_kwargs`: Keyword arguments for updating the norm boundary MPS messages.
    - `partition_by`: How to partition the graph for boundary MPS (default is `"row"`).
    - `gauge_state`: Whether to gauge the state before sampling (default is `true`).
- For `alg = "bp"`:
    - `cache_update_kwargs`: Keyword arguments for updating the belief propagation cache.
    - `gauge_state`: Whether to gauge the state before sampling (default is `true`).

# Returns
- A vector of bitstrings, each a dictionary mapping vertices to configurations (0...d-1).
"""
function sample(ψ::TensorNetworkState, nsamples::Integer; alg = nothing, kwargs...)
    algorithm_check(ψ, "sample", alg)
    probs_and_bitstrings, _ = sample(Algorithm(alg), ψ, nsamples; kwargs...)
    # returns just the bitstrings
    return getindex.(probs_and_bitstrings, :bitstring)
end

"""
    sample_directly_certified(ψ::TensorNetworkState, nsamples::Integer; alg, kwargs...)

Draw `nsamples` bitstrings from a 2D open-boundary tensor network state. Samples are drawn from x ~ q(x) and for each sample ⟨x|ψ⟩ is calculated on-the-fly to estimate p(x)/q(x).

# Arguments
- `ψ::TensorNetworkState`: The tensor network state to sample from.
- `nsamples::Integer`: Number of samples to draw.

# Keyword Arguments
- `alg::String`: The algorithm to use for sampling (`"boundarymps"` currently supported).
- For `alg = "boundarymps"`:
    - `projected_env_maxdim::Int`: Bond dimension for contracting ⟨x|ψ⟩ (default `5 * maxvirtualdim(ψ)`).
    - `norm_env_maxdim::Int`: Bond dimension of the boundary MPS messages used to contract ⟨ψ|ψ⟩.
    - `norm_cache_message_update_kwargs`: Keyword arguments for updating the norm boundary MPS messages.
    - `partition_by`: How to partition the graph for boundary MPS (default is `"row"`).
    - `gauge_state`: Whether to gauge the state before sampling (default is `true`).

# Returns
- A vector of `NamedTuple`s, each containing:
    - `poverq`: Approximate value of p(x)/q(x) for the sampled bitstring x.
    - `logq`: Log probability of drawing the bitstring.
    - `bitstring`: The sampled bitstring as a dictionary mapping each vertex to a configuration (0...d-1).
"""
function sample_directly_certified(ψ::TensorNetworkState, nsamples::Integer; alg = nothing, kwargs...)
    algorithm_check(ψ, "sample_certified", alg)
    probs_and_bitstrings, _ = sample(Algorithm(alg), ψ, nsamples; kwargs...)
    # returns the self-certified p/q, logq and bitstrings
    return probs_and_bitstrings
end

"""
    sample_certified(ψ::TensorNetworkState, nsamples::Integer; alg, kwargs...)

Draw `nsamples` bitstrings from a 2D open-boundary tensor network state. Samples are drawn from x ~ q(x) and for each sample an independent contraction of ⟨x|ψ⟩ is performed to estimate p(x)/q(x).

# Arguments
- `ψ::TensorNetworkState`: The tensor network state to sample from.
- `nsamples::Integer`: Number of samples to draw.

# Keyword Arguments
- `alg::String`: The algorithm to use for sampling (`"boundarymps"` currently supported).
- For `alg = "boundarymps"`:
    - `projected_env_maxdim::Int`: Bond dimension for contracting ⟨x|ψ⟩ (default `5 * maxvirtualdim(ψ)`).
    - `norm_env_maxdim::Int`: Bond dimension of the boundary MPS messages used to contract ⟨ψ|ψ⟩.
    - `certification_env_maxdim::Int`: Bond dimension of the boundary MPS messages used to contract ⟨x|ψ⟩ for certification.
    - `norm_cache_message_update_kwargs`: Keyword arguments for updating the norm boundary MPS messages.
    - `certification_cache_message_update_kwargs`: Keyword arguments for the independent certification contraction.
    - `partition_by`: How to partition the graph for boundary MPS (default is `"row"`).
    - `gauge_state`: Whether to gauge the state before sampling (default is `true`).

# Returns
- A vector of `NamedTuple`s, each containing:
    - `poverq`: Approximate value of p(x)/q(x) for the sampled bitstring x.
    - `bitstring`: The sampled bitstring as a dictionary mapping each vertex to a configuration (0...d-1).
"""
function sample_certified(ψ::TensorNetworkState, nsamples::Int; alg = nothing, certification_env_maxdim = 5 * maxvirtualdim(ψ), certification_cache_message_update_kwargs = (;), kwargs...)
    algorithm_check(ψ, "sample_certified", alg)
    # certify against the state the samples were drawn from, as it was gauged and rescaled for them
    probs_and_bitstrings, ψ_sampled = sample(Algorithm(alg), ψ, nsamples; kwargs...)
    return certify_samples(ψ_sampled, probs_and_bitstrings; alg, certification_env_maxdim, certification_cache_message_update_kwargs, gauge_state = false)
end

function get_one_sample(
        rng,
        norm_bmps_cache::BoundaryMPSCache,
        partitions::Vector{<:Partition};
        projected_env_maxdim::Integer,
        kwargs...,
    )
    norm_bmps_cache = copy(norm_bmps_cache)

    bit_string = Dictionary{vertextype(network(norm_bmps_cache)), Int}()
    p_over_q_approx = nothing
    logq = 0
    incoming_mps = nothing
    for (i, partition) in enumerate(partitions)
        p_over_q_approx, partition_logq, bit_string, =
            sample_partition!(rng, norm_bmps_cache, partition, bit_string; kwargs...)
        logq += partition_logq

        if i < length(partitions)
            next_partition = partitions[i + 1]
            pe = PartitionEdge(parent(partition), parent(next_partition))

            # Apply the (already projected) ket row to the running single-layer boundary MPS. The
            # cache messages are doubled ket/bra, so we feed the ket-only `incoming_mps` explicitly.
            mpo, mps, right_inds = bmps_apply_inputs(norm_bmps_cache, pe; incoming_mps)
            outgoing_mps = generic_apply(mpo, mps, right_inds; maxdim = projected_env_maxdim, normalize = false)

            es = sorted_edges(norm_bmps_cache, pe)

            for (k, e) in enumerate(es)
                setmessage!(norm_bmps_cache, e, [outgoing_mps[k], prime(dag(outgoing_mps[k]))])
            end

            incoming_mps = outgoing_mps
        end

        i > 2 && delete_interpartition_messages!(norm_bmps_cache, PartitionEdge(parent(partitions[i - 2]) => parent(partitions[i - 1])))
    end

    return p_over_q_approx, logq, bit_string
end

#Sample along the column/ row specified by pv with the left incoming MPS message input and the right extractable from the cache
function sample_partition!(
        rng,
        norm_bmps_cache::BoundaryMPSCache,
        partition::Partition,
        bit_string::Dictionary;
        kwargs...,
    )
    g = partition_graph(norm_bmps_cache, partition)
    seq, vs = sampling_path(g)
    !isempty(seq) && update_partition!(norm_bmps_cache, seq)
    logq = 0.0
    first_trace = nothing
    for (i, v) in enumerate(vs)
        i > 1 && update_partition!(norm_bmps_cache, [Edge(vs[i - 1] => v)])
        k, q, ρ_tr, P = sample_vertex(rng, norm_bmps_cache, v)
        i == 1 && (first_trace = ρ_tr)
        # the sample itself is 0, …, d - 1
        set!(bit_string, v, k - 1)
        logq += log(q)
        setindex_preserve!(norm_bmps_cache, contract(network(norm_bmps_cache)[v] * inv(sqrt(q)), P), v)
    end

    delete_partition_messages!(norm_bmps_cache, partition)

    return first_trace, logq, bit_string
end

function certify_sample(
        alg::Algorithm"boundarymps",
        ψ::TensorNetworkState, bitstring, logq::Number;
        certification_env_maxdim::Integer,
        certification_cache_message_update_kwargs = (;),
        gauge_state = true,
    )
    if gauge_state
        ψ = sampling_gauge(ψ)
    end

    ψproj = copy(tensornetwork(ψ))
    s = siteinds(ψ)
    qv = sqrt(exp(inv(oftype(logq, length(vertices(ψ)))) * logq))
    for v in vertices(ψ)
        P = adapt_like(ψproj[v], basis_projector(only(s[v]), bitstring[v] + 1))
        setindex_preserve!(ψproj, contract(ψproj[v], P) * inv(qv), v)
    end

    certification_mps_cache = BoundaryMPSCache(ψproj, certification_env_maxdim)
    certification_cache_message_update_kwargs = (; normalize = false, certification_cache_message_update_kwargs...)

    certification_mps_cache = update(certification_mps_cache, message_update_alg = Algorithm("zipup"; certification_cache_message_update_kwargs...))
    p_over_q = partitionfunction(certification_mps_cache)
    p_over_q *= conj(p_over_q)

    return (poverq = p_over_q, bitstring = bitstring)
end

function certify_samples(ψ::TensorNetworkState, probs_and_bitstrings::Vector{<:NamedTuple}; alg = "boundarymps", kwargs...)
    algorithm_check(ψ, "sample_certified", alg)
    return independent_map(s -> certify_sample(Algorithm(alg), ψ, s.bitstring, s.logq; kwargs...), ψ, probs_and_bitstrings)
end
