function loopcorrected_partitionfunction(
        bp_cache::BeliefPropagationCache,
        max_configuration_size::Integer,
    )
    zbp = partitionfunction(bp_cache)
    bp_cache = rescale(bp_cache)
    egs =
        generalized_loops(graph(bp_cache), max_configuration_size)
    isempty(egs) && return zbp
    ws = weights(bp_cache, egs)
    return zbp * (1 + sum(ws))
end

# The edges into the region spanned by the edges `es`, from outside it.
function incoming_edges(bpc::BeliefPropagationCache, es::Vector{<:Edge})
    vs = unique(vcat(src.(es), dst.(es)))
    return Edge[e for v in vs for e in boundary_edges(bpc, [v]; dir = :in) if e ∉ es && reverse(e) ∉ es]
end

# The contraction of the vertices of `eg` with the antiprojector `1 - m m'` on each edge of `eg` and the
# BP messages on all other edges
function weight(bpc::BeliefPropagationCache, eg)
    vs = collect(vertices(eg))
    factors = Dict(v => bp_factors(bpc, v) for v in vs)
    ts = [message(bpc, e) for e in boundary_edges(bpc, vs; dir = :in)]
    for e in edges(subgraph(graph(bpc), vs))
        m, m_reverse = message(bpc, e), message(bpc, reverse(e))
        # cut the bond: its legs get new names at `src(e)`
        legs = collect(inds(m_reverse))
        cut_legs = sim.(legs)
        relabel(t) = hascommoninds(t, legs) ? replaceinds(t, legs, cut_legs) : t
        factors[src(e)] = relabel.(factors[src(e)])
        m_reverse = relabel(m_reverse)
        if has_edge(eg, e)
            identity = reduce(contract, dense(delta(j, dag(i))) for (i, j) in zip(legs, cut_legs))
            push!(ts, adapt_like(m, identity) - contract(m, m_reverse))
        else
            push!(ts, m, m_reverse)
        end
    end
    append!(ts, reduce(vcat, values(factors)))
    seq = any(isgraded, ts) ? contraction_sequence(ts; alg = "optimal") : contraction_sequence(ts; alg = "omeinsum", optimizer = GreedyMethod())
    return scalar(contract(ts; sequence = seq))
end

function weights(bpc::BeliefPropagationCache, egs)
    return independent_map(eg -> weight(bpc, eg), network(bpc), egs)
end
