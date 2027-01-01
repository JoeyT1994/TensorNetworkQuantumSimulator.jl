# States on site indices that carry charges. Every tensor conserves charge, so the total charge of a
# state leaves through one extra leg of dimension one (`charge_leg`) at a root vertex.

has_symmetry(tn::AbstractTensorNetwork) = any(v -> isgraded(tn[v]), vertices(tn))

"""
    drop_symmetry(ψ::TensorNetworkState)

The same state with every tensor entry stored and no charges on its indices. Build gates for it
with its own `siteinds`.
"""
function drop_symmetry(ψ::TensorNetworkState)
    any(is_fermionic, Iterators.flatten(siteinds(ψ))) && throw(ArgumentError("Fermionic tensors need their symmetry for the exchange signs."))
    tensors = map(vertices(ψ)) do v
        t = ungraded(ψ[v])
        # the charge leg has a single state
        reduce(contract, (onehot(scalartype(t), i => 1) for i in inds(t) if is_charge_leg(i)); init = t)
    end
    s = map(is -> [ungraded(i) for i in is], siteinds(ψ))
    return TensorNetworkState(TensorNetwork(Dictionary(collect(vertices(ψ)), collect(tensor_type(ψ), tensors)), copy(graph(ψ))), s)
end

# Vertex => leg for the legs that carry the total charge
charge_legs(ψ::TensorNetworkState) = [v => i for v in vertices(ψ) for i in inds(ψ[v]) if is_charge_leg(i)]
function total_charge(ψ::TensorNetworkState)
    legs = last.(charge_legs(ψ))
    isempty(legs) && return 0
    q = map(i -> only(charges(i)), legs)
    return reduce_charge(symmetry(first(legs)), .-reduce((a, b) -> a .+ b, q))
end

# The name of the symmetry that the site indices carry, or `nothing`
function site_symmetry(ψ::TensorNetworkState)
    for i in Iterators.flatten(siteinds(ψ))
        isgraded(i) && return symmetry(i)
    end
    return nothing
end

# Total charges can only be compared between states with the same symmetry.
function check_same_symmetry(ψ, ϕ)
    a, b = site_symmetry(ψ), site_symmetry(ϕ)
    a == b && return nothing
    describe(s) = isnothing(s) ? "no symmetry" : "the symmetry $(repr(s))"
    hint = isnothing(a) || isnothing(b) ? " `drop_symmetry` removes the charges of a state without fermions." : ""
    throw(ArgumentError("The states must have the same symmetry, but one has $(describe(a)) and the other $(describe(b)).$hint"))
end

function check_charge_legs(ψ, ϕ)
    check_same_symmetry(ψ, ϕ)
    total_charge(ψ) == total_charge(ϕ) || throw(ArgumentError("The states have different charges, $(total_charge(ψ)) and $(total_charge(ϕ))."))
    first.(charge_legs(ψ)) == first.(charge_legs(ϕ)) || throw(ArgumentError("The states carry their charge at different vertices."))
    return nothing
end

function vector_charge(x::Vector, site)
    qs = unique(charges(site)[k] for k in eachindex(x) if !iszero(x[k]))
    length(qs) == 1 || throw(ArgumentError("The local state $x on $site is not a state of one charge."))
    return only(qs)
end

# A product state whose bonds carry the charge of every branch of a spanning tree to its root.
function symmetric_product_state(eltype, states::Dictionary, g::AbstractGraph, s::Dictionary)
    vs = collect(vertices(g))
    order, parent = [first(vs)], Dict{vertextype(g), vertextype(g)}()
    for v in order, u in neighbors(g, v)
        u == first(vs) || haskey(parent, u) || (parent[u] = v; push!(order, u))
    end
    length(order) == length(vs) || throw(ArgumentError("A state with a symmetry needs a connected graph."))

    q = Dict(v => vector_charge(states[v], only(s[v])) for v in vs)
    sym = symmetry(only(s[first(vs)]))
    legs = Dict(v => Index[only(s[v])] for v in vs)
    for v in reverse(order[2:end])
        l = fresh_index(Index, 1; charges = [q[v]], symmetry = sym)
        push!(legs[parent[v]], l)
        push!(legs[v], dag(l))
        q[parent[v]] = q[parent[v]] .+ q[v]
    end
    push!(legs[first(vs)], charge_leg(q[first(vs)]; symmetry = sym))
    for e in edges(g)
        in_tree = get(parent, src(e), nothing) == dst(e) || get(parent, dst(e), nothing) == src(e)
        in_tree && continue
        l = fresh_index(Index, 1; charges = [0 .* q[src(e)]], symmetry = sym)
        push!(legs[src(e)], l)
        push!(legs[dst(e)], dag(l))
    end
    tensors = [adapt(eltype)(from_array(reshape(states[v], dim.(legs[v])...), legs[v])) for v in vs]
    return TensorNetworkState(TensorNetwork(Dictionary{vertextype(g), Tensor}(vs, tensors), g), s)
end

# Operators such as A†⊗A conserve charge together but not one by one. Join their factors in a chain
# whose links carry the charge added so far, and drop the part that changes the total. With each factor
# between its two links, the chain is the product of the operators in the order given, also for fermions.
function charge_linked_operators(names, sites::Vector)
    ms = [op_matrix(name, i) for (name, i) in zip(names, sites)]
    qs = charges.(sites)
    sym = symmetry(first(sites))
    add(x, y) = reduce_charge(sym, x .+ y)
    subtract(x, y) = reduce_charge(sym, x .- y)
    none = subtract(first(qs[1]), first(qs[1]))
    changes = [unique(subtract(q[a], q[b]) for a in axes(m, 1), b in axes(m, 2) if !iszero(m[a, b])) for (m, q) in zip(ms, qs)]
    all(c -> all(==(none), c), changes) && return names
    n = length(ms)
    before = accumulate((r, c) -> unique(add(x, y) for x in r for y in c), changes; init = [none])
    after = reverse(accumulate((r, c) -> unique(subtract(x, y) for x in r for y in c), reverse(changes); init = [none]))
    # the charge added by the first k operators; a link that nothing passes makes the product vanish
    added = [let r = sort(intersect(before[k], after[k + 1])); isempty(r) ? [none] : r end for k in 1:(n - 1)]
    links = [fresh_index(Index, length(r); charges = r, symmetry = sym) for r in added]
    added = [[[none]]; added; [[none]]]
    return map(1:n) do k
        m, q, l, r = ms[k], qs[k], added[k], added[k + 1]
        A = [add(l[i], subtract(q[a], q[b])) == r[j] ? m[a, b] : zero(m[a, b])
             for i in eachindex(l), a in axes(m, 1), b in axes(m, 2), j in eachindex(r)]
        legs = Index[prime(sites[k]), dag(sites[k])]
        k > 1 && pushfirst!(legs, links[k - 1])
        k < n && push!(legs, dag(links[k]))
        from_array(reshape(A, dim.(legs)...), legs)
    end
end
