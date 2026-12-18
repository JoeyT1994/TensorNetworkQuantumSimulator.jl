"""
    Hamiltonian(g)

A sum of observables on graph `g`. Add terms of the form `(operators, vertices[, coefficient])`
with `H += term` or, in place, `push!(H, term)`. The coefficient defaults to one.
For example, `("ZZ", e, J)` and `(["Sz", "Sz"], e, J)` use Pauli and spin operators,
respectively. Use [`expect`](@ref) to measure the sum and [`trotter_gates`](@ref) to evolve.
"""
struct Hamiltonian{V}
    graph::NamedGraph{V}
    terms::Vector{Tuple}
end
Hamiltonian(g::NamedGraph) = Hamiltonian(g, Tuple[])
graph(H::Hamiltonian) = H.graph

function Base.push!(H::Hamiltonian, term::Tuple)
    length(term) in (2, 3) || throw(ArgumentError("Expected (operators, vertices[, coefficient])."))
    names, vs, c = collectobservable(term, graph(H))
    isempty(vs) && throw(ArgumentError("A Hamiltonian term needs at least one vertex."))
    c isa Number || throw(ArgumentError("Expected a numerical coefficient."))
    push!(H.terms, (copy(names), vs, c))
    return H
end

Base.:+(H::Hamiltonian, term::Tuple) = push!(Hamiltonian(graph(H), copy(H.terms)), term)

function expect(alg::Algorithm, ψ::Union{TensorNetworkState, AbstractBeliefPropagationCache}, H::Hamiltonian; kwargs...)
    isempty(H.terms) && return zero(scalartype(ψ))
    return sum(expect(alg, ψ, H.terms; kwargs...))
end

# Sum by undirected support. Build the operator in the original vertex order so
# that reversing a bond exchanges the sites of an asymmetric product.
function local_hamiltonians(H, s)
    blocks = Dictionary{Tuple, Tensor}()
    for (names, vs, c) in H.terms
        iszero(c) && continue
        length(vs) == 1 || (length(vs) == 2 && has_edge(graph(H), vs...)) ||
            throw(ArgumentError("Trotter gates require a single vertex or two neighbours, got $vs."))
        h = c * prod(op(name, only(s[v])) for (name, v) in zip(names, vs))
        key = Tuple(vs)
        haskey(blocks, reverse(key)) && (key = reverse(key))
        set!(blocks, key, haskey(blocks, key) ? blocks[key] + h : h)
    end
    return blocks
end

# Greedily colour just the interacting bonds in order of first appearance.
function trotter_layers(H::Hamiltonian{V}, s) where {V}
    onsite = Tensor[]
    layers = Vector{Tensor}[]
    occupied = Set{V}[]
    for (vs, h) in pairs(local_hamiltonians(H, s))
        if length(vs) == 1
            push!(onsite, h)
            continue
        end
        k = findfirst(used -> isdisjoint(used, vs), occupied)
        if isnothing(k)
            push!(occupied, Set{V}())
            push!(layers, Tensor[])
            k = length(layers)
        end
        union!(occupied[k], vs)
        push!(layers[k], h)
    end
    isempty(onsite) || pushfirst!(layers, onsite)
    return layers
end

"""
    trotter_gates(H, s, z; order = 2)

Build one Trotter step for `exp(z * H)` using the physical indices `s = siteinds(ψ)`.
Pass `-im * dt` for real time or `-dτ` for imaginary time. The returned tensor gates
can be reused with [`apply_gates`](@ref) or [`apply_gates_full_update`](@ref).

Terms on the same vertex or bond are summed before exponentiation. First order
applies the on-site layer followed by layers of disjoint bonds. Second order
uses a symmetric sweep with a full step on the last layer and half steps elsewhere.
Each participating vertex must have one physical index.
"""
function trotter_gates(H::Hamiltonian, s, z::Number; order::Integer = 2)
    order in (1, 2) || throw(ArgumentError("Trotter order must be 1 or 2."))
    layers = trotter_layers(H, s)
    gates = Tensor[]
    for (k, layer) in enumerate(layers)
        step = order == 2 && k < length(layers) ? z / 2 : z
        append!(gates, (exp(step * h) for h in layer))
    end
    if order == 2 && !isempty(layers)
        for i in (length(gates) - length(last(layers))):-1:1
            push!(gates, gates[i])
        end
    end
    return gates
end
