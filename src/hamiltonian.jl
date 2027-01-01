# Each addition shares the previous terms, so H + term leaves H unchanged in constant time.
const ObservableTerm{V} = Tuple{Vector{String}, Vector{V}, Number}
struct HamiltonianTerm{V}
    observable::ObservableTerm{V}
    previous::Union{Nothing, HamiltonianTerm{V}}
    position::Int
end

"""
    Hamiltonian(g)
    Hamiltonian(model, g; kwargs...)

Build a sum of observables on graph `g`, starting empty or from a named model.
Use `H += (operators, vertices[, coefficient])` or `push!(H, term)` to add a term.
Read `H.terms` for a snapshot in insertion order. The coefficient defaults to one.
For example, `("ZZ", e, J)` uses Pauli matrices
and `(["Sz", "Sz"], e, J)` uses spin operators.

Models accept numbers or functions of the edge (couplings) or vertex (on-site terms).
Each function is evaluated once per edge or vertex when the model is built.

- `"TFI"` adds `J ZᵢZⱼ` on each edge and `hx Xᵢ` on each vertex (both default to 1).
- `"XYZ"` couples the three spin components with `Jx`, `Jy`, `Jz` (all default to 1).
- `"XXZ"` uses `Jx = Jy = J`, `Jz = J * Δ` (both `J` and `Δ` default to 1).
- `"Heisenberg"` uses `Jx = Jy = Jz = J` (default 1).
- `"BoseHubbard"` adds `-J a†ᵢaⱼ` and its Hermitian conjugate on each edge and
  `U Nᵢ(Nᵢ - 1)/2 - μ Nᵢ` on each vertex (`J = 1`, `U = μ = 0` by default).
- `"SpinlessFermions"` adds `-t c†ᵢcⱼ` and its Hermitian conjugate and `V NᵢNⱼ` on each edge and
  `-μ Nᵢ` on each vertex, for `"Fermion"` sites (`t = 1`, `V = μ = 0` by default).
- `"Hubbard"` adds `-t c†ᵢσcⱼσ` and its Hermitian conjugate for both spins on each edge and
  `U N↑ᵢN↓ᵢ - μ Nᵢ` on each vertex, for `"Electron"` sites (`t = 1`, `U = μ = 0` by default).
"""
mutable struct Hamiltonian{V}
    const graph::Graph{V}
    tail::Union{Nothing, HamiltonianTerm{V}}
end
Hamiltonian(g::Graph) = Hamiltonian(g, nothing)
graph(H::Hamiltonian) = H.graph
Base.length(H::Hamiltonian) = isnothing(H.tail) ? 0 : H.tail.position
Base.isempty(H::Hamiltonian) = isnothing(H.tail)
Base.show(io::IO, H::Hamiltonian) = print(io, "Hamiltonian with ", length(H), " terms on ", nvertices(graph(H)), " sites")

function Base.push!(H::Hamiltonian{V}, term::Tuple) where {V}
    length(term) in (2, 3) || throw(ArgumentError("Expected (operators, vertices[, coefficient])."))
    names, vs, c = collectobservable(term, graph(H))
    isempty(vs) && throw(ArgumentError("A Hamiltonian term needs at least one vertex."))
    c isa Number || throw(ArgumentError("Expected a numerical coefficient."))
    iszero(c) && return H
    H.tail = HamiltonianTerm{V}((copy(names), vs, c), H.tail, length(H) + 1)
    return H
end

Base.copy(H::Hamiltonian) = Hamiltonian(graph(H), H.tail)
Base.:+(H::Hamiltonian, term::Tuple) = push!(copy(H), term)

# Internal batches can reuse the stored vectors. A public snapshot must not let
# edits to an operator name or vertex change H or a sum built from it.
function observables(H::Hamiltonian{V}; snapshot = false) where {V}
    out = Vector{ObservableTerm{V}}(undef, length(H))
    t = H.tail
    while !isnothing(t)
        names, vs, c = t.observable
        out[t.position] = snapshot ? (copy(names), copy(vs), c) : t.observable
        t = t.previous
    end
    return out
end

Base.propertynames(::Hamiltonian, private::Bool = false) = private ? (:graph, :terms, :tail) : (:graph, :terms)
Base.getproperty(H::Hamiltonian, name::Symbol) = name === :terms ? observables(H; snapshot = true) : getfield(H, name)

function Hamiltonian(model::AbstractString, g::Graph; kwargs...)
    name = lowercase(model)
    name == "tfi" && return ising_hamiltonian(g; kwargs...)
    name == "xyz" && return xyz_hamiltonian(g; kwargs...)
    name == "xxz" && return xxz_hamiltonian(g; kwargs...)
    name == "heisenberg" && return heisenberg_hamiltonian(g; kwargs...)
    name == "bosehubbard" && return bose_hubbard_hamiltonian(g; kwargs...)
    name == "spinlessfermions" && return spinless_fermion_hamiltonian(g; kwargs...)
    name == "hubbard" && return hubbard_hamiltonian(g; kwargs...)
    throw(ArgumentError("Unknown Hamiltonian '$model'. Choose TFI, XYZ, XXZ, Heisenberg, BoseHubbard, SpinlessFermions or Hubbard."))
end

coupling(c::Number, x) = c
coupling(f, x) = f(x)

function ising_hamiltonian(g; J = 1, hx = 1)
    H = Hamiltonian(g)
    for e in edges(g)
        push!(H, ("ZZ", e, coupling(J, e)))
    end
    for v in vertices(g)
        push!(H, ("X", v, coupling(hx, v)))
    end
    return H
end

function exchange_hamiltonian(couplings, g)
    H = Hamiltonian(g)
    for e in edges(g)
        for (name, c) in zip(("Sx", "Sy", "Sz"), couplings(e))
            push!(H, ([name, name], e, c))
        end
    end
    return H
end

xyz_hamiltonian(g; Jx = 1, Jy = 1, Jz = 1) =
    exchange_hamiltonian(e -> (coupling(Jx, e), coupling(Jy, e), coupling(Jz, e)), g)
heisenberg_hamiltonian(g; J = 1) = xxz_hamiltonian(g; J)

function xxz_hamiltonian(g; J = 1, Δ = 1)
    return exchange_hamiltonian(g) do e
        j = coupling(J, e)
        (j, j, j * coupling(Δ, e))
    end
end

function bose_hubbard_hamiltonian(g; J = 1, U = 0, μ = 0)
    H = Hamiltonian(g)
    for e in edges(g)
        j = coupling(J, e)
        push!(H, (["Adag", "A"], e, -j))
        push!(H, (["A", "Adag"], e, -conj(j)))
    end
    for v in vertices(g)
        u = coupling(U, v) / 2
        push!(H, ("N²", v, u))
        push!(H, ("N", v, -u - coupling(μ, v)))
    end
    return H
end

function add_hopping!(H, e, t, create, annihilate)
    push!(H, ([create, annihilate], [src(e), dst(e)], -t))
    push!(H, ([create, annihilate], [dst(e), src(e)], -conj(t)))
    return H
end

function spinless_fermion_hamiltonian(g; t = 1, V = 0, μ = 0)
    H = Hamiltonian(g)
    for e in edges(g)
        add_hopping!(H, e, coupling(t, e), "Cdag", "C")
        push!(H, (["N", "N"], e, coupling(V, e)))
    end
    for v in vertices(g)
        push!(H, ("N", v, -coupling(μ, v)))
    end
    return H
end

function hubbard_hamiltonian(g; t = 1, U = 0, μ = 0)
    H = Hamiltonian(g)
    for e in edges(g)
        hopping = coupling(t, e)
        for σ in ("up", "dn")
            add_hopping!(H, e, hopping, "Cdag$σ", "C$σ")
        end
    end
    for v in vertices(g)
        push!(H, ("NupNdn", v, coupling(U, v)))
        push!(H, ("N", v, -coupling(μ, v)))
    end
    return H
end

function expect(alg::Algorithm, ψ::Union{TensorNetworkState, AbstractBeliefPropagationCache}, H::Hamiltonian; kwargs...)
    isempty(H) && return zero(scalartype(ψ))
    return sum(expect(alg, ψ, observables(H); kwargs...))
end

# A boundary MPS can only measure terms within one partition. Use the first
# bond's direction for single-site terms so a chain needs just one sweep.
function expect(alg::Algorithm"boundarymps", ψ::TensorNetworkState, H::Hamiltonian; partition_by = nothing, kwargs...)
    obs = observables(H)
    isempty(obs) && return zero(scalartype(ψ))
    if isnothing(partition_by)
        firstbond = findfirst(o -> length(o[2]) > 1, obs)
        partition_by = isnothing(firstbond) ? "row" : boundarymps_partitioning([obs[firstbond][2]])
    end
    axis = partition_by == "row" ? first : last
    batches = group_by(o -> allequal(axis.(o[2])), obs)
    return sum(pairs(batches)) do (aligned, batch)
        aligned && return sum(expect(alg, ψ, batch; partition_by, kwargs...))
        sum(expect(alg, ψ, batch; kwargs...))
    end
end

# Reuse a supplied cache for every term it covers. Build the other direction only if needed.
function expect(alg::Algorithm"boundarymps", cache::BoundaryMPSCache, H::Hamiltonian; kwargs...)
    isempty(H) && return zero(scalartype(cache))
    batches = group_by(o -> allequal(partitions(cache, o[2])), observables(H))
    return sum(pairs(batches)) do (covered, batch)
        covered && return sum(expect(alg, cache, batch; kwargs...))
        sum(expect(alg, network(cache), batch; env_maxdim = env_maxdim(cache), gauge_state = false, kwargs...))
    end
end

# Build the product in the supplied vertex order. Only the key is undirected.
function local_hamiltonians(g::Graph{V}, obs, s) where {V}
    # Sum matrices: single terms such as XX can break a symmetry that the whole bond respects.
    onsite = Dictionary{V, Matrix}()
    bonds = Dictionary{Edge{V}, Matrix}()
    for (names, vs, c) in obs
        if length(vs) == 1
            blocks, key = onsite, only(vs)
        elseif length(vs) == 2 && has_edge(g, vs...)
            blocks, key = bonds, ordered_edge(g, vs...)
        else
            throw(ArgumentError("Trotter gates require a single vertex or two neighbours, got $vs."))
        end
        ends = length(vs) == 1 ? vs : [src(key), dst(key)]
        factors = [op_matrix(name, only(s[v])) for (name, v) in zip(names, vs)]
        h = Matrix(c * product_matrix(factors, [findfirst(==(v), ends) for v in vs], [only(s[v]) for v in ends]))
        set!(blocks, key, haskey(blocks, key) ? blocks[key] + h : h)
    end
    # Even an identity gate can truncate a bond during application.
    filter!(!iszero, onsite)
    filter!(!iszero, bonds)
    sites(v) = only(s[v])
    T = tensor_type(s)
    return Dictionary{V, T}(keys(onsite), [operator_tensor(m, [sites(v)]) for (v, m) in pairs(onsite)]),
        Dictionary{Edge{V}, T}(keys(bonds), [operator_tensor(m, [sites(src(e)), sites(dst(e))]) for (e, m) in pairs(bonds)])
end

# Sufficient for commutation: every bond uses the same operator at each shared site.
function commuting_bonds(obs::Vector{ObservableTerm{V}}) where {V}
    operators = Dict{V, String}()
    for (names, vs, _) in obs
        length(vs) == 2 || continue
        for (v, name) in zip(vs, names)
            get!(operators, v, name) == name || return false
        end
    end
    return true
end

function trotter_layers(g, onsite, bonds, edge_groups)
    groups = isnothing(edge_groups) ? edge_coloring(g, keys(bonds)) :
        restrict_edge_coloring(g, edge_groups, keys(bonds))
    layers = [[bonds[e] for e in group] for group in groups]
    isempty(onsite) || pushfirst!(layers, collect(onsite))
    return layers
end

"""
    trotter_gates(H, s, z; order = 2, edge_groups = nothing)

Build one step for `exp(z * H)` using `s = siteinds(ψ)`. Pass `-im * dt` for real time
or `-dτ` for imaginary time. Reuse the gates with [`apply_gates`](@ref) or
[`apply_gates_full_update`](@ref).

Terms on each site or bond are summed before exponentiation. By default, only
active bonds are coloured with `edge_coloring`. To choose a grouping, pass
`edge_groups = edge_coloring(g, k)`. Each active bond must appear exactly once.

First order applies the on-site layer then the bond layers. Second order takes
half steps around a full central step. When all bonds use the same operator at
each shared site (e.g. ZZ), every bond gets one full step. Each participating
vertex must have one physical index.
"""
function trotter_gates(H::Hamiltonian, s, z::Number; order::Integer = 2, edge_groups = nothing)
    order in (1, 2) || throw(ArgumentError("Trotter order must be 1 or 2."))
    iszero(z) && return tensor_type(s)[]
    obs = observables(H)
    onsite, bonds = local_hamiltonians(graph(H), obs, s)
    layers = trotter_layers(graph(H), onsite, bonds, edge_groups)
    if order == 1 || length(layers) <= 1
        return [exp(z * h) for layer in layers for h in layer]
    end

    # Commuting bonds share the central full step, in colour order.
    first_full = length(layers)
    if commuting_bonds(obs)
        first_full = isempty(onsite) ? 1 : 2
    end
    half = tensor_type(s)[exp((z / 2) * h) for layer in layers[1:(first_full - 1)] for h in layer]
    middle = [exp(z * h) for layer in layers[first_full:end] for h in layer]
    return [half; middle; reverse(half)]
end
