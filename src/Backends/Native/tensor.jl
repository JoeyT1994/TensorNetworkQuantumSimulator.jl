"""
    Tensor(data, legs)

A tensor with its entries in one flat vector `data`: all of them, column-major in the order of
`legs`, or if a leg is graded the blocks that conserve charge, as its `layout` says. The rank,
element type and storage are run-time properties: the tensors of a network vary in all three, and the
work on `data` is dispatched on its type once per operation.

Operations return new tensors, which can share `data` with their input when only the legs change.
"""
struct Tensor
    data::AbstractVector
    legs::Vector{Index}
    layout::Union{Nothing, Layout}
    function Tensor(data::AbstractVector, legs::Vector{Index}, l::Union{Nothing, Layout} = layout(legs))
        length(data) == entry_count(l, legs) ||
            throw(DimensionMismatch("Got $(length(data)) entries for indices of dimensions $(TI.dim.(legs))."))
        allunique(legs) || throw(ArgumentError("Repeated index in $legs."))
        return new(data, legs, l)
    end
end
entry_count(::Nothing, legs) = TI.dim(legs)
entry_count(l::Layout, legs) = l.length

const TensorOrIndex = Union{Tensor, IndexLike}

leg_vector(is::Vector{Index}) = is
leg_vector(is) = collect(Index, is)
leg_dims(is) = Int[i.dim for i in is]
# The same entries on legs with the same spaces, or in the storage `data`.
same_data(t::Tensor, legs) = Tensor(t.data, legs, t.layout)
with_data(t::Tensor, data) = Tensor(data, t.legs, t.layout)

Base.eltype(t::Tensor) = eltype(t.data)
Base.ndims(t::Tensor) = length(t.legs)
Base.size(t::Tensor) = Tuple(leg_dims(t.legs))
Base.length(t::Tensor) = length(t.data)
Base.sizeof(t::Tensor) = sizeof(t.data)
Base.copy(t::Tensor) = Tensor(copy(t.data), copy(t.legs), t.layout)

function Base.show(io::IO, t::Tensor)
    print(io, "Tensor{", eltype(t), "} on ")
    return isempty(t.legs) ? print(io, "no indices") : join(io, t.legs, " ")
end

# Construction. `from_array` copies, `wrap_array` takes ownership of the array.
function TI.from_array(A::AbstractArray, legs::IndexCollection)
    data = eltype(A) <: Integer ? similar(A, float(eltype(A)), length(A)) : similar(A, length(A))
    return tensor_of_entries(copyto!(data, A), leg_vector(legs))
end
# As a matrix: `TI.matrix(t, outs, ins)` returns it.
TI.from_array(A::AbstractArray, outs::IndexCollection, ins::IndexCollection) =
    column_signs(TI.from_array(A, Index[outs..., TI.dag(ins)...]), length(outs))
function TI.from_matrix(M::AbstractMatrix, outs, ins)
    legs = Index[outs..., TI.dag(collect(Index, ins))...]
    l = layout(legs)
    isnothing(l) && return Tensor(vec(copy(M)), legs, l)
    length(M) == TI.dim(legs) || throw(DimensionMismatch("Got $(length(M)) entries for indices of dimensions $(TI.dim.(legs))."))
    return column_signs(Tensor(to_a!(similar(M, l.length), vec(M), expansion(l)), legs, l), length(outs))
end
TI.wrap_array(A::AbstractArray, legs::IndexCollection) = tensor_of_entries(vec(A), leg_vector(legs))

# `data` lists every entry. On graded legs those that break the symmetry have to be zero.
function tensor_of_entries(data::AbstractVector, legs::Vector{Index})
    l = layout(legs)
    isnothing(l) && return Tensor(data, legs, l)
    length(data) == TI.dim(legs) || throw(DimensionMismatch("Got $(length(data)) entries for indices of dimensions $(TI.dim.(legs))."))
    blocks = to_a!(similar(data, l.length), data, expansion(l))
    T = real(float(eltype(data)))
    lost = LinearAlgebra.norm(data - to_b!(fill!(similar(data), 0), blocks, expansion(l)))
    lost <= 1000 * eps(T) * LinearAlgebra.norm(data) ||
        throw(ArgumentError("These entries break the symmetry of the indices $legs: the part that does not conserve charge has norm $lost."))
    return Tensor(blocks, legs, l)
end

TI.random_tensor(rng::Random.AbstractRNG, elt::Type, is::IndexCollection) =
    (legs = collect(Index, is); Tensor(randn(rng, elt, entry_count(layout(legs), legs)), legs))
TI.random_tensor(elt::Type, is::IndexCollection) = TI.random_tensor(Random.default_rng(), elt, is)

function TI.onehot(elt::Type, ps::Pair{<:Index}...)
    legs = Index[first(p) for p in ps]
    data = zeros(elt, TI.dim(legs))
    k, stride = 1, 1
    for (i, n) in ps
        1 <= n <= i.dim || throw(BoundsError(1:(i.dim), n))
        k += (n - 1) * stride
        stride *= i.dim
    end
    data[k] = one(elt)
    return tensor_of_entries(data, legs)
end
TI.onehot(ps::Pair{<:Index}...) = TI.onehot(Float64, ps...)

flatten_legs(xs...) = foldl((acc, x) -> x isa Index ? push!(acc, x) : append!(acc, flatten_legs(x...)), xs; init = Index[])

# Two graded legs are joined through the states that conserve charge: the k-th of each charge on one
# leg goes with the k-th on the other. For a leg and its dual that is the identity.
function TI.delta(elt::Type{<:Number}, xs...)
    legs = flatten_legs(xs...)
    length(legs) == 2 && any(TI.isgraded, legs) && return pairing(elt, legs...)
    data = zeros(elt, TI.dim(legs))
    step = diagonal_step(legs)
    data[range(1; step, length = diagonal_length(legs))] .= one(elt)
    return tensor_of_entries(data, legs)
end
function pairing(elt, i::Index, j::Index)
    legs = Index[i, j]
    l = layout(legs)
    charges((s, out)) = [flow(l.symmetry, (s, out), k) for k in eachindex(s.charges) for _ in 1:s.dims[k]]
    free = Dict{Charge, Vector{Int}}()
    for (b, c) in enumerate(charges(l.kinds[2]))
        push!(get!(() -> Int[], free, negate(l.symmetry, c)), b)
    end
    data = zeros(elt, i.dim * j.dim)
    for (a, c) in enumerate(charges(l.kinds[1]))
        partners = get(() -> Int[], free, c)
        isempty(partners) || (data[a + i.dim * (popfirst!(partners) - 1)] = one(elt))
    end
    t = tensor_of_entries(data, legs)
    return is_reversed_map(t) ? with_signs(t, :reverse, [1, 2]) : t
end
# With fermions, an identity from an inward leg to an outward one has positive entries only if the
# outward leg comes first.
is_reversed_map(t::Tensor) = is_fermionic(t.layout.symmetry) && !t.layout.kinds[1][2] && t.layout.kinds[2][2]
TI.delta(xs::IndexLike...) = TI.delta(Float64, xs...)
TI.dense(t::Tensor) = t
TI.ungraded(t::Tensor) = isnothing(t.layout) ? t : Tensor(all_entries(t), Index[TI.ungraded(i) for i in t.legs])

# The diagonal of the flat data: the number of its entries and the distance between them.
diagonal_length(legs) = isempty(legs) ? 1 : minimum(i -> i.dim, legs)
diagonal_step(legs) = max(1, sum(cumprod([1; leg_dims(legs)[1:(end - 1)]]); init = 0))
diagonal_range(t::Tensor) = range(1; step = diagonal_step(t.legs), length = diagonal_length(t.legs))
# In the blocks of a graded tensor: which diagonal entries are stored, and where.
function stored_diagonal(t::Tensor)
    e = expansion(t.layout)
    place = to_b!(zeros(Int, e.b_length), collect(1:(e.a_length)), e)[diagonal_range(t)]
    kept = findall(!iszero, place)
    return kept, place[kept]
end
# The diagonal is that of the map between the two legs, in units of the identity.
diagonal_signs(t::Tensor) = ndims(t) == 2 && !isnothing(t.layout) && is_reversed_map(t)

function TI.map_diag(f::Function, t::Tensor)
    if diagonal_signs(t)
        d = TI.map_diag(f, permuted(t, reverse(t.legs)))
        return permuted(d, t.legs)
    end
    r = isnothing(t.layout) ? diagonal_range(t) : last(stored_diagonal(t))
    d = f.(t.data[r])
    data = eltype(d) == eltype(t) ? copy(t.data) : convert.(promote_type(eltype(d), eltype(t)), t.data)
    data[r] .= d
    return with_data(t, data)
end

function TI.diagonal(t::Tensor)
    ndims(t) == 2 || throw(ArgumentError("Expected a two-index tensor."))
    diagonal_signs(t) && return TI.diagonal(permuted(t, reverse(t.legs)))
    d = similar(t.data, diagonal_length(t.legs))    # indexing can fall back to an `Array`
    isnothing(t.layout) && return d .= view(t.data, diagonal_range(t))
    kept, place = stored_diagonal(t)
    fill!(d, 0)
    d[kept] = t.data[place]
    return d
end

# Index queries
legs_of(t::Tensor) = t.legs
legs_of(i::Index) = Index[i]
legs_of(is::IndexCollection) = is
legs_of(is::AbstractVector) = leg_vector(is)
legs_of(::Tuple{}) = NO_LEGS
const NO_LEGS = Index[]

TI.inds(t::Tensor; plev = nothing) = isnothing(plev) ? t.legs : filter(i -> i.plev == plev, t.legs)
TI.dim(t::Tensor) = TI.dim(t.legs)
TI.commoninds(a::TensorOrIndex, b) = (lb = legs_of(b); Index[i for i in legs_of(a) if i in lb])
TI.hascommoninds(a::TensorOrIndex, b) = (lb = legs_of(b); any(in(lb), legs_of(a)))
TI.uniqueinds(a::TensorOrIndex, bs...) = Index[i for i in legs_of(a) if !any(b -> i in legs_of(b), bs)]
TI.noncommoninds(a::TensorOrIndex, b) = append!(TI.uniqueinds(a, b), i for i in legs_of(b) if !(i in legs_of(a)))
TI.unioninds(a::TensorOrIndex, bs...) = unique!(reduce(append!, map(legs_of, bs); init = collect(Index, legs_of(a))))
first_or_nothing(is) = isempty(is) ? nothing : first(is)
TI.commonind(a::TensorOrIndex, b) = first_or_nothing(TI.commoninds(a, b))
TI.noncommonind(a::TensorOrIndex, b) = first_or_nothing(TI.noncommoninds(a, b))

# Changes of legs share the data.
TI.isgraded(t::Tensor) = !isnothing(t.layout)
TI.prime(t::Tensor, n::Integer = 1) = same_data(t, Index[TI.prime(i, n) for i in t.legs])
TI.prime(t::Tensor, is::IndexLike) = (l = legs_of(is); same_data(t, Index[i in l ? TI.prime(i) : i for i in t.legs]))
TI.noprime(t::Tensor) = same_data(t, Index[TI.noprime(i) for i in t.legs])
# The bra has the legs of the ket in the opposite order. They are kept in place here, which with
# fermions costs signs. The adjoint of `t` as a map onto the legs `cod` differs from it by more signs.
TI.dag(t::Tensor) = isnothing(t.layout) ? conj(t) : bra(with_signs(t, :reverse, collect(1:ndims(t))))
TI.dag(t::Tensor, cod) = isnothing(t.layout) ? conj(t) : bra(with_signs(t, :adjoint, leg_places(t, cod)))
bra(t::Tensor) = Tensor(conj(t).data, TI.dag(t.legs))

function with_signs(t::Tensor, kind::Symbol, p::Vector{Int})
    is_fermionic(t.layout.symmetry) || return t
    c = signs(t.layout, kind, p)
    return c.identity ? t : with_data(t, to_b!(similar(t.data), t.data, c))
end
# To and from the entries of a matrix with the legs after the first `nrow` as columns
column_signs(t::Tensor, nrow) = isnothing(t.layout) ? t : with_signs(t, :columns, collect((nrow + 1):ndims(t)))
leg_places(t::Tensor, is) = Int[k for (k, i) in enumerate(t.legs) if i in legs_of(is)]

# The parity of `is`
TI.twist(t::Tensor, is) = isnothing(t.layout) ? t : with_signs(t, :twist, leg_places(t, is))
TI.metric_dag(t::Tensor, is; inverse = false) =
    (b = TI.dag(t); isnothing(t.layout) ? b : TI.twist(b, filter(i -> i in is && i.out == inverse, b.legs)))
TI.outward(t::Tensor, is) = filter(i -> i in legs_of(is) && i.out && TI.isgraded(i), t.legs)
TI.gram(t::Tensor) = isnothing(t.layout) ? t : TI.twist(t, TI.outward(t, TI.inds(t; plev = 0)))
TI.is_fermionic(t::Tensor) = !isnothing(t.layout) && is_fermionic(t.layout.symmetry)

TI.replaceind(t::Tensor, i::Index, j::Index) = TI.replaceinds(t, (i,), (j,))
TI.replaceind(t::Tensor, p::Pair) = TI.replaceind(t, p...)
TI.replaceinds(t::Tensor, p::Pair) = TI.replaceinds(t, p...)
function TI.replaceinds(t::Tensor, from, to)
    from, to = legs_of(from), legs_of(to)
    length(from) == length(to) || throw(ArgumentError("Cannot replace $(length(from)) indices by $(length(to))."))
    legs = map(t.legs) do i
        k = findfirst(==(i), from)
        isnothing(k) && return i
        to[k].dim == i.dim && to[k].sectors == i.sectors || throw(DimensionMismatch("Cannot replace $i by $(to[k])."))
        return with_arrow(to[k], i.out)     # the arrow belongs to the tensor's slot
    end
    return same_data(t, legs)
end

# Entries in a given leg order
function leg_positions(t::Tensor, is)
    length(is) == ndims(t) || throw(ArgumentError("Expected every index of $t once, got $(collect(is))."))
    return Int[something(findfirst(==(i), t.legs), 0) for i in is]
end

# The flat data in the leg order `is`, aliasing `t` if that is its own order.
function permuted_data(t::Tensor, is)
    p = leg_positions(t, is)
    isperm(p) || throw(ArgumentError("The indices $(collect(is)) are not those of $t."))
    is_identity(p) && return t.data
    isnothing(t.layout) && return permute(t.data, leg_dims(t.legs), p)
    return to_b!(similar(t.data), t.data, permutation(t.layout, p))
end
# The data of `t` for adding it to a tensor with legs `is`
function aligned_data(t::Tensor, is)
    all(i -> any(j -> i == j && i.sectors == j.sectors && (isnothing(i.sectors) || i.out == j.out), is), t.legs) ||
        throw(ArgumentError("The indices $(collect(is)) are not those of $t."))
    return permuted_data(t, is)
end

permuted(t::Tensor, is) = (p = leg_positions(t, is); Tensor(permuted_data(t, is), t.legs[p]))

# Every entry in the leg order `is`, the zeros between the blocks included.
all_entries(t::Tensor) = isnothing(t.layout) ? t.data : to_b!(fill!(similar(t.data, TI.dim(t)), 0), t.data, expansion(t.layout))
all_entries(t::Tensor, is) = isnothing(t.layout) ? permuted_data(t, is) :
    all_entries(permuted(t, is))

TI.array(t::Tensor) = reshape(all_entries(t), size(t))
TI.array(t::Tensor, is::Index...) = reshape(all_entries(t, is), map(i -> i.dim, is))
TI.matrix(t::Tensor, rows::IndexCollection, cols::IndexCollection) =
    reshape(isnothing(t.layout) ? permuted_data(t, Index[rows..., cols...]) :
        all_entries(column_signs(permuted(t, Index[rows..., cols...]), length(rows))), TI.dim(rows), TI.dim(cols))

TI.scalartype(t::Tensor) = eltype(t)
TI.datatype(t::Tensor) = typeof(t.data)
function TI.scalar(t::Tensor)
    all(i -> i.dim == 1, t.legs) || throw(DimensionMismatch("Expected a single entry, got $t."))
    return isempty(t.data) ? zero(eltype(t)) : only(TI.to_cpu(t.data))
end
Base.getindex(t::Tensor) = TI.scalar(t)
Base.getindex(t::Tensor, k::Integer...) = TI.array(t)[k...]

Adapt.adapt_structure(to, t::Tensor) = with_data(t, adapt(to, t.data))
Adapt.adapt_structure(::Type{T}, t::Tensor) where {T <: Number} =
    eltype(t) == T ? t : with_data(t, convert.(T, t.data))
TI.to_cpu(t::Tensor, ::Type{T} = eltype(t)) where {T} = with_data(t, convert(Vector{T}, TI.to_cpu(t.data)))

# Vector-space operations
Base.:*(t::Tensor, x::Number) = with_data(t, t.data .* x)
Base.:*(x::Number, t::Tensor) = t * x
Base.:/(t::Tensor, x::Number) = with_data(t, t.data ./ x)
Base.:-(t::Tensor) = with_data(t, -t.data)
Base.:+(a::Tensor, b::Tensor) = with_data(a, a.data .+ aligned_data(b, a.legs))
Base.:-(a::Tensor, b::Tensor) = with_data(a, a.data .- aligned_data(b, a.legs))
Base.conj(t::Tensor) = eltype(t) <: Real ? t : with_data(t, conj.(t.data))
Base.real(t::Tensor) = with_data(t, real.(t.data))
Base.imag(t::Tensor) = with_data(t, imag.(t.data))
Base.iszero(t::Tensor) = iszero(t.data)
Base.sum(t::Tensor) = sum(t.data)
Base.:(==)(a::Tensor, b::Tensor) = issetequal(a.legs, b.legs) && a.data == aligned_data(b, a.legs)
Base.hash(t::Tensor, h::UInt) = hash(Set(t.legs), h)
# The trace of an operator, over every pair (i′, i) of its legs.
function LinearAlgebra.tr(t::Tensor)
    cols = TI.inds(t; plev = 0)
    return LinearAlgebra.tr(TI.matrix(t, TI.prime(cols), cols))
end
LinearAlgebra.norm(t::Tensor) = LinearAlgebra.norm(t.data)
LinearAlgebra.normalize(t::Tensor) = t / LinearAlgebra.norm(t)
LinearAlgebra.dot(a::Tensor, b::Tensor) = LinearAlgebra.dot(a.data, aligned_data(b, a.legs))
TI.inner(a::Tensor, b::Tensor) = LinearAlgebra.dot(a, b)

function Base.isapprox(a::Tensor, b::Tensor; atol::Real = 0, rtol::Real = Base.rtoldefault(eltype(a), eltype(b), atol))
    issetequal(a.legs, b.legs) || throw(ArgumentError("Cannot compare $a with $b."))
    return LinearAlgebra.norm(a - b) <= max(atol, rtol * max(LinearAlgebra.norm(a), LinearAlgebra.norm(b)))
end

# Broadcasting acts on every stored entry, with every tensor in the leg order of the first.
struct TensorStyle <: Base.BroadcastStyle end
Base.BroadcastStyle(::Type{Tensor}) = TensorStyle()
Base.BroadcastStyle(s::TensorStyle, ::Base.Broadcast.DefaultArrayStyle{0}) = s
Base.broadcastable(t::Tensor) = t
function Base.Broadcast.broadcasted(::TensorStyle, f, args...)
    t = args[findfirst(a -> a isa Tensor, args)]
    return with_data(t, broadcast(f, map(a -> a isa Tensor ? aligned_data(a, t.legs) : a, args)...))
end

# Fusing legs into one is a change of shape, so a combiner stores no entries. Contracting it with a
# tensor that has the fused leg splits that leg again. The fused leg of graded ones has a sector for
# every choice of theirs, so the blocks do not change either. Its arrow is outward on a tensor whose
# legs have the arrows of the combiner's, and inward if they are all reversed. For fermions the legs of
# the inward one are fused backwards and with signs, so that the two still contract to the same value.
struct Combiner
    legs::Vector{Index}
    fused::Index
end
TI.combiner(is::Union{Index, AbstractVector, Tuple}...; tags = "CMB,Link") =
    (legs = flatten_legs(is...); Combiner(legs, fused_leg(legs, tags)))
function fused_leg(legs, tags)
    l = layout(legs)
    isnothing(l) && return Index(TI.dim(legs); tags)
    charges, dims = Charge[], Int[]
    each_combination(l.kinds, l.symmetry) do _, charge, d
        push!(charges, charge)
        push!(dims, d)
    end
    return Index(Sectors(l.symmetry, charges, dims); tags)
end
# Whether the legs of `t` have the arrows of the combiner's (true) or the opposite ones.
function same_arrows(C::Combiner, t::Tensor)
    same = [i.out == t.legs[findfirst(==(i), t.legs)].out for i in C.legs if TI.isgraded(i)]
    allequal(same) || throw(ArgumentError("Some arrows of $t agree with those of $(C.legs), but not all."))
    return isempty(same) || first(same)
end
TI.combinedind(C::Combiner) = C.fused
TI.dag(C::Combiner) = C             # it takes its arrows from the tensor
Adapt.adapt_structure(to, C::Combiner) = C
Base.broadcastable(C::Combiner) = Ref(C)
Base.:*(C::Combiner, t::Tensor) = t * C
function Base.:*(t::Tensor, C::Combiner)
    k = findfirst(==(C.fused), t.legs)
    if !isnothing(k)
        out = t.legs[k].out
        split = Tensor(t.data, Index[t.legs[1:(k - 1)]; out ? C.legs : TI.dag(C.legs); t.legs[(k + 1):end]])
        return out || isnothing(split.layout) ? split : with_signs(split, :columns, collect(k .+ eachindex(C.legs) .- 1))
    end
    rest = TI.uniqueinds(t, C.legs)
    out = same_arrows(C, t)
    out || (t = with_signs(permuted(t, Index[C.legs; rest]), :columns, collect(eachindex(C.legs))))
    return Tensor(permuted_data(t, Index[C.legs; rest]), Index[with_arrow(C.fused, out); rest])
end

# Direct sums: the blocks of `a` and `b` are placed diagonally along the summed legs.
# The sum has the arrow of `i`, and the sectors of both one after the other.
function TI.directsum(i::Index, j::Index; tags = "")
    TI.isgraded(i) || TI.isgraded(j) || return Index(i.dim + j.dim; tags)
    symmetry = (TI.isgraded(i) ? i : j).sectors.symmetry
    a, b = sectors_of(i, symmetry), sectors_of(j, symmetry)
    a.symmetry == b.symmetry || throw(ArgumentError("Cannot sum indices with different symmetries."))
    TI.isgraded(i) && TI.isgraded(j) && i.out != j.out && (b = negate(b))
    return Index(Sectors(symmetry, [a.charges; b.charges], [a.dims; b.dims]); tags, out = TI.isgraded(i) ? i.out : j.out)
end
function TI.directsum(p::Pair{Tensor, Index}, q::Pair{Tensor, Index}; tags = "sum")
    s = TI.directsum(last(p), last(q); tags)
    return TI.directsum((s,), first(p) => (last(p),), first(q) => (last(q),)), s
end
function TI.directsum(news, (a, is)::Pair{Tensor}, (b, js)::Pair{Tensor}; tags = nothing)
    rest = TI.uniqueinds(a, is)
    issetequal(rest, TI.uniqueinds(b, js)) || throw(ArgumentError("The indices that are not summed must agree."))
    all(((s, i, j),) -> s.dim == i.dim + j.dim, zip(news, is, js)) || throw(DimensionMismatch("Wrong dimension for a summed index."))
    (TI.isgraded(a) || TI.isgraded(b)) && return graded_directsum(rest, news, a, is, b, js)
    legs = Index[rest..., news...]
    data = fill!(similar(a.data, promote_type(eltype(a), eltype(b)), TI.dim(legs)), 0)
    A = reshape(data, Tuple(leg_dims(legs)))
    whole = map(i -> 1:(i.dim), rest)
    copyto!(view(A, whole..., map(i -> 1:(i.dim), is)...), TI.array(a, rest..., is...))
    copyto!(view(A, whole..., map((i, j) -> (i.dim + 1):(i.dim + j.dim), is, js)...), TI.array(b, rest..., js...))
    return Tensor(data, legs)
end

# Every block of `a` and of `b` is a whole block of the sum. Each summed leg takes its arrow from its
# slot, so that the two tensors it joins have opposite ones.
function graded_directsum(rest, news, a, is, b, js)
    slot(t, i) = t.legs[findfirst(==(i), t.legs)]
    summed = map(news, is, js) do s, i, j
        i, j = slot(a, i), slot(b, j)
        with_arrow(s, TI.isgraded(i) ? i.out : TI.isgraded(j) ? j.out : s.out)
    end
    legs = Index[(slot(a, i) for i in rest)..., summed...]
    symmetry = (TI.isgraded(a) ? a : b).layout.symmetry
    l = layout(legs, symmetry)
    data = fill!(similar(a.data, promote_type(eltype(a), eltype(b)), l.length), 0)
    place = Dict(l.blocks[:, k] => k for k in axes(l.blocks, 2))
    shift = zeros(Int, length(legs))
    for (t, ks) in ((a, is), (b, js))
        order = Index[rest..., ks...]
        part = Tensor(permuted_data(t, order), t.legs[leg_positions(t, order)])
        p = layout(part.legs, symmetry)
        for k in axes(p.blocks, 2)
            to = get(place, p.blocks[:, k] .+ shift, nothing)
            n = (k == size(p.blocks, 2) ? p.length : p.offsets[k + 1]) - p.offsets[k]
            isnothing(to) && throw(ArgumentError("The arrows of the summed indices disagree between $a and $b."))
            copyto!(data, l.offsets[to] + 1, part.data, p.offsets[k] + 1, n)
        end
        shift[(length(rest) + 1):end] .= [length(sectors_of(i, symmetry).charges) for i in is]
    end
    return Tensor(data, legs)
end
