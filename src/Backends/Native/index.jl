"""
    Index(d; tags = "")

A leg of dimension `d`. A graded leg also has `sectors`, the charges of its basis states, and an
arrow: its charge flows out of a tensor if `out`, else into it. The entries of a tensor vanish unless
the charge flowing out equals the charge flowing in, and a contraction joins an outward leg to an
inward one. Neither the sectors nor the arrow take part in comparing indices.
"""
struct Index
    id::UInt64
    plev::Int
    dim::Int
    tags::Vector{Symbol}
    sectors::Union{Nothing, Sectors}
    out::Bool
end
Index(id::UInt64, plev::Int, dim::Int, tags::Vector{Symbol}) = Index(id, plev, dim, tags, nothing, true)

const NO_TAGS = Symbol[]
parse_tags(ts::Vector{Symbol}) = ts
parse_tags(s::AbstractString) = isempty(s) ? NO_TAGS : [Symbol(strip(t)) for t in split(s, ',')]

const ID_RNG = Random.RandomDevice()

function Index(d::Integer; tags = NO_TAGS)
    d > 0 || throw(ArgumentError("Index dimension must be positive, got $d."))
    return Index(rand(ID_RNG, UInt64), 0, Int(d), parse_tags(tags))
end
Index(d::Integer, tags) = Index(d; tags)
Index(s::Sectors; tags = NO_TAGS, out = true) = Index(rand(ID_RNG, UInt64), 0, sum(s.dims), parse_tags(tags), s, out)

Base.:(==)(i::Index, j::Index) = i.id == j.id && i.plev == j.plev
Base.hash(i::Index, h::UInt) = hash(i.plev, hash(i.id, h))
Base.copy(i::Index) = i
Base.broadcastable(i::Index) = Ref(i)
Base.adjoint(i::Index) = TI.prime(i)

function Base.show(io::IO, i::Index)
    print(io, "(dim=", i.dim, "|id=", i.id % 1000)
    isempty(i.tags) || print(io, "|\"", join(i.tags, ","), "\"")
    if TI.isgraded(i)
        names = [string(from_charge(i.sectors.symmetry, c)) for c in i.sectors.charges]
        print(io, i.out ? "|out " : "|in ", join(("$c:$d" for (c, d) in zip(names, i.sectors.dims)), " "))
    end
    return print(io, ")", "'"^i.plev)
end

with_plev(i::Index, plev) = is_charge_id(i.id) ? i : Index(i.id, plev, i.dim, i.tags, i.sectors, i.out)
with_arrow(i::Index, out::Bool) = i.out == out ? i : Index(i.id, i.plev, i.dim, i.tags, i.sectors, out)

# `charges` lists the charge of every basis state.
function TI.new_index(d::Integer; tags = "", charges = nothing, symmetry = "U1")
    isnothing(charges) && return Index(d; tags)
    d > 0 || throw(ArgumentError("Index dimension must be positive, got $d."))
    length(charges) == d || throw(DimensionMismatch("Got $(length(charges)) charges for an index of dimension $d."))
    return Index(Sectors(NativeBackend.symmetry(symmetry), collect(charges)); tags)
end
TI.dim(i::Index) = i.dim
TI.plev(i::Index) = i.plev
TI.tags(i::Index) = i.tags
TI.isgraded(i::Index) = !isnothing(i.sectors)
TI.same_space(i::Index, j::Index) = i.dim == j.dim && i.sectors == j.sectors && (!TI.isgraded(i) || i.out == j.out)
TI.dag(i::Index) = TI.isgraded(i) ? with_arrow(i, !i.out) : i
TI.prime(i::Index, n::Integer = 1) = with_plev(i, i.plev + n)
TI.noprime(i::Index) = with_plev(i, 0)
TI.sim(i::Index; tags = i.tags) = Index(rand(ID_RNG, UInt64), 0, i.dim, parse_tags(tags), i.sectors, i.out)
TI.ungraded(i::Index) = Index(i.id, i.plev, i.dim, i.tags)
function TI.charges(i::Index)
    s = sectors_of(i, U1)
    return [from_charge(s.symmetry, c) for (c, d) in zip(s.charges, s.dims) for _ in 1:d]
end
TI.symmetry(i::Index) = isnothing(i.sectors) ? nothing : string(i.sectors.symmetry.name)
TI.reduce_charge(name::AbstractString, q) = (s = symmetry(name); from_charge(s, to_charge(s, q)))
TI.is_fermionic(i::Index) = !isnothing(i.sectors) && is_fermionic(i.sectors.symmetry)

# The leg that carries the total charge `n` of a state out of one of its tensors. It has the same
# identity in every state and no primed copy, so bras and kets always share it. The legs that carry the
# charges of projected sites are like it, with identities of their own in the lowest 24 bits.
const CHARGE_ID = 0x5445_4e53_4f00_0000
const CHARGE_LEGS = Threads.Atomic{UInt64}(1)
is_charge_id(id) = id >> 24 == CHARGE_ID >> 24
charge_leg(id, n, s::Symmetry) = Index(id, 0, 1, [:Charge], Sectors(s, [from_charge(s, negate(s, to_charge(s, n)))]), true)
TI.charge_leg(n; symmetry = "U1") = charge_leg(CHARGE_ID, n, NativeBackend.symmetry(symmetry))
function TI.basis_projector(i::Index, k)
    TI.isgraded(i) || return TI.onehot(i => k)
    c = charge_leg(CHARGE_ID + 1 + Threads.atomic_add!(CHARGE_LEGS, UInt64(1)) % 0xfffffe, .-TI.charges(i)[k], i.sectors.symmetry)
    return TI.onehot(TI.dag(i) => k, c => 1)
end
TI.is_charge_leg(i::Index) = is_charge_id(i.id)

# An ungraded leg of a graded tensor is neutral.
sectors_of(i::Index, symmetry) = isnothing(i.sectors) ? neutral_sectors(symmetry, i.dim) : i.sectors

# The number of states of every charge flowing out of `legs`, as floats because it can be huge.
function charge_counts(legs, s::Symmetry)
    counts = Dict{Charge, Float64}(NEUTRAL => 1.0)
    for i in legs
        sectors = sectors_of(i, s)
        next = empty(counts)
        for (c, n) in counts, (q, d) in zip(sectors.charges, sectors.dims)
            k = fuse(s, c, i.out ? q : negate(s, q))
            next[k] = get(next, k, 0.0) + n * d
        end
        counts = next
    end
    return counts
end

function TI.link_index(before, after, maxdim; tags = "", oversample = 1)
    s = first(i for i in Iterators.flatten((before, after)) if TI.isgraded(i)).sectors.symmetry
    left, right = charge_counts(before, s), charge_counts(after, s)
    charges = sort!([c for c in keys(left) if haskey(right, negate(s, c))])
    isempty(charges) && throw(ArgumentError("No charge can flow between these legs."))
    full = [min(left[c], right[negate(s, c)]) for c in charges]
    dims = if sum(full) <= maxdim
        full
    else
        # at least a few states of every charge, so that none is missing from the start
        [min(d, ceil(oversample * maxdim * d / sum(full)) + (oversample > 1 ? 2 : 0)) for d in full]
    end
    return Index(Sectors(s, charges, Int.(dims)); tags)
end

const IndexCollection = Union{AbstractVector{<:Index}, Tuple{Vararg{Index}}}
const IndexLike = Union{Index, IndexCollection}

TI.dim(is::IndexCollection) = prod(i -> i.dim, is; init = 1)
TI.dag(is::IndexCollection) = map(TI.dag, is)
TI.prime(is::IndexCollection, n::Integer = 1) = map(i -> TI.prime(i, n), is)
TI.noprime(is::IndexCollection) = map(TI.noprime, is)
TI.sim(is::IndexCollection; kwargs...) = map(i -> TI.sim(i; kwargs...), is)
