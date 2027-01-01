# Networks whose tensors are ITensors. Contractions, SVD, QR and eigendecompositions all run in ITensors.
module TensorNetworkQuantumSimulatorITensorsExt

import ITensors as IT
import LinearAlgebra
import TensorNetworkQuantumSimulator as TN
using Adapt: adapt
using ITensors: ITensor
using ITensors.NDTensors: NDTensors
using Random: AbstractRNG, default_rng
const TI = TN.TensorInterface

const DenseIndex = IT.Index{Int}
const Indices = Union{AbstractVector{<:IT.Index}, Tuple{IT.Index, Vararg{IT.Index}}}
const Labelled = Union{ITensor, IT.Index, Indices}

TN.is_tensor(::ITensor) = true
TN.tensor_type(::Type{<:IT.Index}) = ITensor
TN.index_type(::Type{ITensor}) = DenseIndex
TN.backend_index_type(::Val{:itensor}) = DenseIndex

no_symmetry() = throw(ArgumentError("Symmetries and fermions are not supported with ITensors. Use TNQSTensors for them, the default."))

# Indices
legs(t::ITensor) = legs(IT.inds(t))
legs(i::IT.Index) = legs((i,))
legs(is) = any(i -> i isa IT.Index && IT.hasqns(i), is) ? no_symmetry() : collect(DenseIndex, is)

# Tags are labels only, so those that ITensors cannot hold are left out.
function tag_set(tags)
    names = tags isa AbstractString ? tags : join(tags, ',')
    try
        return IT.TagSet(names)
    catch
        return IT.TagSet("")
    end
end

function TN.fresh_index(::Type{<:IT.Index}, d; tags = "", charges = nothing, symmetry = nothing)
    isnothing(charges) || no_symmetry()
    return IT.Index(Int(d); tags = tag_set(tags))
end
TI.sim(i::IT.Index; tags = nothing) = IT.Index(IT.dim(i); tags = isnothing(tags) ? IT.tags(i) : tag_set(tags))
TI.dim(i::IT.Index) = IT.dim(i)
TI.plev(i::IT.Index) = IT.plev(i)
TI.tags(i::IT.Index) = Symbol.(split(IT.TagSets.tagstring(IT.tags(i)), ','; keepempty = false))
TI.isgraded(i::IT.Index) = IT.hasqns(i) ? no_symmetry() : false
TI.same_space(i::IT.Index, j::IT.Index) = IT.dim(i) == IT.dim(j)
TI.dag(i::IT.Index) = i
TI.prime(i::IT.Index, n::Integer = 1) = IT.prime(i, n)
TI.noprime(i::IT.Index) = IT.noprime(i)

TI.dim(is::Indices) = prod(IT.dim, is; init = 1)
TI.dag(is::Indices) = is
TI.prime(is::Indices, n::Integer = 1) = map(i -> IT.prime(i, n), is)
TI.noprime(is::Indices) = map(IT.noprime, is)
TI.sim(is::Indices; kwargs...) = map(i -> TI.sim(i; kwargs...), is)
TI.directsum(i::IT.Index, j::IT.Index; tags = "") = IT.Index(IT.dim(i) + IT.dim(j); tags = tag_set(tags))

TI.inds(t::ITensor; plev = nothing) = isnothing(plev) ? legs(t) : filter(i -> IT.plev(i) == plev, legs(t))
TI.dim(t::ITensor) = IT.dim(t)
TI.isgraded(t::ITensor) = IT.hasqns(t) ? no_symmetry() : false
TI.commoninds(a::Labelled, b) = (lb = legs(b); filter(in(lb), legs(a)))
TI.hascommoninds(a::Labelled, b) = (lb = legs(b); any(in(lb), legs(a)))
TI.uniqueinds(a::Labelled, bs...) = (lb = map(legs, bs); filter(i -> !any(l -> i in l, lb), legs(a)))
TI.noncommoninds(a::Labelled, b) = [TI.uniqueinds(a, b); filter(!in(legs(a)), legs(b))]
TI.unioninds(a::Labelled, bs...) = unique!(reduce(vcat, map(legs, bs); init = legs(a)))
first_or_nothing(is) = isempty(is) ? nothing : first(is)
TI.commonind(a::Labelled, b) = first_or_nothing(TI.commoninds(a, b))
TI.noncommonind(a::Labelled, b) = first_or_nothing(TI.noncommoninds(a, b))

TI.dag(t::ITensor) = IT.dag(t)
TI.dag(t::ITensor, codomain) = IT.dag(t)
TI.prime(t::ITensor, n::Integer = 1) = IT.prime(t, n)
TI.prime(t::ITensor, is::Union{IT.Index, Indices}) = (l = TI.commoninds(is, t); IT.replaceinds(t, l, TI.prime(l)))
TI.noprime(t::ITensor) = IT.noprime(t)
TI.replaceind(t::ITensor, i::IT.Index, j::IT.Index) = IT.replaceind(t, i, j)
TI.replaceinds(t::ITensor, p::Pair) = TI.replaceinds(t, p...)
TI.replaceinds(t::ITensor, from, to) = IT.replaceinds(t, legs(from), legs(to))

# Construction. Every tensor is stored dense.
from_data(A::AbstractArray, is) = isempty(is) ? ITensor(only(A)) : IT.itensor(reshape(A, Tuple(IT.dim.(is))), is)
float_type(T::Type) = T <: Union{Integer, Rational, Complex{<:Union{Integer, Rational}}} ? float(T) : T
TI.from_array(A::AbstractArray, is::Indices) = from_data(Array{float_type(eltype(A))}(A), legs(is))
TI.from_array(A::AbstractArray, outs::Indices, ins::Indices) = TI.from_array(A, [legs(outs); legs(ins)])
TI.from_matrix(M::AbstractMatrix, outs::Indices, ins::Indices) = TI.from_array(M, outs, ins)
TI.wrap_array(A::AbstractArray, is::Indices) = TI.from_array(A, is)
TI.random_tensor(rng::AbstractRNG, T::Type, is::Indices) = from_data(randn(rng, T, TI.dim(is)), legs(is))
TI.random_tensor(T::Type, is::Indices) = TI.random_tensor(default_rng(), T, is)
TI.onehot(T::Type, p::Pair{<:IT.Index}, ps::Pair{<:IT.Index}...) = IT.dense(IT.onehot(T, p, ps...))
TI.onehot(p::Pair{<:IT.Index}, ps::Pair{<:IT.Index}...) = TI.onehot(Float64, p, ps...)
TI.delta(T::Type{<:Number}, is::AbstractVector{<:IT.Index}) = isempty(is) ? ITensor(one(T)) : IT.dense(IT.delta(T, legs(is)))
TI.delta(is::AbstractVector{<:IT.Index}) = TI.delta(Float64, is)
TI.delta(T::Type{<:Number}, i::IT.Index, is::IT.Index...) = TI.delta(T, [i, is...])
TI.delta(i::IT.Index, is::IT.Index...) = TI.delta(Float64, i, is...)
TI.dense(t::ITensor) = IT.dense(t)
TI.combiner(is::AbstractVector{<:IT.Index}; tags = "CMB,Link") = IT.combiner(legs(is); tags = tag_set(tags))
TI.combinedind(C::ITensor) = IT.combinedind(C)
TI.directsum(news, a::Pair{ITensor}, b::Pair{ITensor}; tags = nothing) = IT.directsum(legs(news), a, b)
function TI.directsum(a::Pair{ITensor, <:IT.Index}, b::Pair{ITensor, <:IT.Index}; tags = "sum")
    s = TI.directsum(last(a), last(b); tags)
    return IT.directsum(s, a, b), s
end

# Entries
TI.scalartype(t::ITensor) = eltype(t)
function TI.datatype(t::ITensor)
    D = NDTensors.datatype(NDTensors.storage(t))
    D <: Array && return D
    D <: Number && return Vector{D}     # a uniform diagonal
    throw(ArgumentError("ITensors are only supported on the CPU, got storage of type $D."))
end
TI.array(t::ITensor) = IT.array(t)
TI.array(t::ITensor, is::IT.Index...) = IT.array(t, is...)
TI.matrix(t::ITensor, rows, cols) = reshape(entries(t, [legs(rows); legs(cols)]), TI.dim(legs(rows)), TI.dim(legs(cols)))
entries(t, is) = isempty(is) ? fill(TI.scalar(t)) : IT.array(t, is...)
TI.scalar(t::ITensor) = TI.dim(t) == 1 ? only(IT.array(t)) : throw(DimensionMismatch("Expected a single entry, got indices $(IT.inds(t))."))
TI.diagonal(t::ITensor) = LinearAlgebra.diag(IT.array(t))
TI.to_cpu(t::ITensor, ::Type{T} = eltype(t)) where {T} = T == eltype(t) ? t : adapt(T, t)
TI.inner(a::ITensor, b::ITensor) = LinearAlgebra.dot(a, b)
function TI.map_diag(f::Function, t::ITensor)
    A = Array(IT.array(t))
    k = LinearAlgebra.diagind(A)
    d = f.(A[k])
    A = Array{promote_type(eltype(d), eltype(A))}(A)
    A[k] = d
    return from_data(A, legs(t))
end

# Contraction
TN.contract(a::ITensor, b::ITensor) = a * b
TN.contract(ts::AbstractVector{ITensor}; sequence = nothing) = contract_nested(ts, something(sequence, eachindex(ts)))
contract_nested(ts, k::Integer) = ts[k]
contract_nested(ts, sequence) = mapreduce(s -> contract_nested(ts, s), *, sequence)
TI.apply(o::ITensor, t::ITensor) = IT.apply(o, t)
TN.vertices(t::ITensor, ψ::TN.TensorNetworkState) = only(TN.gate_supports([t], ψ))
TN.vertices(ts::AbstractVector{ITensor}, ψ::TN.TensorNetworkState) = TN.gate_supports(ts, ψ)

# Factorisations. Truncation follows the same rule as for the other tensors.
split_legs(t, left) = (rows = TI.commoninds(legs(left), t); (rows, TI.uniqueinds(t, rows)))
TN.tensor_qr(t::ITensor, left; tags = "Link,qr") = (rows = first(split_legs(t, left)); F = IT.qr(t, rows; tags = tag_set(tags)); (F[1], F[2]))
TN.reduced_split(t::ITensor, left) = TN.tensor_qr(t, left)
function TN.tensor_eigen(t::ITensor, left = TI.prime(TI.inds(t; plev = 0)), right = TI.inds(t; plev = 0); ishermitian = false, cutoff = nothing)
    F = IT.eigen(t, legs(left), legs(right); ishermitian, cutoff)
    return IT.dense(F.D), F.V
end

# The SVD with the first `rank(s)` singular values kept, and the relative weight discarded
function split_svd(t::ITensor, left, rank)
    rows, cols = split_legs(t, left)
    F = IT.svd(t, rows)
    s = LinearAlgebra.diag(IT.array(F.S, F.u, F.v))
    k, err = rank(s)
    k == length(s) && return F.U, IT.dense(F.S), F.V, F.u, F.v, Float64(err)
    u, v = IT.Index(k; tags = IT.tags(F.u)), IT.Index(k; tags = IT.tags(F.v))
    keep(A) = reshape(A, :, length(s))[:, 1:k]
    U = from_data(keep(IT.array(F.U, rows..., F.u)), [rows; u])
    V = from_data(keep(IT.array(F.V, cols..., F.v)), [cols; v])
    return U, diagonal_tensor(s[1:k], u, v), V, u, v, Float64(err)
end
diagonal_tensor(s, u, v) = from_data(Matrix(LinearAlgebra.Diagonal(s)), [u, v])

# The randomized SVD is a TNQSTensors option. The exact one is always used here.
kept(; maxdim = nothing, cutoff = nothing, mindim = nothing, randomized = false, rng = nothing) =
    s -> TI.kept_singular_values(s, maxdim, cutoff, mindim)
TN.tensor_svd(t::ITensor, left; kwargs...) = split_svd(t, left, kept(; kwargs...))[1:3]
TI.truncated_svd(t::ITensor, left; trunc, randomized = false, rng = nothing) = split_svd(t, left, s -> (TI.kept_count(s, trunc), 0.0))[1:3]

function TI.factorize_svd(t::ITensor, left; ortho = "left", tags = "Link,fact", kwargs...)
    ortho in ("left", "right", "none") || throw(ArgumentError("ortho must be \"left\", \"right\" or \"none\", got $(repr(ortho))."))
    U, S, V, u, v, err = split_svd(t, left, kept(; kwargs...))
    l = IT.Index(IT.dim(u); tags = tag_set(something(tags, "Link,fact")))
    r = TI.sim(l)
    weights(from, to) = IT.replaceinds(ortho == "none" ? TI.map_diag(sqrt, S) : S, [u, v], [from, to])
    L = ortho == "left" ? IT.replaceind(U, u, l) : U * weights(u, l)
    R = ortho == "right" ? IT.replaceind(V, v, l) : weights(l, v) * V
    return L, R, IT.replaceinds(S, [u, v], [l, r]), err
end

function TN.tensor_factorize(t::ITensor, left; ortho = "left", tags = "Link,fact", maxdim = nothing, cutoff = nothing, kwargs...)
    isnothing(maxdim) && isnothing(cutoff) && ortho == "left" && return TN.tensor_qr(t, left; tags)
    return TI.factorize_svd(t, left; ortho, tags, maxdim, cutoff, kwargs...)[1:2]
end

end
