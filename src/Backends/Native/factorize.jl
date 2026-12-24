# Factorisations. `left` holds the row legs, the other legs are the columns, and each new bond is
# shared by the two factors either side of it. A graded tensor is one matrix per charge, and the bond
# carries that charge into the left factor and out of the right one. A dense tensor is one matrix.
row_legs(t::Tensor, left) = row_legs(t.legs, left)
row_legs(legs::Vector{Index}, left) = Index[legs[findfirst(==(i), legs)] for i in TI.commoninds(legs_of(left), legs)]

struct Blocks{M <: AbstractMatrix}
    matrices::Vector{M}
    charges::Vector{Charge}
    symmetry::Union{Nothing, Symmetry}      # `nothing` for a dense tensor
end
similar_blocks(B::Blocks, matrices) = Blocks(matrices, B.charges, B.symmetry)

# The matrices from `cols` to `rows`, which are the legs of `t` in some order.
function blocks_of(t::Tensor, rows, cols)
    isnothing(t.layout) && return Blocks([TI.matrix(t, rows, cols)], Charge[], nothing)
    F = fusion(t.layout, leg_positions(t, Index[rows..., cols...]), length(rows))
    isempty(F.charges) && throw(ArgumentError("Cannot factorise $t: no entry conserves charge across $rows."))
    data = as_matrices(t.data, F)
    return Blocks([reshape(data[(F.offsets[k] + 1):F.offsets[k + 1]], F.sizes[k]) for k in eachindex(F.charges)], F.charges, t.layout.symmetry)
end

function tensor_of_blocks(B::Blocks, rows, cols)
    legs = Index[rows..., cols...]
    isnothing(B.symmetry) && return Tensor(vec(plain(only(B.matrices))), legs)
    l = layout(legs, B.symmetry)
    F = fusion(l, collect(eachindex(legs)), length(rows))
    data = fill!(similar(first(B.matrices), l.length), 0)
    for (c, M) in zip(B.charges, B.matrices)
        k = charge_position(F, c)
        k == 0 || copyto!(data, F.offsets[k] + 1, vec(plain(M)), 1, length(M))
    end
    return Tensor(from_matrices(data, F), legs)
end
# `Vt` can be a lazy adjoint
plain(A::LinearAlgebra.AdjOrTrans) = copy(A)
plain(A) = A

# A bond with the dimensions `dims` in the blocks of B, as the column leg of the left factor.
bond(B::Blocks, dims; tags) =
    isnothing(B.symmetry) ? Index(only(dims); tags) : Index(Sectors(B.symmetry, B.charges, collect(Int, dims)); tags, out = false)

# Keep the first dims[k] columns, or rows, of block k. Blocks that lose all of them are left out.
function shrink(B::Blocks, dims, side)
    all(k -> dims[k] == size(B.matrices[k], side), eachindex(dims)) && return B
    keep = isnothing(B.symmetry) ? [1] : findall(>(0), dims)
    part(M, d) = side == 1 ? M[1:d, :] : M[:, 1:d]
    return Blocks([part(B.matrices[k], dims[k]) for k in keep], isnothing(B.symmetry) ? B.charges : B.charges[keep], B.symmetry)
end

# LAPACK's divide and conquer can fail to converge where QR iteration succeeds.
function robust_svd(M)
    try
        return LinearAlgebra.svd(M)
    catch err
        M isa Matrix && err isa LinearAlgebra.LAPACKException || rethrow()
        return LinearAlgebra.svd(M; alg = LinearAlgebra.QRIteration())
    end
end

# A device factorises many small blocks far slower than the CPU, transfers included. If the blocks of `t`
# are small, `f(t)` runs on the CPU and its tensors move to the device of `t`.
const DEVICE_BLOCK_MINDIM = 128
function factorize_small_on_cpu(f, t::Tensor, left)
    TI.batched_device(t.data) && !isnothing(t.layout) || return f(t)
    rows = row_legs(t, left)
    F = fusion(t.layout, leg_positions(t, Index[rows; TI.uniqueinds(t, rows)]), length(rows))
    maximum(s -> min(s...), F.sizes; init = 0) < DEVICE_BLOCK_MINDIM || return f(t)
    storage = TI.storage_family(typeof(t.data))
    return map(x -> x isa Tensor ? adapt(storage, x) : x, f(TI.to_cpu(t)))
end

struct BlockSVD
    U::Blocks
    s::Vector
    Vt::Blocks
    rows::Vector{Index}
    cols::Vector{Index}
    err::Float64
end
bond(F::BlockSVD; tags) = bond(F.U, length.(F.s); tags)

# `rank(s)` returns how many of all singular values, in decreasing order, to keep, and the error.
function block_svd(t::Tensor, left, rank = nothing)
    rows = row_legs(t, left)
    cols = TI.uniqueinds(t, rows)
    B = blocks_of(t, rows, cols)
    Fs = map(robust_svd, B.matrices)
    U, Vt = similar_blocks(B, [F.U for F in Fs]), similar_blocks(B, [F.Vt for F in Fs])
    isnothing(rank) && return BlockSVD(U, [F.S for F in Fs], Vt, rows, cols, 0.0)
    values = [TI.to_cpu(F.S) for F in Fs]
    dims, err = kept_per_block(values, rank)
    s = [length(F.S) == d ? F.S : F.S[1:d] for (F, d) in zip(Fs, dims) if d > 0]
    return BlockSVD(shrink(U, dims, 2), s, shrink(Vt, dims, 1), rows, cols, Float64(err))
end

# A tie can include several vectors from one charge sector. Their basis is
# arbitrary, so prefer whole groups when the remaining rank allows it.
function order_tie(tied, keep)
    by_block = sort(tied; by = last)
    last(by_block[keep]) == last(by_block[keep + 1]) || return by_block
    take = falses(length(by_block))
    start = 1
    for j in 2:(length(by_block) + 1)
        j <= length(by_block) && last(by_block[j]) == last(by_block[start]) && continue
        if j - start <= keep
            take[start:(j - 1)] .= true
            keep -= j - start
        end
        start = j
    end
    return [by_block[take]; by_block[.!take]]
end

# Roundoff should not choose between charge sectors with equal singular values.
const TIE_RTOL = 1.0e-6
function kept_per_block(values, rank)
    length(values) == 1 && return ((k, err) = rank(only(values)); ([k], err))
    order = sort!([(-x, b) for (b, s) in enumerate(values) for x in s])
    spectrum = [-first(p) for p in order]
    k, err = rank(spectrum)
    k == length(order) && return length.(values), err

    # Only reorder ties with nonzero weight. For a null space, keep the
    # original block order so later updates see the same available sectors.
    tied(j) = spectrum[j + 1] >= (1 - TIE_RTOL) * spectrum[j]
    if k > 0 && !iszero(spectrum[k]) && tied(k)
        lo, hi = k, k + 1
        while lo > 1 && tied(lo - 1)
            lo -= 1
        end
        while hi < length(order) && tied(hi)
            hi += 1
        end
        preferred = order_tie(view(order, lo:hi), k - lo + 1)
        # Recheck the cutoff and weight for the values actually retained.
        spectrum[lo:hi] .= .-first.(preferred)
        new_k, new_err = rank(spectrum)
        if new_k == k
            order[lo:hi] = preferred
            err = new_err
        end
    end
    dims = zeros(Int, length(values))
    foreach(p -> dims[last(p)] += 1, @view order[1:k])
    return dims, err
end

svd_rank(maxdim, cutoff, mindim) =
    isnothing(maxdim) && isnothing(cutoff) ? nothing : s -> TI.kept_singular_values(s, maxdim, cutoff, mindim)

function diagonal_matrix(s::AbstractVector)
    n = length(s)
    data = fill!(similar(s, n^2), 0)
    data[1:(n + 1):(n^2)] .= s
    return reshape(data, n, n)
end

# The three factors, with S from its bond `v` with V to its bond `u` with U.
function svd_tensors(F::BlockSVD, u::Index, v::Index)
    S = tensor_of_blocks(similar_blocks(F.U, map(diagonal_matrix, F.s)), (TI.dag(u),), (v,))
    return tensor_of_blocks(F.U, F.rows, (u,)), S, tensor_of_blocks(F.Vt, (TI.dag(v),), F.cols)
end

function LinearAlgebra.svd(t::Tensor, left; lefttags = "Link,u", righttags = "Link,v", maxdim = nothing, cutoff = nothing, mindim = nothing)
    return factorize_small_on_cpu(t, left) do t
        F = block_svd(t, left, svd_rank(maxdim, cutoff, mindim))
        svd_tensors(F, bond(F; tags = lefttags), bond(F; tags = righttags))
    end
end

function TI.truncated_svd(t::Tensor, left; trunc::TI.TruncationStrategy)
    return factorize_small_on_cpu(t, left) do t
        F = block_svd(t, left, s -> (TI.kept_count(s, trunc), 0.0))
        svd_tensors(F, bond(F; tags = "Link,u"), bond(F; tags = "Link,v"))
    end
end

function TI.factorize_svd(t::Tensor, left; ortho = "left", tags = "Link,fact", maxdim = nothing, cutoff = nothing, mindim = nothing)
    ortho in ("left", "right", "none") || throw(ArgumentError("ortho must be \"left\", \"right\" or \"none\", got $(repr(ortho))."))
    return factorize_small_on_cpu(t -> split_svd(t, left, ortho, tags, svd_rank(maxdim, cutoff, mindim)), t, left)
end
function split_svd(t::Tensor, left, ortho, tags, rank)
    F = block_svd(t, left, rank)
    l = bond(F; tags = something(tags, "Link,fact"))
    weight(s) = ortho == "none" ? sqrt.(s) : s
    L = ortho == "left" ? F.U : similar_blocks(F.U, [U .* transpose(weight(s)) for (U, s) in zip(F.U.matrices, F.s)])
    R = ortho == "right" ? F.Vt : similar_blocks(F.Vt, [weight(s) .* Vt for (Vt, s) in zip(F.Vt.matrices, F.s)])
    S = tensor_of_blocks(similar_blocks(F.U, map(diagonal_matrix, F.s)), (TI.dag(l),), (TI.sim(l),))
    return tensor_of_blocks(L, F.rows, (l,)), tensor_of_blocks(R, (TI.dag(l),), F.cols), S, F.err
end

LinearAlgebra.qr(t::Tensor, left; tags = "Link,qr") = factorize_small_on_cpu(t -> split_qr(t, left, tags), t, left)
function split_qr(t::Tensor, left, tags)
    rows = row_legs(t, left)
    cols = TI.uniqueinds(t, rows)
    B = blocks_of(t, rows, cols)
    factors = map(B.matrices) do M
        F = LinearAlgebra.qr(M)
        k = min(size(F.factors)...)
        thin_q(F, k), LinearAlgebra.triu!(F.factors[1:k, :])
    end
    Q, R = similar_blocks(B, first.(factors)), similar_blocks(B, last.(factors))
    q = bond(Q, size.(Q.matrices, 2); tags)
    return tensor_of_blocks(Q, rows, (q,)), tensor_of_blocks(R, (TI.dag(q),), cols)
end

# t = L R with the bond's weights on R (`ortho = "left"`) or L (`"right"`), truncated if asked to.
function LinearAlgebra.factorize(t::Tensor, left...; ortho = "left", tags = "Link,fact", maxdim = nothing, cutoff = nothing, kwargs...)
    rows = row_legs(t, flatten_legs(left...))
    if !isnothing(maxdim) || !isnothing(cutoff) || !(ortho in ("left", "right"))
        L, R, _, _ = TI.factorize_svd(t, rows; ortho, tags, maxdim, cutoff, kwargs...)
        return L, R
    end
    ortho == "left" && return LinearAlgebra.qr(t, rows; tags)
    Q, L = LinearAlgebra.qr(t, TI.uniqueinds(t, rows); tags)
    return L, Q
end

# The exponential of an operator, as a matrix from the unprimed legs to the primed ones.
function Base.exp(t::Tensor)
    cols = TI.inds(t; plev = 0)
    rows = t.legs[leg_positions(t, Index[TI.prime(cols); cols])[eachindex(cols)]]
    B = blocks_of(t, rows, cols)
    return tensor_of_blocks(similar_blocks(B, map(LinearAlgebra.exp, B.matrices)), rows, cols)
end

thin_q(F, k) = convert(TI.storage_family(typeof(F.factors)), F.Q)[:, 1:k]
thin_q(F::LinearAlgebra.QRCompactWY{<:Any, <:Matrix}, k) = Matrix(F.Q)

# M[l, r] = Σₖ U[l, k] D[k] conj(U[r, k]) for a Hermitian matrix, by decreasing magnitude within each
# charge. `U` carries the legs `right` with the arrows of `left`, and `D` the bond k′ then k.
function LinearAlgebra.eigen(t::Tensor, left, right; ishermitian::Bool = false, cutoff::Nothing = nothing)
    ishermitian || throw(ArgumentError("Only Hermitian eigendecompositions are supported."))
    legs = t.legs[leg_positions(t, Index[legs_of(left); legs_of(right)])]
    n = length(legs) ÷ 2
    rows, cols = legs[1:n], legs[(n + 1):end]
    B = blocks_of(t, rows, cols)
    factors = map(B.matrices) do M
        λ, W = LinearAlgebra.eigen(LinearAlgebra.Hermitian(M))
        order = sortperm(TI.to_cpu(λ); by = abs, rev = true)
        diagonal_matrix(λ[order]), W[:, order]
    end
    D, U = similar_blocks(B, first.(factors)), similar_blocks(B, last.(factors))
    k = bond(U, size.(U.matrices, 2); tags = "Link,eigen")
    return tensor_of_blocks(D, (TI.dag(TI.prime(k)),), (k,)), tensor_of_blocks(U, TI.dag(cols), (k,))
end
function LinearAlgebra.eigen(t::Tensor; kwargs...)
    right = TI.inds(t; plev = 0)
    return LinearAlgebra.eigen(t, TI.prime(right), right; kwargs...)
end

# Large eigenproblems on a device stay there; small ones are faster on the CPU.
function TI.eigen_input(t::Tensor, T)
    TI.batched_device(t.data) && maximum(leg_dims(t.legs)) >= DEVICE_EIGEN_MINDIM && return with_data(t, convert.(T, t.data))
    return TI.to_cpu(t, T)
end
