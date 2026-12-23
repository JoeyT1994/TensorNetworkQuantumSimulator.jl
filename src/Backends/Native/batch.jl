# Many tensors in one flat vector, so that a device call serves all of them. The tensors of a graded
# network rarely have equal structures, but their blocks are small and alike in size. So a batched
# contraction gathers the blocks of all its factors into stacks of matrices of a few sizes, filled up
# with zeros, multiplies each stack in one call, and gathers the results, with the signs of fermions. The
# CPU only says where each block goes, and the device finds the places of the entries. This table depends
# on the structures only and can be kept between calls.
struct Batch <: AbstractVector{Tensor}
    data::AbstractVector
    offsets::Vector{Int}
    legs::Vector{Vector{Index}}
    layouts::Vector{Union{Nothing, Layout}}
end
Batch(data, legs, layouts) = Batch(data, starts(entry_count.(layouts, legs)), legs, layouts)
starts(lengths) = cumsum([0; lengths])[1:(end - 1)]
# A dense tensor is one block.
layout_in_blocks(l::Layout, legs) = l
layout_in_blocks(::Nothing, legs) = layout(legs, U1)

Base.size(b::Batch) = size(b.offsets)
Base.getindex(b::Batch, ks::AbstractVector{<:Integer}) = Batch(b.data, b.offsets[ks], b.legs[ks], b.layouts[ks])
function Base.getindex(b::Batch, k::Integer)
    v = view(b.data, b.offsets[k] .+ (1:entry_count(b, k)))
    return Tensor(v isa DenseVector ? v : copy(v), b.legs[k], b.layouts[k])     # on a device a view is an array
end
entry_count(b::Batch, k) = entry_count(b.layouts[k], b.legs[k])
entry_counts(b::Batch) = Int[entry_count(b, k) for k in eachindex(b)]
Base.eltype(::Type{Batch}) = Tensor
TI.scalartype(b::Batch) = eltype(b.data)

function TI.batch(ts::Vector{Tensor})
    isempty(ts) && throw(ArgumentError("A batch needs at least one tensor."))
    T = mapreduce(eltype, promote_type, ts)
    b = Batch(similar(first(ts).data, T, sum(length, ts)), Vector{Index}[t.legs for t in ts], Union{Nothing, Layout}[t.layout for t in ts])
    for (o, t) in zip(b.offsets, ts)
        copyto!(b.data, o + 1, in_type(T, t.data), 1, length(t))
    end
    return b
end
TI.batch(ts::AbstractVector{<:Tensor}) = TI.batch(convert(Vector{Tensor}, ts))
TI.batch(b::Batch) = b

Adapt.adapt_structure(to, b::Batch) = with_data(b, adapt(to, b.data))
Adapt.adapt_structure(::Type{T}, b::Batch) where {T <: Number} = with_data(b, in_type(T, b.data))
TI.to_cpu(b::Batch, ::Type{T} = eltype(b.data)) where {T} = with_data(b, convert(Vector{T}, TI.to_cpu(b.data)))
TI.release!(b::Batch) = TI.release!(b.data)
TI.shares_data(a::Batch, b::Batch) = a.data === b.data
Base.copy(b::Batch) = with_data(b, copy(b.data))
with_data(b::Batch, data) = Batch(data, b.offsets, b.legs, b.layouts)
with_legs(f, b::Batch) = Batch(b.data, b.offsets, Vector{Index}[f(k, is) for (k, is) in enumerate(b.legs)], b.layouts)

TI.noprime(b::Batch) = with_legs((_, is) -> Index[TI.noprime(i) for i in is], b)
TI.prime(b::Batch, chosen::AbstractVector) = with_legs((k, is) -> Index[i in chosen[k] ? TI.prime(i) : i for i in is], b)

# Blocks to move between a vector `a` and a vector `b`. Column k of the table holds how many entries come
# before block k, the offsets of the block in `a` and `b`, whether its sign changes, and for each dimension
# its size and its strides in `a` and `b`.
struct Moves
    table::AbstractMatrix{<:Integer}
    count::Int
end
struct MoveList
    blocks::Vector{NTuple{5, Int}}      # entries before, offsets, sign, steps before
    steps::Vector{NTuple{3, Int}}
    count::Base.RefValue{Int}
end
MoveList() = MoveList([], [], Ref(0))

function add_block!(list::MoveList, a_offset, b_offset, negative, steps)
    push!(list.blocks, (list.count[], a_offset, b_offset, negative, length(list.steps)))
    append!(list.steps, steps)
    list.count[] += prod(first, steps; init = 1)
    return
end
steps_of(c::Copies, k) = ((c.dims[r], c.a_strides[r], c.b_strides[r]) for r in c.first[k]:(c.first[k + 1] - 1))

# The table on the device of `ref`, for vectors of at most `n` entries
function Moves(list::MoveList, ref, n)
    last_step(k) = k < length(list.blocks) ? list.blocks[k + 1][5] : length(list.steps)
    rank = maximum(k -> last_step(k) - list.blocks[k][5], eachindex(list.blocks); init = 0)
    table = zeros(device_index_type(max(n, list.count[])), 4 + 3rank, length(list.blocks))
    for (k, block) in enumerate(list.blocks)
        table[1:4, k] .= block[1:4]
        table[5:3:end, k] .= 1
        for (j, step) in enumerate(@view list.steps[(block[5] + 1):last_step(k)])
            table[(2 + 3j):(4 + 3j), k] .= step
        end
    end
    return Moves(ref isa Vector ? table : copyto!(similar(ref, eltype(table), size(table)), table), list.count[])
end

# Move entry `e`. The device runs this for all entries at once.
@inline function block_of(e, table)
    low, high = 1, size(table, 2)
    @inbounds while low < high
        middle = (low + high + 1) >> 1
        table[1, middle] < e ? (low = middle) : (high = middle - 1)
    end
    return low
end
@inline function move_entry!(e, to, from, table, ::Val{to_b}) where {to_b}
    @inbounds begin
        k = block_of(e, table)
        rest = (e % eltype(table)) - one(eltype(table)) - table[1, k]
        a, b = table[2, k], table[3, k]
        for r in 5:3:size(table, 1)
            rest, x = divrem(rest, table[r, k])
            a += x * table[r + 1, k]
            b += x * table[r + 2, k]
        end
        value = from[(to_b ? a : b) + 1]
        to[(to_b ? b : a) + 1] = iszero(table[4, k]) ? value : -value
    end
    return
end
move_to_b!(b, a, m::Moves) = (TI.parallel_for(move_entry!, a, m.count, b, a, m.table, Val(true)); b)
move_to_a!(a, b, m::Moves) = (TI.parallel_for(move_entry!, a, m.count, a, b, m.table, Val(false)); a)

# The entries of every tensor of `b` after its own rearrangement copies[k], or `nothing` for none.
function rearrange(b::Batch, copies, legs, layouts)
    list = MoveList()
    total = 0
    for (k, c) in enumerate(copies)
        add_tensor!(list, c, entry_count(b, k), b.offsets[k], total)
        total += entry_count(b, k)
    end
    return Batch(move_to_b!(similar(b.data, total), b.data, Moves(list, b.data, length(b.data))), legs, layouts)
end
function add_tensor!(list, c, len, a_offset, b_offset)
    if isnothing(c) || c.identity
        add_block!(list, a_offset, b_offset, false, ((len, 1, 1),))
    else
        foreach(k -> add_block!(list, a_offset + c.a_offsets[k], b_offset + c.b_offsets[k], c.negative[k], steps_of(c, k)), eachindex(c.negative))
    end
    return
end
function with_signs(b::Batch, kind::Symbol, places)
    copies = Any[isnothing(l) || !is_fermionic(l.symmetry) ? nothing : signs(l, kind, places(k)) for (k, l) in enumerate(b.layouts)]
    return all(isnothing, copies) ? b : rearrange(b, copies, b.legs, b.layouts)
end
function TI.dag(b::Batch)
    r = with_signs(b, :reverse, k -> collect(eachindex(b.legs[k])))
    legs = Vector{Index}[TI.dag(is) for is in r.legs]
    layouts = Union{Nothing, Layout}[isnothing(l) ? nothing : layout(is, l.symmetry) for (l, is) in zip(r.layouts, legs)]
    return Batch(eltype(r.data) <: Real ? r.data : conj.(r.data), r.offsets, legs, layouts)
end

# Items grouped by size, one device call for each group. A group with little work costs no less than a
# call, so the sizes of such groups are rounded up to one of a few. Enough work keeps a call busy at the
# exact size.
const BUSY_CALL_WORK = Ref(2^18)
padded(d) = d <= 4 ? d : (p = nextpow(2, d); d <= 3p ÷ 4 ? 3p ÷ 4 : p)
function group_by_size(items::Vector{Pair{S, X}}) where {S, X}
    exact, groups = Dict{S, Vector{X}}(), Dict{S, Vector{X}}()
    foreach(((size, x),) -> push!(get!(Vector{X}, exact, size), x), items)
    for (size, xs) in exact
        busy = length(xs) * prod(size) >= BUSY_CALL_WORK[]
        append!(get!(Vector{X}, groups, busy ? size : map(padded, size)), xs)
    end
    return groups
end

# A long summed index gets a length that `batched_mul!` can split
divisible(n) = n <= 1024 ? n : 64 * cld(n, 64)

# Matrix `matrix` of a fusion, stored from `offset` on, with these distances between neighbours in a
# column and in a row
struct Place
    matrix::Int
    offset::Int
    down::Int
    right::Int
end

# The blocks of a tensor stored from `offset` on, with fusion F, as parts of its matrices at `places`
function add_matrices!(list::MoveList, F::Fusion, offset, places)
    c = F.copies
    at = zeros(Int, length(F.charges))
    foreach(((j, p),) -> at[p.matrix] = j, enumerate(places))
    for k in eachindex(c.negative)
        x = searchsortedlast(F.offsets, c.b_offsets[k])
        at[x] == 0 && continue
        p, m = places[at[x]], F.sizes[x][1]
        column, row = divrem(c.b_offsets[k] - F.offsets[x], m)
        steps = NTuple{3, Int}[]
        for (d, sa, sb) in steps_of(c, k)
            if sb >= m
                push!(steps, (d, sa, sb ÷ m * p.right))
            elseif d * sb <= m
                push!(steps, (d, sa, sb * p.down))
            else        # runs down the column and on to the next ones
                push!(steps, (m ÷ sb, sa, sb * p.down), (d * sb ÷ m, sa * (m ÷ sb), p.right))
            end
        end
        add_block!(list, offset + c.a_offsets[k], p.offset + row * p.down + column * p.right, c.negative[k], steps)
    end
    return
end

# `count` products of size (m×n)(n×k), each factor stacked from its offset on. The second one is stored
# transposed, so that the summed index comes last in both, as `batched_mul!` can split it.
struct Products
    m::Int
    k::Int
    n::Int
    count::Int
    a::Int
    b::Int
    c::Int
end
struct ContractionPlan
    a::Moves            # into the stacks of each factor, and out of those of the products
    b::Moves
    c::Moves
    products::Vector{Products}
    lengths::NTuple{4, Int}         # of the stacks and of the result
    layouts::Vector{Union{Nothing, Layout}}
end

function TI.batched_contract(a::Batch, b::Batch; plans = nothing)
    length(a) == length(b) || throw(DimensionMismatch("Cannot contract $(length(a)) tensors with $(length(b))."))
    pairs = [pairing_of(a, b, k) for k in eachindex(a)]
    legs = Vector{Index}[Index[a.legs[k][p.fa]; b.legs[k][p.fb]] for (k, p) in enumerate(pairs)]
    build() = contraction_plan(a, b, pairs, legs)
    plan = (isnothing(plans) ? build() : get!(build, plans, (TI.device_key(a.data), a.offsets, b.offsets, pairs)))::ContractionPlan
    T = promote_type(eltype(a.data), eltype(b.data))
    zeroed(n) = fill!(similar(a.data, T, n), 0)
    x, y = move_to_b!(zeroed(plan.lengths[1]), a.data, plan.a), move_to_b!(zeroed(plan.lengths[2]), b.data, plan.b)
    z = similar(a.data, T, plan.lengths[3])
    stack(v, o, m, n, count) = reshape(view(v, (o + 1):(o + m * n * count)), m, n, count)
    for p in plan.products
        TI.batched_mul!(stack(z, p.c, p.m, p.k, p.count), 'N', 'T', stack(x, p.a, p.m, p.n, p.count), stack(y, p.b, p.k, p.n, p.count))
    end
    data = move_to_a!(zeroed(plan.lengths[4]), z, plan.c)
    foreach(TI.release!, (x, y, z))
    return Batch(data, legs, plan.layouts)
end

# How tensor k of `a` meets tensor k of `b`: the layouts of both and the places of their contracted (c)
# and free (f) legs.
function pairing_of(a::Batch, b::Batch, k)
    is, js = a.legs[k], b.legs[k]
    ca, fa, cb, fb = match_legs(is, js)
    la, lb = common_layouts(is, a.layouts[k], js, b.layouts[k])
    check_arrows(is, la, ca, js, lb, cb)
    return (; la, lb, ca, fa, cb, fb)
end

function contraction_plan(a::Batch, b::Batch, pairs, legs)
    work = Pair{NTuple{3, Int}, NTuple{4, Int}}[]       # (tensor, matrix of C, of A, of B)
    fusions = map(enumerate(pairs)) do (i, p)
        lc = layout(legs[i], p.la.symmetry)
        A = fusion(p.la, [p.fa; p.ca], length(p.fa))
        B = fusion(p.lb, [p.cb; p.fb], length(p.cb); ordered = true)
        C = fusion(lc, collect(eachindex(legs[i])), length(p.fa); ordered = true)
        for (k, c) in enumerate(C.charges)
            x, y = charge_position(A, c), charge_position(B, c)
            (x == 0 || y == 0) && continue
            push!(work, (C.sizes[k]..., divisible(A.sizes[x][2])) => (i, k, x, y))
        end
        return A, B, C, lc
    end
    # where each product goes
    places = [(Place[], Place[], Place[]) for _ in pairs]
    products = Products[]
    na = nb = nc = 0
    for ((m, k, n), members) in group_by_size(work)
        push!(products, Products(m, k, n, length(members), na, nb, nc))
        for (i, z, x, y) in members
            push!(places[i][1], Place(x, na, 1, m))
            push!(places[i][2], Place(y, nb, k, 1))
            push!(places[i][3], Place(z, nc, 1, m))
            na, nb, nc = na + m * n, nb + n * k, nc + m * k
        end
    end
    lengths = [last(f).length for f in fusions]
    offsets = starts(lengths)
    ia, ib, ic = MoveList(), MoveList(), MoveList()
    for (i, (A, B, C, _)) in enumerate(fusions)
        add_matrices!(ia, A, a.offsets[i], places[i][1])
        add_matrices!(ib, B, b.offsets[i], places[i][2])
        add_matrices!(ic, C, offsets[i], places[i][3])
    end
    layouts = Union{Nothing, Layout}[any(TI.isgraded, legs[i]) ? last(f) : nothing for (i, f) in enumerate(fusions)]
    moves(list, n, stacked) = Moves(list, a.data, max(n, stacked))
    return ContractionPlan(
        moves(ia, length(a.data), na), moves(ib, length(b.data), nb), moves(ic, sum(lengths), nc), products, (na, nb, nc, sum(lengths)), layouts,
    )
end

# The scalar products ⟨aₖ, bₖ⟩ in double precision, on the device of the batches.
function TI.batched_inner(a::Batch, b::Batch; plans = nothing)
    build() = inner_plan(a, b)
    ia, ib, longest = (isnothing(plans) ? build() : get!(build, plans, (:inner, TI.device_key(a.data), a.offsets, b.offsets, a.layouts, b.layouts, a.legs, b.legs)))::Tuple
    column(v, moves) = move_to_b!(fill!(similar(v, longest * length(a)), 0), v, moves)
    x, y = column(a.data, ia), column(b.data, ib)
    W = promote_type(eltype(x), eltype(y), Float64)
    r = vec(sum(reshape(conj.(W.(x)) .* y, longest, length(a)); dims = 1))
    foreach(TI.release!, (x, y))
    return r
end
function matching_legs(a, b)
    p = Int[something(findfirst(==(i), b), 0) for i in a]
    length(a) == length(b) && isperm(p) && all(k -> TI.same_space(a[k], b[p[k]]), eachindex(a)) ||
        throw(DimensionMismatch("Expected matching tensor indices in the two batches."))
    return p
end

# As the columns of a matrix, with the legs of `b` in the order of `a`
function inner_plan(a::Batch, b::Batch)
    length(a) == length(b) || throw(DimensionMismatch("Inner products require batches of equal length."))
    longest = maximum(entry_counts(a))
    ia, ib = MoveList(), MoveList()
    for k in eachindex(a)
        len = entry_count(a, k)
        p = matching_legs(a.legs[k], b.legs[k])
        add_tensor!(ia, nothing, len, a.offsets[k], (k - 1) * longest)
        add_tensor!(ib, is_identity(p) ? nothing : permutation(layout_in_blocks(b.layouts[k], b.legs[k]), p), len, b.offsets[k], (k - 1) * longest)
    end
    n = max(length(a.data), length(b.data), longest * length(a))
    return Moves(ia, a.data, n), Moves(ib, a.data, n), longest
end

# Tensor k times factors[k]
function TI.batched_scale(b::Batch, factors::AbstractVector; plans = nothing)
    length(factors) == length(b) || throw(DimensionMismatch("Expected one scale factor per tensor."))
    build() = (list = MoveList(); o = 0; for (k, n) in enumerate(entry_counts(b)); add_tensor!(list, nothing, n, b.offsets[k], o); o += n; end; Moves(list, b.data, length(b.data)))
    moves = (isnothing(plans) ? build() : get!(build, plans, (:scale, TI.device_key(b.data), length(b.data), b.offsets, entry_counts(b))))::Moves
    data = similar(b.data, moves.count)
    TI.parallel_for(scale_entry!, b.data, moves.count, data, b.data, moves.table, factors)
    return Batch(data, b.legs, b.layouts)
end
@inline function scale_entry!(e, to, from, table, factors)
    @inbounds begin
        k = block_of(e, table)
        to[e] = from[e - table[1, k] + table[2, k]] * factors[k]
    end
    return
end
is_compact(b::Batch) = (n = entry_counts(b); b.offsets == starts(n) && length(b.data) == sum(n))
compact(b::Batch) = is_compact(b) ? b : rearrange(b, fill(nothing, length(b)), b.legs, b.layouts)

# Overwrite the tensors `ks` of `b`, which keep the order of their legs.
function Base.setindex!(b::Batch, c::Batch, ks::AbstractUnitRange)
    length(c) == length(ks) || throw(DimensionMismatch("Expected one tensor per destination."))
    isempty(ks) && return b
    copies = map(enumerate(ks)) do (j, k)
        p = matching_legs(b.legs[k], c.legs[j])
        is_identity(p) ? nothing : permutation(layout_in_blocks(c.layouts[j], c.legs[j]), p)
    end
    r = all(isnothing, copies) ? compact(c) : rearrange(c, copies, b.legs[ks], b.layouts[ks])
    b.offsets[ks] == b.offsets[first(ks)] .+ r.offsets || throw(ArgumentError("Expected tensors that are neighbours in the batch."))
    copyto!(b.data, b.offsets[first(ks)] + 1, r.data, 1, length(r.data))
    return b
end

# Householder QR of every block, in stacks. The factors R are small and are factorised further, so
# they are returned on the CPU, in double precision.
function TI.batched_qr(t::Batch, lefts::AbstractVector; tags = "Link,qr")
    T = eltype(t.data)
    W = promote_type(T, Float64)
    rows = [row_legs(t.legs[k], lefts[k]) for k in eachindex(t)]
    cols = [TI.uniqueinds(t.legs[k], rows[k]) for k in eachindex(t)]
    fusions = map(eachindex(t)) do k
        l = layout_in_blocks(t.layouts[k], t.legs[k])
        fusion(l, Int[findfirst(==(i), t.legs[k]) for i in Index[rows[k]; cols[k]]], length(rows[k]))
    end
    stacks = collect(group_by_size([F.sizes[k] => (i, k) for (i, F) in enumerate(fusions) for k in eachindex(F.charges)]))
    # the entries of each stack
    places = [Place[] for _ in fusions]
    n = 0
    for ((m, k), members) in stacks, (i, x) in members
        push!(places[i], Place(x, n, 1, m))
        n += m * k
    end
    list = MoveList()
    foreach((F, o, p) -> add_matrices!(list, F, o, p), fusions, t.offsets, places)
    data = move_to_b!(fill!(similar(t.data, n), 0), t.data, Moves(list, t.data, max(n, length(t.data))))
    # Q in stacks of its own, R as matrices on the CPU
    Rs = [Vector{Matrix{W}}(undef, length(F.charges)) for F in fusions]
    empty!.(places)
    q_data = Any[]
    o = n = 0
    for ((m, k), members) in stacks
        count = length(members)
        r = min(m, k)
        Q, R = TI.batched_thin_qr!(reshape(view(data, (o + 1):(o + m * k * count)), m, k, count))
        for (j, (i, x)) in enumerate(members)
            a, b = fusions[i].sizes[x]
            Rs[i][x] = R[1:min(a, b), 1:b, j]
            push!(places[i], Place(x, n, 1, m))
            n += m * r
        end
        push!(q_data, vec(Q))
        o += m * k * count
    end
    TI.release!(data)
    stacked = length(q_data) == 1 ? only(q_data) : reduce(vcat, q_data)
    length(q_data) == 1 || foreach(TI.release!, q_data)

    bonds = map(fusions, t.layouts) do F, l
        dims = [min(s...) for s in F.sizes]
        isnothing(l) ? Index(only(dims); tags) : Index(Sectors(l.symmetry, F.charges, dims); tags, out = false)
    end
    legs = Vector{Index}[Index[is; q] for (is, q) in zip(rows, bonds)]
    layouts = Union{Nothing, Layout}[isnothing(l) ? nothing : layout(is, l.symmetry) for (is, l) in zip(legs, t.layouts)]
    offsets = starts(entry_count.(layouts, legs))
    total = sum(entry_count.(layouts, legs))
    list = MoveList()
    for (i, F) in enumerate(fusions)
        G = fusion(layout_in_blocks(layouts[i], legs[i]), collect(eachindex(legs[i])), length(rows[i]))
        add_matrices!(list, G, offsets[i], [Place(charge_position(G, F.charges[p.matrix]), p.offset, p.down, p.right) for p in places[i]])
    end
    Q = Batch(move_to_a!(fill!(similar(stacked, total), 0), stacked, Moves(list, stacked, max(n, total))), legs, layouts)
    TI.release!(stacked)
    R = Tensor[
        tensor_of_blocks(Blocks(Rs[i], F.charges, isnothing(t.layouts[i]) ? nothing : t.layouts[i].symmetry), (TI.dag(bonds[i]),), cols[i])
            for (i, F) in enumerate(fusions)
    ]
    return Q, TI.batch(R)
end
