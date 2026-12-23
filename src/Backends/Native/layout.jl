# How the entries of a graded tensor are stored: every block that charge conservation allows, one
# after another in one flat vector. Blocks are ordered by the sectors of their legs, the first leg
# fastest, and each block is column-major. The layout depends only on the sectors and arrows of the
# legs, so tensors of the same structure share it, and with it the plans for moving their entries.
#
# With fermions the order of the legs is part of the tensor: exchanging two odd legs costs a sign. All
# entries of a block have the same parities, so every reordering gives a block one sign, which the
# plans apply while they copy. prototypes/symmetric_tensors/SYMMETRIC_TENSORS.md derives the rules.

const LegKind = Tuple{Sectors, Bool}

# Copies of the blocks between a tensor `a` and another arrangement `b` of the same entries. Copy
# `k` runs over the dimensions at `first[k]:(first[k + 1] - 1)`, by increasing stride in `b`, and
# changes the sign of the block if `negative[k]`.
struct Copies
    first::Vector{Int}
    dims::Vector{Int}
    a_strides::Vector{Int}
    b_strides::Vector{Int}
    a_offsets::Vector{Int}
    b_offsets::Vector{Int}
    negative::Vector{Bool}
    a_length::Int
    b_length::Int
    identity::Bool
    on_device::Dict{Any, Tuple{AbstractVector, Union{Nothing, AbstractVector}}}    # see `device_positions`
end

# The tensor as one matrix per charge, from the legs that make up the rows to the others. `charges`
# holds the charge flowing out of the rows; matrix `k` is sizes[k] and starts after offsets[k].
struct Fusion
    charges::Vector{Charge}
    sizes::Vector{Tuple{Int, Int}}
    offsets::Vector{Int}
    copies::Copies
    products::Dict{Any, Any}        # see `device_products`
end
Fusion(charges, sizes, offsets, copies) = Fusion(charges, sizes, offsets, copies, Dict())

struct Layout
    kinds::Vector{LegKind}
    symmetry::Symmetry
    blocks::Matrix{Int}         # the sector of each leg (row) in each block (column)
    offsets::Vector{Int}
    length::Int
    fusions::Dict{Tuple{Vector{Int}, Int, Bool}, Fusion}
    permutations::Dict{Vector{Int}, Copies}
    signs::Dict{Tuple{Symbol, Vector{Int}}, Copies}
    expansion::Base.RefValue{Union{Nothing, Copies}}
end
Layout(kinds, symmetry, blocks, offsets, len) =
    Layout(kinds, symmetry, blocks, offsets, len, Dict(), Dict(), Dict(), Ref{Union{Nothing, Copies}}(nothing))

const LAYOUTS = Dict{Vector{LegKind}, Layout}()
const LAYOUT_LOCK = ReentrantLock()
const MAX_LAYOUTS = 5000        # the cache starts afresh when it holds this many
const MAX_PLANS = 200           # per layout

function layout(kinds::Vector{LegKind}, symmetry::Symmetry)
    return @lock LAYOUT_LOCK begin
        get(LAYOUTS, kinds) do
            length(LAYOUTS) >= MAX_LAYOUTS && empty!(LAYOUTS)
            LAYOUTS[kinds] = build_layout(kinds, symmetry)
        end
    end
end

# The layout for `legs`, or `nothing` if none of them is graded.
function layout(legs::Vector{Index})
    k = findfirst(TI.isgraded, legs)
    return isnothing(k) ? nothing : layout(legs, legs[k].sectors.symmetry)
end
function layout(legs::Vector{Index}, symmetry::Symmetry)
    kinds = LegKind[(sectors_of(i, symmetry), !TI.isgraded(i) || i.out) for i in legs]
    all(k -> first(k).symmetry == symmetry, kinds) || throw(ArgumentError("The legs $legs have different symmetries."))
    return layout(kinds, symmetry)
end

flow(symmetry, (s, out)::LegKind, k) = out ? s.charges[k] : negate(symmetry, s.charges[k])

function build_layout(kinds, symmetry)
    n = length(kinds)
    n == 0 && return Layout(kinds, symmetry, zeros(Int, 0, 1), [0], 1)
    # For every choice of the other sectors, those of the first leg that balance the charge.
    firsts = Dict{Charge, Vector{Int}}()
    for k in eachindex(kinds[1][1].charges)
        push!(get!(() -> Int[], firsts, flow(symmetry, kinds[1], k)), k)
    end
    blocks, offsets, len = Int[], Int[], 0
    each_combination(kinds[2:end], symmetry) do sectors, charge, d
        for k in get(firsts, negate(symmetry, charge), ())
            push!(blocks, k)
            append!(blocks, sectors)
            push!(offsets, len)
            len += d * kinds[1][1].dims[k]
        end
    end
    return Layout(kinds, symmetry, reshape(blocks, n, :), offsets, len)
end

# Call f(sectors, charge, dim) for every choice of one sector per leg, the first leg fastest.
# `charge` is what flows out of the legs together, and `dim` the dimension of the chosen space.
function each_combination(f, kinds, symmetry)
    n = length(kinds)
    any(k -> isempty(first(k).charges), kinds) && return
    s = ones(Int, n)
    charge = fill(NEUTRAL, n + 1)       # of the legs from k on
    d = ones(Int, n + 1)
    top = n
    while true
        for k in top:-1:1
            charge[k] = fuse(symmetry, flow(symmetry, kinds[k], s[k]), charge[k + 1])
            d[k] = kinds[k][1].dims[s[k]] * d[k + 1]
        end
        f(s, charge[1], d[1])
        top = 1
        while top <= n
            s[top] += 1
            s[top] <= length(kinds[top][1].charges) && break
            s[top] = 1
            top += 1
        end
        top > n && return
    end
end

# Collects copies, with neighbouring dimensions merged where they are contiguous on both sides.
struct CopyBuilder
    first::Vector{Int}
    dims::Vector{Int}
    a_strides::Vector{Int}
    b_strides::Vector{Int}
    a_offsets::Vector{Int}
    b_offsets::Vector{Int}
    negative::Vector{Bool}
end
CopyBuilder() = CopyBuilder([1], Int[], Int[], Int[], Int[], Int[], Bool[])

function add_dimension!(c::CopyBuilder, d, sa, sb)
    d == 1 && return
    if length(c.dims) >= c.first[end] && sa == c.a_strides[end] * c.dims[end] && sb == c.b_strides[end] * c.dims[end]
        c.dims[end] *= d
    else
        push!(c.dims, d)
        push!(c.a_strides, sa)
        push!(c.b_strides, sb)
    end
    return
end
function finish_copy!(c::CopyBuilder, a_offset, b_offset, negative = false)
    push!(c.negative, negative)
    push!(c.a_offsets, a_offset)
    push!(c.b_offsets, b_offset)
    push!(c.first, length(c.dims) + 1)
    return
end
function Copies(c::CopyBuilder, a_length, b_length)
    same = !any(c.negative) && a_length == b_length && c.a_offsets == c.b_offsets && c.a_strides == c.b_strides
    return Copies(c.first, c.dims, c.a_strides, c.b_strides, c.a_offsets, c.b_offsets, c.negative, a_length, b_length, same, Dict())
end

block_dim(l::Layout, b, k) = l.kinds[k][1].dims[l.blocks[k, b]]
is_odd(l::Layout, b, k) = is_odd(l.symmetry, l.kinds[k][1].charges[l.blocks[k, b]])

# Whether bringing the legs of block b into the order p exchanges an odd number of pairs of odd legs.
function reorders_to_minus(l::Layout, p, b)
    is_fermionic(l.symmetry) || return false
    minus = false
    for a in eachindex(p), c in 1:(a - 1)
        p[c] > p[a] && is_odd(l, b, p[c]) && is_odd(l, b, p[a]) && (minus = !minus)
    end
    return minus
end
# The parity of block b on those of `legs` whose arrow is outward (or inward)
function parity(l::Layout, b, legs, out)
    is_fermionic(l.symmetry) || return false
    return isodd(count(k -> l.kinds[k][2] == out && is_odd(l, b, k), legs))
end

# The strides of the legs within block b
function block_strides!(strides, l::Layout, b)
    s = 1
    for k in eachindex(l.kinds)
        strides[k] = s
        s *= block_dim(l, b, k)
    end
    return strides
end

# Forget a layout's plans before there are too many: a new network needs new ones.
function plan!(f, plans::Dict, key)
    return @lock LAYOUT_LOCK begin
        get(plans, key) do
            length(plans) >= MAX_PLANS && empty!(plans)
            plans[key] = f()
        end
    end
end

# The legs at positions p[1:nrow] as rows, the others as columns. The signs for fermions are those that
# make the matrix of a contraction the product of the matrices: the legs in the order of the rows and
# then of the columns backwards, and the parity of every outward column. If `ordered`, they are those of
# the order p alone. Factors whose columns are treated alike on both sides of an equation can use that.
fusion(l::Layout, p::Vector{Int}, nrow::Int; ordered = false) =
    plan!(() -> build_fusion(l, p, nrow, ordered), l.fusions, (p, nrow, ordered))

function build_fusion(l::Layout, p, nrow, ordered)
    rows, cols = p[1:nrow], p[(nrow + 1):end]
    order = ordered ? p : [rows; reverse(cols)]
    row_charge, row_offset, row_dims = fuse_legs(l, rows, false)
    col_charge, col_offset, col_dims = fuse_legs(l, cols, true)
    charges = sort!([c for c in keys(row_dims) if haskey(col_dims, c)])
    sizes = [(row_dims[c], col_dims[c]) for c in charges]
    offsets = cumsum([0; prod.(sizes)])
    position = Dict(c => k for (k, c) in enumerate(charges))
    copies = CopyBuilder()
    strides = zeros(Int, length(l.kinds))
    for b in axes(l.blocks, 2)
        r, c = combination(l, rows, b), combination(l, cols, b)
        k = position[row_charge[r]]
        m = first(sizes[k])
        block_strides!(strides, l, b)
        s = 1
        for i in rows
            add_dimension!(copies, block_dim(l, b, i), strides[i], s)
            s *= block_dim(l, b, i)
        end
        s = m
        for i in cols
            add_dimension!(copies, block_dim(l, b, i), strides[i], s)
            s *= block_dim(l, b, i)
        end
        negative = reorders_to_minus(l, order, b) ⊻ (!ordered && parity(l, b, cols, true))
        finish_copy!(copies, l.offsets[b], offsets[k] + row_offset[r] + m * col_offset[c], negative)
    end
    return Fusion(charges, sizes, offsets, Copies(copies, l.length, l.length))
end

# For every choice of sectors on `legs`: its charge (the one flowing in, if `inward`) and where it
# starts within the space of that charge. Also the dimensions of those spaces.
function fuse_legs(l::Layout, legs, inward)
    charges, offsets, dims = Charge[], Int[], Dict{Charge, Int}()
    each_combination(l.kinds[legs], l.symmetry) do _, charge, d
        c = inward ? negate(l.symmetry, charge) : charge
        push!(charges, c)
        push!(offsets, get(dims, c, 0))
        dims[c] = offsets[end] + d
    end
    return charges, offsets, dims
end

# The position of block b's choice of sectors on `legs` in the order of `each_combination`
function combination(l::Layout, legs, b)
    position, stride = 1, 1
    for k in legs
        position += (l.blocks[k, b] - 1) * stride
        stride *= length(l.kinds[k][1].charges)
    end
    return position
end

# From the entries in this layout to those with leg p[k] at position k.
permutation(l::Layout, p::Vector{Int}) = plan!(() -> build_permutation(l, p), l.permutations, p)
function build_permutation(l::Layout, p)
    to = layout(l.kinds[p], l.symmetry)
    position = Dict(to.blocks[:, b] => b for b in axes(to.blocks, 2))
    copies = CopyBuilder()
    strides = zeros(Int, length(p))
    for b in axes(l.blocks, 2)
        block_strides!(strides, l, b)
        s = 1
        for i in p
            add_dimension!(copies, block_dim(l, b, i), strides[i], s)
            s *= block_dim(l, b, i)
        end
        finish_copy!(copies, l.offsets[b], to.offsets[position[l.blocks[p, b]]], reorders_to_minus(l, p, b))
    end
    return Copies(copies, l.length, l.length)
end

# A change of signs that leaves the entries in place, on the legs at positions p:
#   :twist     the parity of these legs
#   :reverse   these legs, which are neighbours, in the opposite order
#   :columns   both of the above, the first for outward legs only
#   :adjoint   all legs in the opposite order, and the parity of the inward ones among p and of the
#              outward ones among the others
signs(l::Layout, kind::Symbol, p::Vector{Int}) = plan!(() -> build_signs(l, kind, p), l.signs, (kind, p))
function build_signs(l::Layout, kind, p)
    copies = CopyBuilder()
    others = setdiff(eachindex(l.kinds), p)
    backwards(ks, b) = (n = count(k -> is_odd(l, b, k), ks); isodd(n * (n - 1) ÷ 2))
    for b in axes(l.blocks, 2)
        negative = if kind == :twist
            parity(l, b, p, true) ⊻ parity(l, b, p, false)
        elseif kind == :reverse
            backwards(p, b)
        elseif kind == :columns
            backwards(p, b) ⊻ parity(l, b, p, true)
        else
            backwards(eachindex(l.kinds), b) ⊻ parity(l, b, p, false) ⊻ parity(l, b, others, true)
        end
        add_dimension!(copies, prod(k -> block_dim(l, b, k), eachindex(l.kinds); init = 1), 1, 1)
        finish_copy!(copies, l.offsets[b], l.offsets[b], negative)
    end
    return Copies(copies, l.length, l.length)
end

# From the stored blocks to the array with all entries, zeros included.
function expansion(l::Layout)
    return @lock LAYOUT_LOCK begin
        isnothing(l.expansion[]) && (l.expansion[] = build_expansion(l))
        l.expansion[]::Copies
    end
end
function build_expansion(l::Layout)
    starts = [cumsum([0; s.dims]) for (s, _) in l.kinds]
    full = cumprod([1; last.(starts)])
    copies = CopyBuilder()
    strides = zeros(Int, length(l.kinds))
    for b in axes(l.blocks, 2)
        block_strides!(strides, l, b)
        offset = 0
        for k in eachindex(l.kinds)
            add_dimension!(copies, block_dim(l, b, k), strides[k], full[k])
            offset += starts[k][l.blocks[k, b]] * full[k]
        end
        finish_copy!(copies, l.offsets[b], offset)
    end
    return Copies(copies, l.length, full[end])
end

# b ← a and a ← b. A `b` longer than `a` has entries that no copy reaches.
to_b!(b::Vector, a::Vector, c::Copies) = (run_copies!(b, c.b_offsets, c.b_strides, a, c.a_offsets, c.a_strides, c); b)
to_a!(a::Vector, b::Union{Vector, Base.OneTo}, c::Copies) = run_copies!(a, c.a_offsets, c.a_strides, b, c.b_offsets, c.b_strides, c)
# (Not as broadcasts over `view(b, positions)`: checking the bounds of positions on a device waits for it,
# which takes several times as long as the copy.)
function to_b!(b::AbstractVector, a::AbstractVector, c::Copies)
    check_lengths(a, b, c)
    TI.parallel_for(put_entry!, b, c.a_length, b, a, device_positions(c, a)...)
    return b
end
function to_a!(a::AbstractVector, b::AbstractVector, c::Copies)
    check_lengths(a, b, c)
    TI.parallel_for(get_entry!, a, c.a_length, a, b, device_positions(c, a)...)
    return a
end
function check_lengths(a, b, c::Copies)
    length(a) == c.a_length && length(b) >= c.b_length && return
    throw(DimensionMismatch("These copies need $(c.a_length) and $(c.b_length) entries, got $(length(a)) and $(length(b))."))
end
@inline put_entry!(k, b, a, positions, signs) = (@inbounds b[positions[k]] = with_sign(a[k], signs, k); nothing)
@inline get_entry!(k, a, b, positions, signs) = (@inbounds a[k] = with_sign(b[positions[k]], signs, k); nothing)
@inline with_sign(x, ::Nothing, k) = x
@inline with_sign(x, signs, k) = @inbounds signs[k] * x

# Use the largest one-based index a kernel can address, including any offsets.
device_index_type(n) = n <= typemax(Int32) ? Int32 : Int64

# The position in `b` of every entry of `a`, and its sign if some are negative.
# A range avoids allocating all of `b` just to index its occupied blocks.
function device_positions(c::Copies, ref::AbstractVector)
    return plan!(c.on_device, TI.device_key(ref)) do
        I = device_index_type(c.b_length)
        positions = to_a!(Vector{I}(undef, c.a_length), Base.OneTo(I(c.b_length)), c)
        on_device(x) = copyto!(similar(ref, eltype(x), length(x)), x)
        signs = nothing
        if any(c.negative)
            signs = on_device(Int8.(sign.(positions)))
            positions .= abs.(positions)
        end
        return on_device(positions), signs
    end
end

function run_copies!(dst::Vector{T}, dst_offsets, ds, src::AbstractVector{T}, src_offsets, ss, c::Copies) where {T}
    counter = zeros(Int, maximum(k -> c.first[k + 1] - c.first[k], eachindex(dst_offsets); init = 0))
    for k in eachindex(dst_offsets)
        r = c.first[k]:(c.first[k + 1] - 1)
        if c.negative[k]
            copy_strided!(-, dst, dst_offsets[k], ds, src, src_offsets[k], ss, c.dims, r, counter)
        else
            copy_strided!(identity, dst, dst_offsets[k], ds, src, src_offsets[k], ss, c.dims, r, counter)
        end
    end
    return dst
end

# One block, with `f` applied to its entries. The two inner loops run over the leading dimension, which is contiguous on one side,
# and over the one that is contiguous on the other side.
function copy_strided!(f::F, dst, o, ds, src, i, ss, dims, r, counter) where {F}
    n = length(r)
    @inbounds begin
        n == 0 && (dst[o + 1] = f(src[i + 1]); return)
        x = first(r)
        n == 1 && return copy_plane!(f, dst, o, ds[x], 0, src, i, ss[x], 0, dims[x], 1)
        y = x + 1
        for z in (x + 2):last(r)
            min(ss[z], ds[z]) < min(ss[y], ds[y]) && (y = z)
        end
        for z in 1:n
            counter[z] = 0
        end
        while true
            copy_plane!(f, dst, o, ds[x], ds[y], src, i, ss[x], ss[y], dims[x], dims[y])
            z = x + 1
            while z <= last(r)
                if z != y
                    counter[z - x] += 1
                    o += ds[z]
                    i += ss[z]
                    counter[z - x] < dims[z] && break
                    o -= ds[z] * dims[z]
                    i -= ss[z] * dims[z]
                    counter[z - x] = 0
                end
                z += 1
            end
            z > last(r) && return
        end
    end
end

@inline function copy_plane!(f::F, dst, o, dx, dy, src, i, sx, sy, nx, ny) where {F}
    if dx == 1 && sx == 1
        @inbounds for y in 0:(ny - 1)
            @simd ivdep for x in 1:nx
                dst[o + y * dy + x] = f(src[i + y * sy + x])
            end
        end
    else
        for y0 in 0:PERMUTE_TILE:(ny - 1), x0 in 0:PERMUTE_TILE:(nx - 1)
            @inbounds for y in y0:min(y0 + PERMUTE_TILE, ny) - 1
                @simd ivdep for x in x0:min(x0 + PERMUTE_TILE, nx) - 1
                    dst[o + y * dy + x * dx + 1] = f(src[i + y * sy + x * sx + 1])
                end
            end
        end
    end
    return
end
