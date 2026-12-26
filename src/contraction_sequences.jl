using OMEinsumContractionOrders: OMEinsumContractionOrders, optimize_code, EinCode, NestedEinsum, TreeSA, GreedyMethod, SABipartite, Treewidth, ExactTreewidth, HyperND, ExhaustiveSearch

# The exact "optimal" contraction order, which minimises the total number of multiplications without
# outer products: from a table over all subsets for the short lists of BP, else from
# OMEinsumContractionOrders' `ExhaustiveSearch` optimizer (Pfeifer 2014 netcon).
function contraction_sequence(::Algorithm"optimal", tensors::Vector{<:Tensor})
    seq = small_optimal_sequence(tensors)
    isnothing(seq) || return seq
    return contraction_sequence(Algorithm("omeinsum"), tensors; optimizer = ExhaustiveSearch())
end

const SMALL_SEQUENCE_LENGTH = 8

# The optimal order of at most `SMALL_SEQUENCE_LENGTH` tensors, or `nothing` if there are more, if they
# are not connected, or if a leg is repeated within a tensor or shared by more than two. Bit k of a
# subset stands for tensor k, and bit l of its open legs for the l-th distinct leg.
function small_optimal_sequence(tensors::Vector{<:Tensor})
    n = length(tensors)
    n <= SMALL_SEQUENCE_LENGTH || return nothing
    n <= 2 && return collect(1:n)
    ixs = map(t -> collect(inds(t)), tensors)
    legs = eltype(eltype(ixs))[]
    dims = Float64[]
    full = (1 << n) - 1
    open_legs = zeros(UInt64, full)
    shared = zero(UInt64)
    for (k, ix) in enumerate(ixs)
        own = zero(UInt64)
        for i in ix
            l = findfirst(==(i), legs)
            if isnothing(l)
                push!(legs, i)
                push!(dims, dim(i))
                l = length(legs)
                l <= 64 || return nothing
            else
                bit = one(UInt64) << (l - 1)
                iszero((shared | own) & bit) || return nothing
                shared |= bit
            end
            own |= one(UInt64) << (l - 1)
        end
        open_legs[1 << (k - 1)] = own
    end
    return small_optimal_sequence(n, open_legs, dims)
end

function small_optimal_sequence(n::Int, open_legs::Vector{UInt64}, dims::Vector{Float64})
    full = (1 << n) - 1
    costs = fill(Inf, full)
    splits = zeros(Int, full)
    for s in 1:full
        lowest = s & -s
        if s == lowest
            costs[s] = 0.0
            continue
        end
        # every leg is on at most two tensors, so those on both sides of a split are summed over
        open_legs[s] = open_legs[lowest] ⊻ open_legs[s ⊻ lowest]
        size = legs_dim(open_legs[s], dims)
        # each split once: `a` runs over the proper subsets of `s` that hold its lowest tensor
        rest = s ⊻ lowest
        b = rest
        while b != 0
            a = s ⊻ b
            common = open_legs[a] & open_legs[b]
            if !iszero(common)
                cost = costs[a] + costs[b] + size * legs_dim(common, dims)
                cost < costs[s] && ((costs[s], splits[s]) = (cost, a))
            end
            b = (b - 1) & rest
        end
    end
    return isfinite(costs[full]) ? split_sequence(full, splits) : nothing
end

function legs_dim(legs::UInt64, dims::Vector{Float64})
    d = 1.0
    while !iszero(legs)
        d *= dims[trailing_zeros(legs) + 1]
        legs &= legs - 1
    end
    return d
end

# The nested positions of the tensors in the subset `s`, the smaller side of each split first.
function split_sequence(s::Int, splits::Vector{Int})
    count_ones(s) == 1 && return trailing_zeros(s) + 1
    a = splits[s]
    b = s ⊻ a
    count_ones(a) > count_ones(b) && ((a, b) = (b, a))
    return Any[split_sequence(a, splits), split_sequence(b, splits)]
end

function contraction_sequence(::Algorithm"omeinsum", tensors::Vector{<:Tensor}; optimizer = TreeSA())
    code, size_dict = to_eincode(tensors)
    optcode = optimize_code(code, size_dict, optimizer)
    seq = to_contraction_sequence(optcode)
    #A single-tensor network optimizes to a lone leaf; wrap it so a Vector is always returned.
    return seq isa Integer ? [seq] : seq
end

function contraction_sequence(tensors::Vector{<:Tensor}; alg = "optimal", kwargs...)
    return contraction_sequence(Algorithm(alg), tensors; kwargs...)
end

# Contract `tensors` in an optimal order (for the small lists of a vertex and its environment).
contract_optimal(tensors::Vector{<:Tensor}) = contract(tensors; sequence = contraction_sequence(tensors))

# Contract `tensors`, for lists that recur: the order is kept in `sequences` by the list's structure
# (which legs each tensor shares, and their dimensions). Optimal for short lists, greedy for longer.
function contract_memoized(sequences::AbstractDict, tensors::Vector)
    length(tensors) == 1 && return only(tensors)
    length(tensors) == 2 && return contract(tensors[1], tensors[2])
    seen = Dict{Any, Int}()
    structure = Tuple(Tuple((get!(seen, i, length(seen) + 1), dim(i)) for i in inds(t)) for t in tensors)
    sequence = get!(sequences, structure) do
        length(tensors) <= 12 ? contraction_sequence(tensors; alg = "optimal") :
            contraction_sequence(tensors; alg = "omeinsum", optimizer = GreedyMethod())
    end
    return contract(tensors; sequence)
end

#OMEinsumContractionOrders helpers
function to_eincode(tensors::Vector{<:Tensor})
    ixs = map(t -> collect(inds(t)), tensors)
    LT = eltype(eltype(ixs))
    #`reduce` over a single tensor returns the tensor itself, not its indices; a one-tensor
    #network is trivial and its open indices are all of that tensor's indices.
    iy = length(tensors) == 1 ? collect(LT, inds(only(tensors))) : collect(LT, reduce(noncommoninds, tensors))
    size_dict = Dict{LT, Int}(i => dim(i) for ix in ixs for i in ix)
    return EinCode(ixs, iy), size_dict
end

function to_contraction_sequence(ne::NestedEinsum)
    OMEinsumContractionOrders.isleaf(ne) && return ne.tensorindex
    return map(to_contraction_sequence, ne.args)
end
