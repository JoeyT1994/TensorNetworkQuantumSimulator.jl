@eval module $(gensym())
using TensorNetworkQuantumSimulator: Index, contract, random_tensor, scalar
using Random
using TensorNetworkQuantumSimulator
const TNQS = TensorNetworkQuantumSimulator
using OMEinsumContractionOrders: NestedEinsum, EinCode, getixsv, getiyv
using Test: @testset, @test

# Collect the leaf tensor-positions of a (possibly nested) contraction sequence.
collect_leaves!(acc, x::Integer) = push!(acc, Int(x))
collect_leaves!(acc, x) = (for y in x; collect_leaves!(acc, y); end; acc)

@testset "Contraction sequences (omeinsum backend)" begin
    Random.seed!(1234)

    # --- to_eincode: tensors -> (EinCode, size_dict). Tests the omeinsum-specific
    #     input conversion directly, so a silent fallback to another backend can't pass it.
    i, j, k = Index(2), Index(3), Index(4)
    A = random_tensor(Float64, [i, j])
    B = random_tensor(Float64, [j, k])
    code, size_dict = TNQS.to_eincode([A, B])
    @test Set(Set.(getixsv(code))) == Set([Set([i, j]), Set([j, k])])  # per-tensor index sets
    @test Set(getiyv(code)) == Set([i, k])                             # open indices (j is contracted)
    @test size_dict == Dict(i => 2, j => 3, k => 4)

    # --- to_contraction_sequence: NestedEinsum -> nested tensor-position tree. Tests our
    #     converter on hand-built trees with known shapes (deterministic, exact).
    dummy = EinCode([[1, 2], [2, 3]], [1, 3])   # converter reads args/tensorindex, ignores eins content
    L(t) = NestedEinsum{Int}(t)                  # leaf at tensor position t
    node(args) = NestedEinsum(args, dummy)       # internal node (tensorindex = -1)
    @test TNQS.to_contraction_sequence(L(5)) == 5                                   # leaf -> bare Int
    @test TNQS.to_contraction_sequence(node([L(1), L(3)])) == [1, 3]
    @test TNQS.to_contraction_sequence(node([node([L(1), L(3)]), L(2)])) == [[1, 3], 2]

    # --- backend output is a complete, well-formed contraction tree (for each optimizer).
    g = grid((3, 3))
    tn = random_tensornetwork(Float64, g; bond_dimension = 2)
    tensors = [tn[v] for v in vertices(tn)]
    n = length(tensors)
    for optimizer in (GreedyMethod(), TreeSA(), ExhaustiveSearch())
        seq = TNQS.contraction_sequence(tensors; alg = "omeinsum", optimizer)
        @test sort(collect_leaves!(Int[], seq)) == collect(1:n)             # every tensor exactly once
        @test seq isa AbstractVector && any(x -> x isa AbstractVector, seq) # nested tree, not a flat list
    end

    # --- the sequence the backend returns is a *correct* contraction: executing it gives the
    #     same scalar as the independent `optimal` backend.
    ref = scalar(contract(tensors; sequence = TNQS.contraction_sequence(tensors; alg = "optimal")))
    for optimizer in (GreedyMethod(), TreeSA(), ExhaustiveSearch())
        seq = TNQS.contraction_sequence(tensors; alg = "omeinsum", optimizer)
        @test scalar(contract(tensors; sequence = seq)) ≈ ref
    end

    # --- open network: result is a tensor with dangling indices (iy non-empty).
    p, q, r, s, t = Index(2), Index(3), Index(2), Index(3), Index(2)
    X = random_tensor(Float64, [p, q])
    Y = random_tensor(Float64, [q, r, s])
    Z = random_tensor(Float64, [s, t])
    open_tensors = [X, Y, Z]   # open indices: p, r, t
    seq_open = TNQS.contraction_sequence(open_tensors; alg = "omeinsum", optimizer = GreedyMethod())
    @test sort(collect_leaves!(Int[], seq_open)) == [1, 2, 3]
    @test contract(open_tensors; sequence = seq_open) ≈
        contract(open_tensors; sequence = TNQS.contraction_sequence(open_tensors; alg = "optimal"))
end

# The number of multiplications of a sequence, and the legs it leaves open.
function sequence_cost(tensors, seq)
    seq isa Integer && return 0.0, Set(TNQS.inds(tensors[seq]))
    cost, legs = sequence_cost(tensors, first(seq))
    for s in Iterators.drop(seq, 1)
        c, more = sequence_cost(tensors, s)
        cost += c + prod(i -> Float64(TNQS.dim(i)), union(legs, more); init = 1.0)
        legs = symdiff(legs, more)
    end
    return cost, legs
end

@testset "The table over subsets finds the optimum of ExhaustiveSearch" begin
    rng = Random.MersenneTwister(7)
    exhaustive(ts) = TNQS.contraction_sequence(ts; alg = "omeinsum", optimizer = ExhaustiveSearch())
    for n in 1:TNQS.SMALL_SEQUENCE_LENGTH, _ in 1:10
        # a random tree with some extra bonds, and an open leg on some of the tensors
        legs = [Index[] for _ in 1:n]
        bonds = [(rand(rng, 1:(k - 1)), k) for k in 2:n]
        n > 2 && append!(bonds, [Tuple(randperm(rng, n)[1:2]) for _ in 1:rand(rng, 0:3)])
        for (a, b) in bonds
            i = Index(rand(rng, 1:4))
            push!(legs[a], i)
            push!(legs[b], i)
        end
        foreach(l -> (isempty(l) || rand(rng, Bool)) && push!(l, Index(2)), legs)
        ts = [random_tensor(Float64, shuffle(rng, l)) for l in legs]
        seq = TNQS.small_optimal_sequence(ts)
        @test sort(collect_leaves!(Int[], seq)) == 1:n
        @test first(sequence_cost(ts, seq)) ≈ first(sequence_cost(ts, exhaustive(ts)))
        n <= 5 && @test contract(ts; sequence = seq) ≈ contract(ts; sequence = exhaustive(ts))
    end

    # what the table does not cover goes to ExhaustiveSearch
    i, j, k, l = Index(2), Index(3), Index(2), Index(3)
    A, B, C = random_tensor(Float64, [i, j]), random_tensor(Float64, [j, k]), random_tensor(Float64, [l])
    hyper = [random_tensor(Float64, [i, x]) for x in (j, k, l)]
    chain = [random_tensor(Float64, [Index(2)]) for _ in 1:(TNQS.SMALL_SEQUENCE_LENGTH + 1)]
    @test all(isnothing ∘ TNQS.small_optimal_sequence, ([A, B, C], hyper, chain))
    @test sort(collect_leaves!(Int[], TNQS.contraction_sequence([A, B, C]))) == 1:3
end
end
