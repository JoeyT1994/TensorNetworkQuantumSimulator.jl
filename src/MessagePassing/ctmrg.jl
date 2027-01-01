using Random: Xoshiro

"""
    CTMRGCache(network, env_maxdim::Integer; positions, projector = :svd)

Corner transfer matrix (CTMRG) environments for a tensor network on any planar graph. Every directed
edge carries a message, as in belief propagation, and every inner face a ring of corners, each the
contraction of a region of the network, with the cuts between them truncated to `env_maxdim`. The
environment of a vertex or edge (`incoming_messages`) is its messages together with the corners
around it. Call `update` on it before computing free energies or expectation values.

# Arguments
- `network`: A `TensorNetwork`, a `TensorNetworkState` (its norm network) or a form, on a planar graph.
- `env_maxdim::Integer`: The bond dimension each cut is truncated to.

# Keyword Arguments
- `positions`: Vertex positions `v => (x, y)` defining the planar embedding (default: the vertex
  names, when they are coordinates). See `planar_embedding`.
- `projector::Symbol = :svd`: How the cuts are truncated. `:svd` keeps the best approximation (a
  truncated SVD) of the two enlarged corners on either side of a cut. `:eig` (experimental) truncates
  all the cuts of a face together, keeping the dominant eigenvalues of the ring of its enlarged
  corners; it needs diagonal corners, so it is not available on every planar graph (e.g. kagome).

# Returns
- A `CTMRGCache`, whose update rules are fixed and certified exact at lossless `env_maxdim` (see `ctmrg_rules`).
"""
struct CTMRGCache{V, N <: AbstractTensorNetwork{V}, T, I} <: AbstractBeliefPropagationCache{V}
    network::N
    embedding::PlanarEmbedding{V}
    rules::CTMRGRules{V}
    env_maxdim::Int
    projector::Symbol
    bonds::Dict{Tuple{V, V}, Vector{I}}    # dart (u, v) → the legs of u's tensors on that edge
    sides::Dict{Tuple{V, V}, I}            # interface → its current truncated leg
    messages::Dictionary{Edge, T}    # u => v → the message from u into v
    corners::Dict{Tuple{V, Int}, T}       # (p, f) → the corner at p in face f
    projectors::Dict{Tuple{V, V}, Tuple{T, T, I}}  # interface → (P_A, P_B, its truncated leg)
    sequences::Dict{Any, Any}                  # contraction orders, by the structure of the tensor list
end

network(cache::CTMRGCache) = cache.network
graph(cache::CTMRGCache) = graph(network(cache))
messages(cache::CTMRGCache) = cache.messages
contraction_sequences(cache::CTMRGCache) = nothing

function Base.copy(cache::CTMRGCache)
    return CTMRGCache(
        copy(cache.network), cache.embedding, cache.rules, cache.env_maxdim, cache.projector,
        copy(cache.bonds), copy(cache.sides), copy(cache.messages), copy(cache.corners), copy(cache.projectors),
        cache.sequences
    )
end

function CTMRGCache(
        network, env_maxdim::Integer;
        positions = nothing,
        projector::Symbol = :svd,
    )
    env_maxdim > 0 || throw(ArgumentError("env_maxdim must be positive."))
    projector in (:svd, :eig) || throw(ArgumentError("projector must be :svd or :eig, got $(repr(projector))"))
    if projector === :eig && has_symmetry(network isa AbstractForm ? ket(network) : network)
        throw(ArgumentError("CTMRG with a symmetry requires projector = :svd."))
    end
    emb = planar_embedding(graph(network); positions)
    rules = ctmrg_rules(emb; jacobi = projector === :eig)
    return fresh_cache(network, emb, rules, env_maxdim, projector, Dict{Any, Any}())
end

# A fresh cache on `network`, which has the graph of `cache`, with the embedding, rules and
# contraction orders of `cache`: for a network whose bonds have changed dimension.
CTMRGCache(network, cache::CTMRGCache) =
    fresh_cache(network, cache.embedding, cache.rules, cache.env_maxdim, cache.projector, cache.sequences)

function fresh_cache(network, emb::PlanarEmbedding{V}, rules::CTMRGRules{V}, env_maxdim, projector, sequences) where {V}
    T, I = tensor_type(network), index_type(network)
    bonds = Dict{Tuple{V, V}, Vector{I}}()
    for e in edges(graph(network))
        u, v = src(e), dst(e)
        bonds[(u, v)] = shared_legs(network, u, v)
        bonds[(v, u)] = dag.(bonds[(u, v)])
    end
    sides = Dict{Tuple{V, V}, I}(p => fresh_index(I, 1; tags = "Link,ctm") for p in Iterators.flatten(rules.interfaces))
    cache = CTMRGCache(
        network, emb, rules, Int(env_maxdim), projector,
        bonds, sides, Dictionary{Edge, T}(), Dict{Tuple{V, Int}, T}(),
        Dict{Tuple{V, V}, Tuple{T, T, I}}(), sequences
    )
    initialize_blocks!(cache)
    return cache
end

# Whether the blocks are stale on some bond: a bond whose legs have changed (a new dimension, after
# a truncation or a gate) since they were built.
stale_bonds(cache::CTMRGCache) =
    any(e -> cache.bonds[(src(e), dst(e))] != shared_legs(network(cache), src(e), dst(e)), edges(graph(cache)))

# A message or corner by its recipe part, (:message, (u, v)) or (:corner, (p, f)).
block_tensor(cache::CTMRGCache, (kind, key)) = kind === :message ? cache.messages[Edge(key[1] => key[2])] : cache.corners[key]
function set_block!(cache::CTMRGCache, (kind, key), t)
    kind === :message ? set!(cache.messages, Edge(key[1] => key[2]), t) : (cache.corners[key] = t)
    return cache
end

function shared_legs(network, u, v)
    legs(x) = unique(Iterators.flatten(inds(t) for t in bp_factors(network, x)))
    lv = legs(v)
    return [i for i in legs(u) if i in lv]
end

# Every block starts as a tensor of ones on its legs: the bonds it cuts and its interfaces. On graded
# bonds that would break the symmetry, so they start from the messages of belief propagation.
function initialize_blocks!(cache::CTMRGCache)
    emb = cache.embedding
    ref = first(bp_factors(network(cache), first(vertices(graph(cache)))))
    ones_on(legs) = adapt_like(ref, from_array(ones(scalartype(ref), dim.(legs)...), legs))
    for (u, v) in darts(emb)
        graded = any(isgraded, cache.bonds[(u, v)])
        legs = graded ? empty(cache.bonds[(u, v)]) : copy(cache.bonds[(u, v)])
        for h in (face_of_dart(emb, u, v), face_of_dart(emb, v, u))
            isinner(h) && push!(legs, cache.sides[interface_dart(emb, h, u, other_neighbor(emb, h, u, v))])
        end
        m = ones_on(legs)
        set!(cache.messages, Edge(u => v), graded ? contract(default_message(network(cache), Edge(u => v)), m) : m)
    end
    for (p, f) in corner_keys(emb)
        w = face_walk(emb, f, p)
        cache.corners[(p, f)] = ones_on([cache.sides[interface_dart(emb, f, w[end], p)], cache.sides[interface_dart(emb, f, p, w[2])]])
    end
    return cache
end

# The tensors of a recipe. `projectors` and `site` can be overridden (a pass's new projectors, a site
# with an operator inserted); enlarged corners are kept in `memo`, if given, while the blocks don't change.
function recipe_tensors(
        cache::CTMRGCache, parts;
        projectors = cache.projectors,
        site = v -> bp_factors(network(cache), v),
        memo = nothing,
    )
    ts = tensor_type(cache)[]
    for part in parts
        kind = first(part)
        if kind === :site
            append!(ts, site(part[2]))
        elseif kind === :message || kind === :corner
            push!(ts, block_tensor(cache, part))
        elseif kind === :enlarged
            enlarged() = evaluate_recipe(cache, enlarged_recipe(cache.embedding, part[2]...); projectors, site)
            push!(ts, isnothing(memo) ? enlarged() : shared_get!(enlarged, memo, part[2]))
        elseif kind === :inverse
            chain = contract_blocks(cache, [cache.corners[k] for k in part[2]])
            push!(ts, pseudo_inverse(chain, cache.sides[part[3][1]], cache.sides[part[3][2]], PINV_RTOL))
        else
            P = projectors[part[2]]
            push!(ts, part[3] === :A ? P[1] : P[2])
        end
    end
    return ts
end

evaluate_recipe(cache::CTMRGCache, parts; kwargs...) = contract_blocks(cache, recipe_tensors(cache, parts; kwargs...))

# The same lists recur every pass, so contraction orders are kept by the lists' structure.
contract_blocks(cache::CTMRGCache, ts::Vector) = drop_negligible(contract_memoized(cache.sequences, ts))

# A tensor without the entries whose products could be subnormal numbers, on which a CPU is many times
# slower. They are this small relative to its largest entry, so its scale does not matter.
drop_negligible(t) = t isa Tensor && t.data isa Vector{<:LinearAlgebra.BlasFloat} ? drop_negligible(t, t.data) : t
function drop_negligible(t, data::Vector{T}) where {T}
    parts(x) = reinterpret(real(T), x)     # real and imaginary parts on their own
    cut = sqrt(floatmin(real(T))) * maximum(abs, parts(data); init = zero(real(T)))
    any(x -> !iszero(x) && abs(x) < cut, parts(data)) || return t
    t = copy(t)     # tensors can share their entries
    map!(x -> abs(x) < cut ? zero(x) : x, parts(t.data), parts(t.data))
    return t
end

# The relative cutoff regularising the pseudo-inverses some corner updates use.
const PINV_RTOL = 1.0e-3

# The pseudo-inverse N of a two-leg connector M, so that M N M = M (bilinearly). Singular values
# below `rtol` (relative) are dropped.
function pseudo_inverse(M, l1, l2, rtol)
    U, S, V = tensor_svd(M, [l1])
    cut = rtol * maximum(abs, diagonal(S))
    return dag(contract(U, map_diag(s -> abs(s) > cut ? inv(s) : zero(s), S), V), [l1])
end

# B with a new leg of dimension one, and that leg.
function with_trivial_leg(B, tags)
    c = fresh_index(index_type(typeof(B)), 1; tags)
    return contract(B, adapt_like(B, onehot(scalartype(B), c => 1))), c
end

# A block as a column on the interface `ins`: its other legs fused, normalised.
function block_column(B, ins)
    B = B / norm(B)
    rest = uniqueinds(B, ins)
    isempty(rest) && return with_trivial_leg(B, "Link,col")
    C = combiner(rest; tags = "Link,col")
    return B * C, combinedind(C)
end

# Blocks side by side, as the direct sum of their columns.
function stack_blocks(blocks, ins)
    acc, c = block_column(first(blocks), ins)
    for B in blocks[2:end]
        col, cB = block_column(B, ins)
        acc, c = directsum(acc => c, col => cB; tags = "Link,col")
    end
    return acc
end

# One side of an interface reduced to its triangular factor (B = QR) when that makes it smaller.
function block_triangular(B, ins)
    rest = uniqueinds(B, ins)
    isempty(rest) && return first(with_trivial_leg(B, "Link,qr"))
    !isgraded(B) && dim(rest) <= dim(ins) && return B
    _, R = reduced_split(B, rest)
    return R
end

# The projector pair at an interface, from the blocks on its left (A) and right (B): with the
# truncated SVD AᵀB = U S V†, P_A = B V S^(-1/2) and P_B = S^(-1/2) U† Aᵀ, so that Aᵀ P_A P_B B = Aᵀ B
# at full rank. The pairing is bilinear because the network contracts the two sides plainly.
function projector_pair(left, right, ins, maxdim)
    # only blocks with every leg of the interface can be stacked into columns on it
    covers(B) = all(i -> i in inds(B), ins)
    side(blocks) = block_triangular(length(blocks) == 1 ? only(blocks) : stack_blocks(filter(covers, blocks), ins), ins)
    A, B = side(left), side(right)
    C = contract(A, B)
    rows = uniqueinds(A, ins)
    solver = C isa Tensor ? (; matrix_svd = M -> leading_svd(M, maxdim)) : (;)     # an ITensor brings its own
    U, S, V = truncated_svd(C, rows; trunc = truncation_strategy(; maxdim, rtol = 1.0e-12), solver...)
    u, v = inds(S)
    whiten = dag(map_diag(x -> inv(sqrt(x)), S), [u])
    PA = contract(B, dag(V, [v]), whiten)
    PB = contract(dag(U, [u]), A, whiten)
    w = only(uniqueinds(PA, ins))
    return PA, replaceind(PB, only(uniqueinds(PB, ins)), dag(w)), w
end

# A random isometry for the first pass: lossless at lossless env_maxdim, so that pass is already exact.
function random_projector(cache::CTMRGCache, ins, rng)
    ins = dag.(ins)     # the projector P_A contracts with the legs of the blocks on side A
    k = any(isgraded, ins) ? dag(link_index(ins, dag.(ins), cache.env_maxdim)) : fresh_index(index_type(cache), min(cache.env_maxdim, dim(ins)))
    ref = first(cache.messages)
    Q, _ = tensor_qr(adapt_like(ref, random_tensor(rng, real(scalartype(ref)), [ins; k])), ins)
    return Q, dag(Q, ins), only(uniqueinds(Q, ins))
end

function set_projectors!(cache::CTMRGCache, projectors)
    merge!(cache.projectors, projectors)
    for (I, P) in projectors
        cache.sides[I] = P[3]
    end
    return cache
end

# The legs of interface I on side A: its bonds, and the leg of the interface its ray continues into.
function interface_legs(cache::CTMRGCache, I, side_of)
    J = cache.rules.next[I]
    return isnothing(J) ? cache.bonds[I] : [cache.bonds[I]; side_of(J)]
end

function random_projectors!(cache::CTMRGCache)
    new = empty(cache.projectors)
    rng = Xoshiro(1)    # fixed, so every run of the first pass is the same
    for I in Iterators.flatten(cache.rules.interfaces)
        new[I] = random_projector(cache, interface_legs(cache, I, J -> new[J][3]), rng)
    end
    return set_projectors!(cache, new)
end

# The projectors for a sequential pass, boundary first. The blocks either side of an interface are in
# the previous pass's coordinates, so their leg on the next interface J is first carried into J's new
# ones (by P_B(old) M_J P_A(new) on the p side, P_A(old) M_J P_B(new) on the q side). Where a
# directional corner is projected, which has no enlarged corner behind it, every block projected
# there is stacked in so that each stays lossless.
function carried_projectors!(cache::CTMRGCache)
    emb, rules = cache.embedding, cache.rules
    face((p, q)) = face_of_dart(emb, p, q)
    corners(I) = [(p, face(I)) for p in I]
    # an enlarged corner serves the interfaces either side of it on its face: drop it after the last
    last_level = Dict(k => l for (l, level) in enumerate(rules.interfaces) for I in level for k in corners(I))
    memo = Dict{Any, tensor_type(cache)}()
    new = empty(cache.projectors)
    carry = Dict{Any, tensor_type(cache)}()

    # the projectors at I, and the matrices that carry legs on I from the old projectors to them
    function update_interface(I)
        p, q = I
        f = face(I)
        J = rules.next[I]
        Ql, Qr = connectors(emb, rules.exits, p, q)
        # a block on side A (p's) or B (q's) of I with its connector, its leg on J carried over
        block(Q, side, parts) = (t = evaluate_recipe(cache, [Q; parts]; memo); isnothing(J) ? t : contract(t, carry[(J, side)]))
        left = [block(Ql, :A, [(:enlarged, (p, f))])]
        right = [block(Qr, :B, [(:enlarged, (q, f))])]
        directional = []
        for c in (p, q)
            rules.modes[(c, f)] === :diag && continue
            parts, a = directional_core(emb, c, f, rules.modes[(c, f)])
            a == (c == p ? q : p) && push!(directional, (c, parts))
        end
        if !isempty(directional)
            # the messages out of p and q to their other neighbours on f (f's walk from p is p, q, …)
            w = face_walk(emb, f, p)
            push!(left, block(Ql, :A, first(message_core(emb, p, w[end]))))
            push!(right, block(Qr, :B, first(message_core(emb, q, w[3]))))
            for (c, parts) in directional
                c == p ? push!(left, block(Ql, :A, parts)) : push!(right, block(Qr, :B, parts))
            end
        end
        P = projector_pair(left, right, interface_legs(cache, I, J -> new[J][3]), cache.env_maxdim)
        old = cache.projectors[I]
        carry_A = contract_blocks(cache, isnothing(J) ? [old[2], P[1]] : [old[2], carry[(J, :A)], P[1]])
        carry_B = contract_blocks(cache, isnothing(J) ? [old[1], P[2]] : [old[1], carry[(J, :B)], P[2]])
        return P, carry_A, carry_B
    end

    for (l, level) in enumerate(rules.interfaces)
        enlarge_corners!(memo, cache, Iterators.flatten(corners(I) for I in level))
        for (I, (P, A, B)) in zip(level, independent_map(update_interface, network(cache), level))
            new[I], carry[(I, :A)], carry[(I, :B)] = P, A, B
        end
        filter!(((k, _),) -> last_level[k] > l, memo)
    end
    return set_projectors!(cache, new)
end

# Compute the enlarged corners `memo` lacks, each once.
function enlarge_corners!(memo, cache::CTMRGCache, corners)
    missing_corners = unique(k for k in corners if !haskey(memo, k))
    enlarged = independent_map(k -> evaluate_recipe(cache, enlarged_recipe(cache.embedding, k...)), network(cache), missing_corners)
    foreach((k, t) -> memo[k] = t, missing_corners, enlarged)
    return memo
end

# Eigenvalue projectors for the interfaces of face f. They cut the ring of its enlarged corners,
# Z_f = tr(K_1 ⋯ K_n), and each keeps the dominant invariant subspaces of the ring's transfer matrix
# at that interface (the eigenvalues all the transfer matrices share). A face whose spectrum fits in
# env_maxdim is left to the SVD projector, which is lossless there: these would drop the ring's
# kernel, which other faces see. `nothing` also if a block has legs beyond its two interfaces.
function eig_projectors(cache::CTMRGCache, f, ins_of, memo)
    emb, exits = cache.embedding, cache.rules.exits
    w = face_vertices(emb, f)
    n = length(w)
    I = [(w[k], w[mod1(k + 1, n)]) for k in 1:n]
    ins = [ins_of(I[k]) for k in 1:n]
    before(k) = ins[mod1(k - 1, n)]
    K = map(1:n) do k
        _, Qr = connectors(emb, exits, I[mod1(k - 1, n)]...)
        Ql, _ = connectors(emb, exits, I[k]...)
        return evaluate_recipe(cache, [Qr; (:enlarged, (w[k], f)); Ql]; memo)
    end
    all(k -> issetequal(inds(K[k]), [before(k); ins[k]]), 1:n) || return nothing
    # the ring's eigenproblem is small and runs on the CPU
    mats = [to_cpu(matrix(K[k], before(k), ins[k])) for k in 1:n]
    # The ring is a product of n blocks, so its eigenvalues are only known to about N ε ∏‖K‖
    noise = maximum(size.(mats, 2)) * eps(real(eltype(first(mats)))) * prod(norm, mats)
    bases = ring_bases(mats, min(cache.env_maxdim, minimum(size.(mats, 2))), noise)
    isnothing(bases) && return nothing
    projectors = empty(cache.projectors)
    for k in 1:n
        function basis(X, tags)
            c = fresh_index(index_type(cache), size(X, 2); tags)
            return from_array(reshape(X, dim.(ins[k])..., size(X, 2)), [ins[k]; c])
        end
        V, W = basis(bases[1][k], "Link,right"), basis(bases[2][k], "Link,left")
        projectors[I[k]] = projector_pair([adapt_like(K[k], W)], [adapt_like(K[k], V)], ins[k], cache.env_maxdim)
    end
    return projectors
end

# Right and left bases of the kept invariant subspace at every interface of a ring, or `nothing` if
# the face is left to the SVD projector. They are found at the last interface and carried around the
# ring by the blocks.
function ring_bases(mats, r, noise)
    n = length(mats)
    found = two_sided_bases(mats, r, noise)
    isnothing(found) && return nothing
    orthonormal(X) = Matrix(qr(X).Q)[:, 1:size(X, 2)]
    Vs = Vector{Matrix}(undef, n)
    Ws = Vector{Matrix}(undef, n)
    Vs[n], Ws[n] = found
    for k in n:-1:2
        Vs[k - 1] = orthonormal(mats[k] * Vs[k])
    end
    for k in 1:(n - 1)
        Ws[k] = orthonormal(transpose(mats[k]) * Ws[mod1(k - 1, n)])
    end
    return Vs, Ws
end

# Rings up to this size are solved on the whole space.
const DENSE_RING = 400

# Right and left bases (orthonormal) of the ring's kept invariant subspace, by a two-sided block
# Krylov-Schur: block Krylov bases for the ring and its transpose, and a Rayleigh-Ritz on the pencil
# (Wᵀ R V, Wᵀ V), so that both sides belong to the same Ritz values; restarted from the leading Schur
# directions, and on the whole space for small rings. At most r are kept, never splitting eigenvalues
# that are equal at working precision (or a conjugate pair). `nothing` if the spectrum fits in r
# above the `noise` (the SVD projector is lossless there), or if there is no gap to cut at, or no
# convergence.
function two_sided_bases(mats, r, noise)
    N = size(mats[end], 2)
    T = eltype(first(mats))
    ring(x) = foldr(*, mats; init = x)
    ringᵀ(y) = foldl((y, K) -> transpose(K) * y, mats; init = y)
    orthonormal(X) = Matrix(qr(X).Q)[:, 1:size(X, 2)]
    dense = N <= DENSE_RING
    b = min(max(r + 4, 2r), N)
    depth = min(3, max(1, N ÷ b))
    rng = Xoshiro(N)
    V, W = orthonormal(randn(rng, T, N, b)), orthonormal(randn(rng, T, N, b))
    gap = 1000 * eps(real(T))
    for _ in 1:50
        if dense
            Vk = Wk = Matrix{T}(LinearAlgebra.I, N, N)
        else
            Vk, Wk = block_krylov(ring, V, depth, N), block_krylov(ringᵀ, W, depth, N)
            d = min(size(Vk, 2), size(Wk, 2))
            Vk, Wk = Vk[:, 1:d], Wk[:, 1:d]
        end
        M = transpose(Wk) * Vk
        F = schur(complex(M \ (transpose(Wk) * ring(Vk))))
        order = sortperm(abs.(F.values); rev = true)
        λ1 = abs(F.values[order[1]])
        a = abs.(F.values[order]) ./ λ1
        k = findlast(j -> (j < length(a) ? a[j] - a[j + 1] : a[j]) >= gap, 1:min(r, length(a)))
        isnothing(k) && return nothing
        right, left = leading_pencil_bases(F, order, M, k)
        Vo, Wo = orthonormal(Vk * right), orthonormal(Wk * left)
        RVo, RᵀWo = ring(Vo), ringᵀ(Wo)
        residual = max(norm(RVo - Vo * (Vo' * RVo)), norm(RᵀWo - Wo * (Wo' * RᵀWo))) / λ1
        if dense || residual <= max(10 * noise / λ1, 100 * eps(real(T)))
            (k >= N || (k < length(a) && a[k + 1] * λ1 <= noise)) && return nothing
            return Vo, Wo
        end
        right, left = leading_pencil_bases(F, order, M, min(b, length(order)))
        V, W = orthonormal(Vk * right), orthonormal(Wk * left)
    end
    return nothing
end

# Orthonormal [X, A X, …, A^(m−1) X] for X orthonormal, without the directions already in the span
# (a breakdown), and at most `maxdim` wide.
function block_krylov(apply, X, m, maxdim)
    blocks = [X]
    total = size(X, 2)
    for _ in 2:m
        Y = apply(blocks[end])
        scale = norm(Y)
        for _ in 1:2, B in blocks
            Y -= B * (B' * Y)
        end
        F = svd(Y)
        keep = min(count(>(1000 * eps(real(eltype(Y))) * scale), F.S), maxdim - total)
        keep == 0 && break
        push!(blocks, F.U[:, 1:keep])
        total += keep
    end
    return reduce(hcat, blocks)
end

# The pencil's right and left coordinates (in the Krylov bases) of the invariant subspace of its k
# eigenvalues of largest modulus, from one Schur form F of M \ (Wᵀ R V): the right ones are its leading
# Schur vectors, the left ones the rows [I X] Z⁻¹ (X from a Sylvester solve), brought back through M.
function leading_pencil_bases(F, order, M, k)
    keep = falses(length(F.values))
    keep[order[1:k]] .= true
    G = ordschur!(LinearAlgebra.Schur(copy(F.T), copy(F.Z), copy(F.values)), keep)
    T, Z = G.T, G.Z
    n = size(T, 1)
    X = k == n ? zeros(eltype(T), k, 0) : sylvester(T[1:k, 1:k], -T[(k + 1):end, (k + 1):end], -T[1:k, (k + 1):end])
    Lt = [Matrix{eltype(T)}(LinearAlgebra.I, k, k) X] / Z
    return Z[:, 1:k], transpose(M) \ transpose(Lt)
end

function recompute_block(cache::CTMRGCache, block; kwargs...)
    rules = cache.rules
    t = evaluate_recipe(cache, block_recipe(cache.embedding, rules.exits, rules.modes, block); kwargs...)
    return t / norm(t)
end

# A sequential pass: new projectors, then every block once, one level after another.
function sequential_pass!(cache::CTMRGCache)
    isempty(cache.projectors) ? random_projectors!(cache) : carried_projectors!(cache)
    foreach(level -> recompute_blocks!(cache, level), cache.rules.blocks)
    return cache
end

function recompute_blocks!(cache::CTMRGCache, blocks; kwargs...)
    updated = independent_map(block -> recompute_block(cache, block; kwargs...), network(cache), blocks)
    foreach((block, t) -> set_block!(cache, block, t), blocks, updated)
    return cache
end

# A Jacobi pass: new projectors, then every block, all from the blocks of the previous pass.
function jacobi_pass!(cache::CTMRGCache)
    emb, rules = cache.embedding, cache.rules
    memo = enlarge_corners!(Dict{Any, tensor_type(cache)}(), cache, corner_keys(emb))
    ins(I) = interface_legs(cache, I, J -> cache.sides[J])
    new = empty(cache.projectors)
    if cache.projector === :eig
        pairs = independent_map(f -> eig_projectors(cache, f, ins, memo), network(cache), eachindex(faces(emb)))
        foreach(P -> isnothing(P) || merge!(new, P), pairs)
    end
    left = [I for I in Iterators.flatten(rules.interfaces) if !haskey(new, I)]
    pairs = independent_map(network(cache), left) do (p, q)
        f = face_of_dart(emb, p, q)
        Ql, Qr = connectors(emb, rules.exits, p, q)
        Bw = evaluate_recipe(cache, [Ql; (:enlarged, (p, f))]; memo)
        Be = evaluate_recipe(cache, [Qr; (:enlarged, (q, f))]; memo)
        return projector_pair([Bw], [Be], ins((p, q)), cache.env_maxdim)
    end
    foreach((I, P) -> new[I] = P, left, pairs)
    recompute_blocks!(cache, block_keys(emb); projectors = new, memo)
    return set_projectors!(cache, new)
end

"""
    update(cache::CTMRGCache; convergence = :messages, tolerance, maxiter = 30, verbose = false)

Update the corners and messages of a `CTMRGCache` until they converge, or for a fixed number of
passes (`tolerance = nothing`). If a bond of its network has changed since the corners and messages
were built (as after `apply_gates_full_update` on the cache), they are rebuilt from scratch first.

# Arguments
- `cache::CTMRGCache`: The cache to update.

# Keyword Arguments
- `convergence::Symbol = :messages`: What has to converge. `:messages` (for expectation values):
  the environment of every vertex, by the same distance BP uses for its messages, 1 − |⟨a, b⟩|² /
  (‖a‖‖b‖)², so a tolerance τ settles the environments to about √τ relative. `:freenergy` (enough for
  the free energy): `freenergy(cache)`, relative, which settles first.
- `tolerance`: Convergence threshold (default `1e-12` for `:messages` and `1e-10` for `:freenergy`,
  the latter never below `100 eps` of the network's precision). With
  `nothing`, exactly `maxiter` passes are run and convergence isn't measured.
- `maxiter::Integer = 30`: Maximum number of passes.
- `verbose::Bool = false`: Print the outcome.

# Returns
- An updated copy of the cache.
"""
function update(
        cache::CTMRGCache;
        convergence::Symbol = :messages,
        tolerance::Union{Real, Nothing} = default_ctmrg_tolerance(cache, convergence),
        maxiter::Integer = 30,
        verbose::Bool = false,
    )
    convergence in (:messages, :freenergy) || throw(ArgumentError("convergence must be :messages or :freenergy, got $(repr(convergence))"))
    # a network whose bonds have changed dimension since the blocks were built needs fresh blocks
    cache = stale_bonds(cache) ? CTMRGCache(copy(network(cache)), cache) : copy(cache)
    pass! = isnothing(cache.rules.blocks) ? jacobi_pass! : sequential_pass!
    signal() = convergence === :messages ? vertex_environments(cache) : freenergy(cache)
    change(a, b) = convergence === :messages ? maximum(message_diff.(a, b)) : abs(a - b) / max(1, abs(a))
    previous = nothing
    function step!()
        pass!(cache)
        isnothing(tolerance) && return nothing
        current = signal()
        c = isnothing(previous) ? nothing : change(current, previous)
        previous = current
        return c
    end
    iterate_to_convergence(step!, maxiter, tolerance; name = "CTMRG ($convergence)", verbose)
    return cache
end

# The default convergence threshold. The free energy is computed in the network's precision, so its
# threshold can't be finer than that.
default_ctmrg_tolerance(cache::CTMRGCache, convergence) =
    convergence === :messages ? 1.0e-12 : max(1.0e-10, 100 * eps(real(scalartype(network(cache)))))

# The environment of every vertex: its messages and corners, contracted. On a state it is applied to
# the vertex's ket, rather than formed with its D^(2 × degree) entries.
function vertex_environments(cache::CTMRGCache)
    ψ = network(cache)
    return independent_map(ψ, collect(vertices(cache))) do v
        ts = recipe_tensors(cache, vertex_environment(cache.embedding, v))
        return contract_blocks(cache, ψ isa TensorNetworkState ? vcat(ts, [ψ[v]]) : ts)
    end
end

"""
    incoming_messages(cache::CTMRGCache, vertices)

The environment of one vertex, or of the two ends of an edge: the messages into it and the
corners around it.
"""
incoming_messages(cache::CTMRGCache, vs::Vector) = recipe_tensors(cache, environment_recipe(cache, vs))

"""
    freenergy(cache::CTMRGCache)

The free energy `-ln Z` of the network, `ln Z` from the cache by the standard CTM estimator,
`Σ_v ln Z_v − Σ_e ln Z_e + Σ_f ln Z_f`: `Z_v` closes vertex `v` (its site, messages and corners), `Z_e`
is the cut across edge `e` (its two messages and the corners between them) and `Z_f` the ring of face
`f`'s corners. Every message and corner enters with net count zero, so their normalisations drop out.
With `env_maxdim = 1` the corners are scalars and this is the Bethe free energy of the messages.
"""
function freenergy(cache::CTMRGCache)
    emb = cache.embedding
    g = graph(emb)
    # no memo: no enlarged corner recurs
    lnZ(recipes) = sum(independent_map(parts -> principal_log(scalar(evaluate_recipe(cache, parts))), network(cache), recipes); init = 0.0)
    return lnZ([edge_cut(emb, src(e), dst(e)) for e in edges(g)]) -
        lnZ([vertex_region(emb, v) for v in vertices(g)]) - lnZ([face_cut(emb, f) for f in eachindex(faces(emb))])
end

# A CTMRG cache closes regions of one vertex or of the two ends of an edge.
function observable_region(cache::CTMRGCache, vs)
    length(vs) == 1 || (length(vs) == 2 && has_edge(graph(cache), vs...)) ||
        error("alg = \"ctmrg\" supports regions of one vertex or the two ends of an edge; got $vs.")
    return vs
end

# The environment of, and the closed region around, such a region.
function environment_recipe(cache::CTMRGCache, region)
    region = observable_region(cache, region)
    return length(region) == 1 ? vertex_environment(cache.embedding, only(region)) : edge_environment(cache.embedding, region...)
end
function region_recipe(cache::CTMRGCache, region)
    region = observable_region(cache, region)
    return length(region) == 1 ? vertex_region(cache.embedding, only(region)) : edge_region(cache.embedding, region...)
end

# The region's sites, with operators from `op_strings`, contracted against its environment. The
# closed region's recipe orders the contraction through enlarged corners.
function contract_region(cache::CTMRGCache, region, op_strings::Function)
    site = v -> norm_factors(network(cache), [v]; op_strings)
    return evaluate_recipe(cache, region_recipe(cache, region); site)
end

region_scalar(cache::CTMRGCache, region, op_strings::Function) = scalar(contract_region(cache, region, op_strings))

# Messages and factors as for any cache, and the corners and projectors with them.
function Adapt.adapt_structure(to, cache::CTMRGCache)
    cache = adapt_factors(to, adapt_messages(to, cache))
    for (k, c) in cache.corners
        cache.corners[k] = adapt(to)(c)
    end
    for (I, (PA, PB, k)) in cache.projectors
        cache.projectors[I] = (adapt(to)(PA), adapt(to)(PB), k)
    end
    return cache
end
