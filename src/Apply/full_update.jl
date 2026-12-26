#=
Full update: apply a two-site gate and truncate the bond to maximise the fidelity in the bond's
environment. For a gate on (v₁, v₂):
  1. Split ψᵥ = Qᵥ Rᵥ and contract the environment with the Qs into N, on the legs of R₁, R₂.
  2. Make N Hermitian and positive definite, its eigenvalues shifted by `regularization` so no
     direction of the bond drops out of the objective.
  3. Gauge each Rᵢ with the square root of its leg's reduced environment (shifted by δ).
  4. Start from the truncated SVD, then sweep, each tensor in turn solving a small linear system.
  5. Re-split with an SVD, undo the gauge, and multiply back the Qs.
N is contracted where the tensors are (on a GPU, if they are there); the rest runs on the CPU.
With a symmetry, the matrices of steps 2 to 4 are full ones on the basis states of their legs, with the
zeros between the blocks. They act on the ket as `matrix` represents it, so fermions need no more signs.
=#

# ψᵥ = Qᵥ Rᵥ with Rᵥ on `keep` (the site and the bond) and a new leg rᵥ. A tensor with no other
# legs gets a trivial Qᵥ on a dimension-one rᵥ.
function split_reduced(ψv::Tensor, keep)
    outer = setdiff(inds(ψv), keep)
    if isempty(outer)
        r = new_index(1; tags = "r")
        one_r = adapt_like(ψv, from_array(ones(scalartype(ψv), 1), [r]))
        return one_r, contract(ψv, one_r), r
    end
    Q, R = reduced_split(ψv, outer)
    return Q, R, commonind(Q, R)
end

# Reuse the old bond when possible. A resized SVD bond can be primed, but the
# symmetric gauge expects the ket bond at level zero and its bra at level one.
function keep_bond_index(A::Tensor, B::Tensor, b)
    c = commonind(A, B)
    bond = same_space(c, b) ? b : noprime(c)
    return replaceind(A, c, bond), replaceind(B, c, bond)
end

# The bra of a tensor on the reduced legs: conjugated with its virtual legs primed and its site
# legs `sinds` left unprimed, since they are shared with the ket.
reduced_bra(t::Tensor, sinds) = replaceinds(dag(prime(t)), prime.(sinds), sinds)

# The Hermitian square root of ρ + δ λₘₐₓ, for ρ positive semi-definite with largest eigenvalue
# λₘₐₓ, and its inverse.
function regularized_sqrt(ρ::AbstractMatrix; δ)
    λ, U = LinearAlgebra.eigen(LinearAlgebra.Hermitian((ρ + ρ') / 2))
    λ = max.(λ, 0) .+ δ * maximum(λ)
    return U * LinearAlgebra.Diagonal(sqrt.(λ)) * U', U * LinearAlgebra.Diagonal(inv.(sqrt.(λ))) * U'
end

# Apply the matrix `M` to the leg `r` of `t`, in place of `r`.
function apply_to_leg(M::AbstractMatrix, t::Tensor, r)
    Mt = from_matrix(M, [prime(dag(r))], [dag(r)])      # r is the leg of Q, so t has its dual
    return replaceinds(contract(t, Mt), [prime(r)], [r])
end

# f applied to the eigenvalues of the Hermitian matrix A.
function hermitian_map(f, A)
    λ, W = LinearAlgebra.eigen(LinearAlgebra.Hermitian((A + A') / 2))
    return W * LinearAlgebra.Diagonal(f.(λ)) * W'
end

# The environment tensors on Q's side of the bond: those sharing a leg with Q, then, until none is
# added, any whose links to the other environment tensors all stay within the side.
function bond_side(envs, Q)
    side = Set(i for (i, t) in enumerate(envs) if hascommoninds(t, Q))
    links(i) = [j for j in eachindex(envs) if j != i && hascommoninds(envs[i], envs[j])]
    grown = true
    while grown
        grown = false
        for i in eachindex(envs)
            i in side && continue
            l = links(i)
            if !isempty(l) && all(in(side), l)
                push!(side, i)
                grown = true
            end
        end
    end
    return sort!(collect(side))
end

# The bond's environment contracted with the Qs of its ends and their conjugates: each end's half
# first, then the halves, so every list is short enough for the exact order search.
function bond_environment(envs, Q₁, Q₂, sequences)
    side₁, side₂ = bond_side(envs, Q₁), bond_side(envs, Q₂)
    if isempty(side₁) || isempty(side₂) || !isempty(intersect(side₁, side₂))
        return contract_memoized(sequences, vcat(envs, Tensor[Q₁, Q₂, dag(prime(Q₁)), dag(prime(Q₂))]))
    end
    half₁ = contract_memoized(sequences, vcat(envs[side₁], Tensor[Q₁, dag(prime(Q₁))]))
    half₂ = contract_memoized(sequences, vcat(envs[side₂], Tensor[Q₂, dag(prime(Q₂))]))
    rest = envs[setdiff(eachindex(envs), side₁, side₂)]
    return contract_memoized(sequences, vcat(rest, Tensor[half₁, half₂]))
end

"""
    full_update(o, ψ₁, ψ₂, envs; maxdim, cutoff = nothing, gauge_fix = true, maxsweeps = 100,
                tol = 1e-8, regularization = 1e-10, gauge_regularization = 1e-8)

Apply the two-site gate `o` to the tensors `ψ₁`, `ψ₂` of neighbouring vertices and truncate their
shared bond to maximise the fidelity of the result in the environment `envs` (tensors of the norm
network with the bra's virtual legs primed, as returned by `incoming_messages`).
If they conserve a charge, so does the result, and each charge keeps the number of bond states that the
starting SVD gives it.

# Keyword Arguments
- `maxdim::Integer`: The maximum bond dimension.
- `randomized::Bool = false`: Allow a randomized SVD of the initial reduced gate
  when the requested rank is small. The final balancing SVD stays exact.
- `cutoff`: A singular value cutoff, as in `simple_update`, applied to the starting SVD.
- `gauge_fix`: Whether to gauge the tensors with the square roots of the environment of each leg
  first, which conditions the optimisation.
- `maxsweeps`, `tol`: The sweeps stop after `maxsweeps`, or once the fidelity changes by less than
  `tol` (relative).
- `regularization`: Every eigenvalue of the environment (scaled to a largest of one) is raised by
  this amount, so no direction of the bond drops out of the objective.
- `gauge_regularization`: The same shift for the environments of each leg used by the gauge.

# Returns
The new tensors and diagnostics: `fidelity` in the environment (after the sweeps) and
`initial_fidelity` (of the starting SVD); the environment's `negativity` and `nonhermiticity` (the
relative norms of its negative eigenvalues and anti-Hermitian part) and `condition` (after the
shift); `sweeps`; and the bond's `singular_values` in the gauged frame.
"""
function full_update(
        o::Tensor, ψ₁::Tensor, ψ₂::Tensor, envs::Vector{<:Tensor};
        maxdim::Integer, cutoff = nothing, randomized::Bool = false, gauge_fix = true, maxsweeps = 100, tol = 1.0e-8,
        regularization = 1.0e-10, gauge_regularization = 1.0e-8, sequences = Dict{Any, Any}(),
    )
    b = commonind(ψ₁, ψ₂)
    s₁, s₂ = commonind(ψ₁, o), commonind(ψ₂, o)
    Q₁, R₁, r₁ = split_reduced(ψ₁, [s₁, b])
    Q₂, R₂, r₂ = split_reduced(ψ₂, [s₂, b])
    d₁, d₂ = dim(r₁), dim(r₂)
    Θ = to_cpu(apply(o, contract(R₁, R₂)))

    # 1. the reduced environment, rows on the bra legs, rotated to a real positive trace (CTMRG
    # corners carry arbitrary phases)
    N = bond_environment(envs, Q₁, Q₂, sequences)
    Nm = to_cpu(matrix(N, (prime(r₁), prime(r₂)), (r₁, r₂)))
    τ = LinearAlgebra.tr(Nm)
    iszero(τ) || (Nm = Nm * (conj(τ) / abs(τ)))
    nonhermiticity = LinearAlgebra.norm(Nm - Nm') / (2 * LinearAlgebra.norm(Nm))

    # 2. Hermitian, positive definite, N = X X†
    λ, W = LinearAlgebra.eigen(LinearAlgebra.Hermitian((Nm + Nm') / 2))
    negativity = LinearAlgebra.norm(min.(λ, 0)) / LinearAlgebra.norm(λ)
    λ = max.(λ, 0) ./ maximum(λ) .+ regularization
    condition = maximum(λ) / minimum(λ)
    X = W * LinearAlgebra.Diagonal(sqrt.(λ))

    # 3. gauge fix
    if gauge_fix
        X₁ = reshape(X, d₁, :)
        X₂ = reshape(permutedims(reshape(X, d₁, d₂, :), (2, 1, 3)), d₂, :)
        L₁, L₁⁻¹ = regularized_sqrt(X₁ * X₁'; δ = gauge_regularization)
        L₂, L₂⁻¹ = regularized_sqrt(X₂ * X₂'; δ = gauge_regularization)
        X = kron(L₂⁻¹, L₁⁻¹) * X
        Θ = apply_to_leg(L₂, apply_to_leg(L₁, Θ, r₁), r₂)
    end
    Θ̄ = reduced_bra(Θ, [s₁, s₂])
    Ñ = from_matrix(X * X', dag.([prime(r₁), prime(r₂)]), dag.([r₁, r₂]))
    nΘ = real(scalar(contract([Θ̄, Ñ, Θ])))

    # 4. start from the truncated SVD, then sweep
    A, B, _, _ = factorize_svd(Θ, [r₁, s₁]; ortho = "none", maxdim, cutoff, randomized, tags = tags(b))
    c = commonind(A, B)
    ĀB̄Ñ = contract([reduced_bra(A, [s₁]), reduced_bra(B, [s₂]), Ñ])
    initial_fidelity = abs2(scalar(contract(ĀB̄Ñ, Θ))) / (real(scalar(contract([ĀB̄Ñ, A, B]))) * nΘ)

    # with `other` fixed, the tensor maximising the fidelity (K x = h), and that fidelity. `bond` is its
    # leg c. K is positive as `gram(K)`, which acts on x with the parity of the legs concerned.
    function solve(other, s_other, r, bond, s)
        ōÑ = contract(reduced_bra(other, [s_other]), Ñ)
        n = dim(r) * dim(c)
        rows = (prime(r), prime(c))
        K = contract(ōÑ, other)
        Km = matrix(gram(K), rows, (r, c))
        hm = matrix(contract(ōÑ, Θ), rows, (s,))
        Km = (Km + Km') / 2
        ε = regularization * real(LinearAlgebra.tr(Km)) / n
        # if rounding makes the Cholesky factorisation fail, solve on the eigenvalues above ε
        F = LinearAlgebra.cholesky(LinearAlgebra.Hermitian(Km + ε * LinearAlgebra.I); check = false)
        x = LinearAlgebra.issuccess(F) ? F \ hm : hermitian_map(λ -> λ > ε ? inv(λ) : zero(λ), Km) * hm
        return twist(from_matrix(x, [dag(r), bond], [dag(s)]), outward(K, [r, c])),
            abs2(LinearAlgebra.dot(x, hm)) / (real(LinearAlgebra.dot(x, Km * x)) * nΘ)
    end

    f = initial_fidelity
    sweeps = 0
    for sweep in 1:maxsweeps
        A, _ = solve(B, s₂, r₁, c, s₁)
        B, f_new = solve(A, s₁, r₂, dag(c), s₂)
        sweeps = sweep
        converged = abs(f_new - f) <= tol * abs(f_new)
        f = f_new
        converged && break
    end

    # 5. balance the bond (its dimension already chosen by the starting SVD), undo the gauge
    A, B, S, _ = factorize_svd(contract(A, B), [r₁, s₁]; ortho = "none", maxdim = dim(c), cutoff = nothing, tags = tags(b))
    if gauge_fix
        A = apply_to_leg(L₁⁻¹, A, r₁)
        B = apply_to_leg(L₂⁻¹, B, r₂)
    end
    A, B = keep_bond_index(A, B, b)

    diagnostics = (;
        fidelity = f, initial_fidelity, negativity, nonhermiticity, condition, sweeps,
        singular_values = adapt(TensorInterface.storage_family(datatype(Q₁)), S),
    )
    return contract(Q₁, adapt_like(Q₁, A)), contract(Q₂, adapt_like(Q₂, B)), diagnostics
end

# The gate applied with no environment and the bond split by a truncated SVD, with its singular
# values. With `exact`, nothing above rounding is truncated, or `nothing` is returned.
function svd_update(o::Tensor, ψ₁::Tensor, ψ₂::Tensor; maxdim::Integer, cutoff = nothing, exact = false)
    b = commonind(ψ₁, ψ₂)
    s₁, s₂ = commonind(ψ₁, o), commonind(ψ₂, o)
    Q₁, R₁, r₁ = split_reduced(ψ₁, [s₁, b])
    Q₂, R₂, r₂ = split_reduced(ψ₂, [s₂, b])
    Θ = apply(o, contract(R₁, R₂))
    if exact
        σ = LinearAlgebra.svdvals(matrix(Θ, (r₁, s₁), (r₂, s₂)))
        kept = count(>(10 * eps(real(scalartype(Θ))) * maximum(σ)), σ)
        0 < kept <= maxdim || return nothing
        maxdim, cutoff = kept, nothing
    end
    A, B, S, _ = factorize_svd(Θ, [r₁, s₁]; ortho = "none", maxdim, cutoff, tags = tags(b))
    A, B = keep_bond_index(A, B, b)
    return contract(Q₁, A), contract(Q₂, B), S
end

# Whether a bond's environment can be trusted: its negativity and non-Hermiticity within `health`.
healthy(d, health) = d.negativity <= health.negativity && d.nonhermiticity <= health.nonhermiticity

# The CTMRG convergence threshold for a state.
default_env_tolerance(ψ) = 1.0e-6

"""
    apply_gates_full_update(circuit, ψ::TensorNetworkState; maxdim, env_maxdim, kwargs...)
    apply_gates_full_update(circuit, cache::CTMRGCache; maxdim, kwargs...)

Apply a sequence of gates to `ψ`, two-site gates by [`full_update`](@ref) in the CTMRG environment
of their bond. The graph must be planar.

The environment is updated, from where it was, before any two-site gate on a tensor changed since the
last update, so a layer of disjoint gates shares one. A gate whose bond can hold the result without
truncation is applied exactly; one whose environment fails the health checks, by a truncated SVD.

Given a `CTMRGCache` (e.g. from a previous call), its environment is carried over and the updated
cache returned. Call `update` on it before measuring.

# Arguments
- `circuit`: A [`Circuit`](@ref), or a vector of gates as tuples `(name, vertices)` or
  `(name, vertices, parameters)`, or as gate tensors.
- `ψ::TensorNetworkState` or `cache::CTMRGCache`: The state, or a CTMRG cache of it.

# Keyword Arguments
- `maxdim::Integer`: The maximum bond dimension of the state.
- `env_maxdim::Integer`: The bond dimension of the CTMRG environment (state method only); it should
  grow with `maxdim`.
- `cutoff = nothing`: A singular value cutoff, as for `apply_gates`. Gates are only applied exactly
  when it is `nothing`.
- `normalize_tensors = true`: Normalise the two tensors after each gate.
- `cache_update_kwargs`: Passed to `update`, merged into `(; tolerance = 1e-6, maxiter = 100)`.
- `randomized = false` allows approximate low-rank SVD in the starting factors and early CTMRG passes.
- `health`: The largest `negativity` and `nonhermiticity` (see `full_update`) before a gate falls
  back to a truncated SVD, merged into `(; negativity = 5e-2, nonhermiticity = 5e-2)`.
- `gauge_fix = true`: Passed to `full_update`.
- `positions`: The planar embedding of the graph (state method only; default: the vertex names,
  when they are coordinates).

# Returns
- The new state (or cache) and each two-site gate's diagnostics: those of `full_update`, with
  `environment` (false for exact gates) and `fallback` (true for health-check fallbacks, whose
  `fidelity` is `NaN`).
"""
function apply_gates_full_update(
        circuit::Vector, ψ::TensorNetworkState; env_maxdim::Integer, positions = nothing, kwargs...
    )
    cache = CTMRGCache(copy(ψ), env_maxdim; positions, projector = :svd)
    cache, diagnostics = full_update_sequence(gate_list(circuit, ψ), cache; kwargs...)
    return network(cache), diagnostics
end

apply_gates_full_update(circuit::Vector, cache::CTMRGCache; kwargs...) =
    full_update_sequence(gate_list(circuit, network(cache)), copy(cache); kwargs...)

gate_list(circuit, ψ) = toitensor(circuit, graph(ψ), siteinds(ψ))
gate_list(gates::AbstractVector{<:Tensor}, ψ) = zip(gates, vertices(gates, ψ))

# Apply the `(gate, vertices)` in `gates` in order to the network of `cache`, which is modified, two-site
# gates by `full_update`; see `apply_gates_full_update`.
function full_update_sequence(
        gates, cache::CTMRGCache;
        maxdim::Integer, cutoff = nothing, normalize_tensors = true, cache_update_kwargs = (;),
        health = (;), gauge_fix = true, randomized::Bool = false,
    )
    cache_update_kwargs = merge((; tolerance = default_env_tolerance(network(cache)), maxiter = 100, randomized), cache_update_kwargs)
    health = merge((; negativity = 5.0e-2, nonhermiticity = 5.0e-2), health)
    g = graph(cache)
    # A carried cache (one with projectors) counts every vertex as changed, so it is updated at the
    # first gate that needs it; `update` rebuilds it if a bond has changed dimension.
    built = !isempty(cache.projectors)
    affected = Set{eltype(vertices(g))}(built ? vertices(g) : [])
    sequences = Dict{Any, Any}()
    diagnostics = NamedTuple[]
    adapt_gate = tensor_adapter(network(cache))
    for (o, vs) in gates
        o = adapt_gate(o)
        if length(vs) == 1
            v = only(vs)
            t = apply(o, network(cache)[v])
            setindex_preserve!(cache, normalize_tensors ? normalize_gate_result(t) : t, v)
            push!(affected, v)
            continue
        end
        length(vs) == 2 && has_edge(g, Edge(vs[1] => vs[2])) ||
            error("full update: two-site gates must act on neighbouring vertices; got $vs.")
        u, v = vs
        ψ = network(cache)
        exact = isnothing(cutoff) ? svd_update(o, ψ[u], ψ[v]; maxdim, exact = true) : nothing
        if isnothing(exact)
            if !built || any(in(affected), vs)
                cache = update(cache; cache_update_kwargs...)
                built = true
                empty!(affected)
            end
            ψ = network(cache)
            a, b, d = full_update(o, ψ[u], ψ[v], incoming_messages(cache, [u, v]); maxdim, cutoff, sequences, gauge_fix, randomized)
            fallback = !healthy(d, health)
            if fallback
                a, b, S = svd_update(o, ψ[u], ψ[v]; maxdim, cutoff)
                d = merge(d, (; fidelity = NaN, initial_fidelity = NaN, sweeps = 0, singular_values = S))
            end
            d = merge(d, (; environment = true, fallback))
        else
            a, b, S = exact
            d = (;
                fidelity = 1.0, initial_fidelity = 1.0, negativity = 0.0, nonhermiticity = 0.0,
                condition = 1.0, sweeps = 0, singular_values = S, environment = false, fallback = false,
            )
        end
        push!(diagnostics, d)
        setindex_preserve!(cache, normalize_tensors ? normalize_gate_result(a) : a, u)
        setindex_preserve!(cache, normalize_tensors ? normalize_gate_result(b) : b, v)
        union!(affected, vs)
    end
    return cache, diagnostics
end
