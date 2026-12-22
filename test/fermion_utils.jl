# Exact fermions for the tests: Jordan-Wigner matrices with the modes in the order of the vertices, the
# first one most significant, and random circuits applied both to them and to a tensor network.
g_modes(site) = site == "Fermion" ? [""] : ["up", "dn"]
# The positions of the exact local basis (kron order of the occupations) in the site's own basis
local_order(site) = site == "Fermion" ? [1, 2] : [1, 3, 2, 4]

function exact_annihilator(site, g, name, v)
    spins = g_modes(site)
    modes = [(u, s) for u in vertices(g) for s in spins]
    k = findfirst(==((v, name)), modes)
    m(j) = j < k ? [1.0 0; 0 -1] : j == k ? [0.0 1; 0 0] : [1.0 0; 0 1]
    return reduce(kron, m(j) for j in eachindex(modes))
end

function exact_operator(site, g, name::String, v)
    c(s) = exact_annihilator(site, g, s, v)
    n(s) = c(s)' * c(s)
    name in ("C", "Cup", "Cdn") && return c(name[2:end])
    name in ("Cdag", "Cdagup", "Cdagdn") && return Matrix(c(name[5:end])')
    name == "N" && return sum(n, g_modes(site))
    name == "NupNdn" && return n("up") * n("dn")
    name == "Sz" && return (n("up") - n("dn")) / 2
    name == "S+" && return c("up")' * c("dn")
    name == "S-" && return c("dn")' * c("up")
    error("No exact operator $name.")
end
exact_operator(site, g, names::Vector{String}, vs) = prod(exact_operator(site, g, name, v) for (name, v) in zip(names, vs))
exact_values(site, g, x, obs) = [dot(x, exact_operator(site, g, names, vs), x) / norm(x)^2 for (names, vs) in obs]

# Random one-bond Hamiltonians in every colour of the graph, exponentiated. Returns the network and,
# if `exact`, the state vector.
function evolved_state(rng, site, symmetry, g; odd, pairing, layers, maxdim = nothing, cutoff = nothing, dt = 0.4, exact = true)
    vs = collect(vertices(g))
    s = siteinds(site, g; symmetry)
    labels = site == "Fermion" ? ["1", "0"] : ["↑", "↓"]
    occupied(k) = labels[mod1(k, 2)]
    start = Dict(v => occupied(k) for (k, v) in enumerate(vs))
    if isodd(count(!=("0"), values(start))) != odd
        start[last(vs)] = start[last(vs)] == "0" ? "1" : "0"
    end
    ψ = tensornetworkstate(ComplexF64, v -> start[v], g, s)
    x = ComplexF64[1]
    for v in (exact ? vs : [])
        x = kron(x, basis(4 ÷ (3 - length(g_modes(site))), site, start[v]))
    end
    for _ in 1:layers, es in edge_coloring(g), e in es
        H = Hamiltonian(g)
        u, w = rand(rng, Bool) ? (src(e), dst(e)) : (dst(e), src(e))
        for σ in g_modes(site)
            t = 0.7 + 0.5im * randn(rng)
            H += (["Cdag$σ", "C$σ"], [u, w], t)
            H += (["Cdag$σ", "C$σ"], [w, u], conj(t))
        end
        if pairing
            a, b = first(g_modes(site)), last(g_modes(site))
            H += (["Cdag$a", "Cdag$b"], [u, w], 0.4)
            H += (["C$b", "C$a"], [w, u], 0.4)
        end
        H += (["N", "N"], [u, w], randn(rng))
        H += ("N", u, randn(rng))
        site == "Electron" && (H += ("NupNdn", w, randn(rng)))
        gates = trotter_gates(H, siteinds(ψ), -im * dt; order = 1)
        ψ, _ = apply_gates(gates, ψ; apply_kwargs = (; maxdim, cutoff, normalize_tensors = false))
        exact || continue
        for terms in (filter(t -> length(t[2]) == 1, H.terms), filter(t -> length(t[2]) == 2, H.terms))
            h = sum(c * exact_operator(site, g, names, us) for (names, us, c) in terms)
            x = exp(-im * dt * h) * x
        end
    end
    return ψ, x
end
function basis(d, site, label)
    k = site == "Fermion" ? parse(Int, label) + 1 : findfirst(==(label), ["0", "↓", "↑", "↑↓"])
    return [j == k ? 1.0 : 0.0 for j in 1:(site == "Fermion" ? 2 : 4)]
end

# Densities, hoppings between every pair of sites in both orders, pairings and four-fermion terms
function correlators(site, g; pairing, vs = collect(vertices(g)))
    obs = Tuple[(["N"], [v]) for v in vs]
    for u in vs, w in vs
        u == w && continue
        for σ in g_modes(site)
            push!(obs, (["Cdag$σ", "C$σ"], [u, w]))
        end
        pairing && push!(obs, (["C$(last(g_modes(site)))", "C$(first(g_modes(site)))"], [u, w]))
        site == "Electron" && push!(obs, (["S+", "S-"], [u, w]))
    end
    if length(vs) >= 4
        a, b = first(g_modes(site)), last(g_modes(site))
        push!(obs, (["Cdag$a", "Cdag$b", "C$b", "C$a"], vs[[4, 1, 3, 2]]))
        push!(obs, (["Cdag$a", "N", "C$a"], vs[[3, 1, 4]]))
    end
    return obs
end
