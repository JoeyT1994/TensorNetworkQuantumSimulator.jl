# Dense reference calculations for the small presets only.
using LinearAlgebra: Diagonal, I, diagm, dot

# In the two-particle basis |i,j⟩, either particle can hop. Only |i,i⟩ costs U.
# The initial state is symmetric, so twice the first particle's marginal gives ⟨Nᵢ⟩.
function exact_density(model, steps)
    (; g, origin, dt, J, U) = model
    n = nvertices(g)
    n <= 9 || throw(ArgumentError("Use a lattice of at most nine sites for the dense reference."))
    h = zeros(n, n)
    for e in edges(g)
        i, j = vertex_index(g, src(e)), vertex_index(g, dst(e))
        h[i, j] = h[j, i] = -J
    end
    H = kron(h, I(n)) + kron(I(n), h)
    pair(i) = (i - 1) * n + i
    for i in 1:n
        H[pair(i), pair(i)] += U
    end
    propagator = exp((-im * steps * dt) * H)
    ψ = reshape(propagator[:, pair(vertex_index(g, origin))], n, n)
    return 2 .* vec(sum(abs2, ψ; dims = 2))
end

# One row per computational basis state. Spin i is bit i-1, with 0 for ↑.
function spin_basis(g)
    n = nvertices(g)
    n <= 9 || throw(ArgumentError("Use a lattice of at most nine sites for the dense reference."))
    states = 0:(2^n - 1)
    z = [isodd(b >> (i - 1)) ? -1.0 : 1.0 for b in states, i in 1:n]
    bonds = [(vertex_index(g, src(e)), vertex_index(g, dst(e))) for e in edges(g)]
    return z, bonds
end

function exact_magnetization(model, steps)
    (; g, fields, signs, J, dt) = model
    z, bonds = spin_basis(g)
    H = diagm(z * fields / 2)
    for (i, j) in bonds, a in axes(z, 1)
        H[a, a] += J * z[a, i] * z[a, j] / 4
        if z[a, i] != z[a, j]
            # The exchange term flips both spins with amplitude J/2.
            b = (a - 1) ⊻ (1 << (i - 1)) ⊻ (1 << (j - 1))
            H[b + 1, a] += J / 2
        end
    end
    initial = findfirst(==(signs), eachrow(z))
    ψ = exp((-im * steps * dt) * H)[:, initial]
    return z' * abs2.(ψ)
end

function exact_scrambling(model, steps)
    (; g, origin, θ, ϕ) = model
    z, bonds = spin_basis(g)
    n = nvertices(g)
    rx = [cos(θ/2) -im*sin(θ/2); -im*sin(θ/2) cos(θ/2)]
    zz = sum(z[:, i] .* z[:, j] for (i, j) in bonds)
    U = (Diagonal(cis.(-ϕ / 2 .* zz)) * reduce(kron, fill(rx, n)))^steps

    # X on the left permutes rows, X on the right permutes columns.
    flip(i) = 1 .+ xor.(0:(2^n - 1), 1 << (i - 1))
    O = U' * U[flip(vertex_index(g, origin)), :]
    return map(1:n) do i
        p = flip(i)
        F = real(dot(O, O[p, p])) / 2^n
        (1 - F) / 2
    end
end
