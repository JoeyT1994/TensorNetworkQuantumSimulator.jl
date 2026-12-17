"""
    register_op!(name, f; sitetype, nsites = 1)
    register_op!(name, f; sitedim = 2, nsites = 1)

Register an operator on `nsites` sites of the same type. Supply a square matrix
or a function `f(d; kwargs...)` returning one, where `d` is the local dimension.
The first site is the most significant in a product such as `kron(A, B)`.

The original dimension-based form accepts a matrix or `f(; kwargs...)`.
Dimensions 2 and 3 refer to spin-1/2 and spin-1 respectively. To use the
operator in a circuit tuple, also call [`register_gate!`](@ref).
"""
function register_op!(name::String, f; nsites::Integer = 1, sitetype = nothing, sitedim = nothing)
    nsites > 0 || throw(ArgumentError("An operator needs at least one site."))
    if isnothing(sitetype)
        d = something(sitedim, 2)
        d isa Integer && d > 0 || throw(ArgumentError("Invalid sitedim $d."))
        site = get!(DIMENSION_SITES, d) do
            SiteType("dimension $d", d)
        end
        build = (d; kw...) -> f(; kw...)
    else
        isnothing(sitedim) || throw(ArgumentError("Pass either sitetype or sitedim."))
        site = site_type(sitetype)
        build = f
    end
    site.operators[(nsites, name)] = f isa AbstractMatrix ? (d; kw...) -> f : build
    return name
end

has_operator(sitetype, name, nsites) = haskey(site_type(sitetype).operators, (nsites, name))

"""
    register_state!(name, v; sitetype)

Register a local state as a vector or a function `v(d)` of the site dimension.
"""
function register_state!(name::String, v; sitetype)
    site_type(sitetype).states[name] = v isa AbstractVector ? d -> v : v
    return name
end

identity_matrix(n; eltype = Float64, kw...) = Matrix{eltype}(LinearAlgebra.I, n, n)

# Haar-random unitary: the Q of a QR decomposition of a Gaussian matrix, with R's diagonal made
# positive.
function random_unitary_matrix(n; eltype = ComplexF64, random_matrix = randn(eltype, n, n), kw...)
    Q, R = LinearAlgebra.qr(random_matrix)
    return Matrix(Q) * LinearAlgebra.Diagonal(sign.(LinearAlgebra.diag(R)))
end

# A matrix on (sites′, sites) as a tensor. Legs are reversed so that, read column-major, the first
# site is the most significant. Integer matrices are promoted to floating point.
function operator_tensor(m::AbstractMatrix, sites::Vector)
    return from_array(float.(m), reverse(prime.(sites)), reverse(sites))
end

"""
    op(name::String, sites...; kwargs...)

Build the operator `name` on `sites` from the package's operator registry.

# Arguments
- `name::String`: The operator name, e.g. `"X"`, `"CNOT"`, `"Rx"`.
- `sites...`: The site indices it acts on.

# Keyword Arguments
- Parameters of the operator, e.g. `θ` for `"Rx"`.

# Returns
- A tensor with legs (sites′..., sites...).
"""
function op(name::AbstractString, sites...; kwargs...)
    isempty(sites) && throw(ArgumentError("op needs at least one site."))
    site = site_type(first(sites))
    d = dim(first(sites))
    n = prod(dim, sites)
    uniform = all(i -> dim(i) == d && site_type(i) === site, Base.tail(sites))
    build = isnothing(site) || !uniform ? nothing : get(site.operators, (length(sites), name), nothing)
    m = if !isnothing(build)
        build(d; kwargs...)
    elseif name in ("Id", "I")
        identity_matrix(n; kwargs...)
    elseif name in ("RandomUnitary", "randU")
        random_unitary_matrix(n; kwargs...)
    else
        label = isnothing(site) ? "dimension $d" : site.name
        uniform || throw(ArgumentError("Operator \"$name\" requires matching site types and dimensions."))
        throw(ArgumentError("No operator \"$name\" on $(length(sites)) site(s) of $label. Register one with register_op!."))
    end
    size(m) == (n, n) || throw(DimensionMismatch("Expected a $n × $n matrix for \"$name\", got $(size(m))."))
    return operator_tensor(m, collect(sites))
end

function basis_vector(d, k)
    v = zeros(d)
    v[k] = 1
    return v
end

"""
    state(name::String, site)

Build a one-leg tensor for a named state on the physical index `site`.
"""
function state(name::AbstractString, site)
    spec = site_type(site)
    d = dim(site)
    if !isnothing(spec)
        build = get(spec.states, name, nothing)
        if !isnothing(build)
            v = build(d)
            size(v) == (d,) || throw(DimensionMismatch("Expected a vector of length $d for \"$name\"."))
            return from_array(float.(v), [site])
        elseif !isnothing(spec.basis_index)
            k = spec.basis_index(name, d)
            if !isnothing(k)
                k isa Integer && 1 <= k <= d || throw(ArgumentError("Invalid basis position $k for $(spec.name)."))
                return from_array(basis_vector(d, k), [site])
            end
        end
    end
    label = isnothing(spec) ? "dimension $d" : spec.name
    throw(ArgumentError("No state \"$name\" on a $label site of dimension $d."))
end
