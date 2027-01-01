# A site and its aliases share their operator and state tables.
mutable struct SiteType
    name::String
    dimension::Union{Int, Function}
    basis_index::Union{Nothing, Function}
    charges::Dict{String, Function}         # by the name of the symmetry
    operators::Dict{Tuple{Int, String}, Union{AbstractMatrix, Function}}
    states::Dict{String, Union{AbstractVector, Function}}
end
SiteType(name, dimension, basis_index = nothing, charges = Dict()) =
    SiteType(name, dimension, basis_index, charges, Dict(), Dict())
# A site whose symmetries are all fermionic
always_graded(site::SiteType) = !isempty(site.charges) && all(startswith("f"), keys(site.charges))

# Integer keys support the original sitedim API. Native tags avoid string
# allocations on each call to op and state.
site_key(name) = replace(lowercase(name), " " => "")
site_tag(name) = only(tags(fresh_index(Index, 1; tags = name)))
const SITE_TYPES = Dict{Union{String, Int}, SiteType}()
const SITE_TAGS = Dict{typeof(site_tag("Site")), SiteType}()

function checked_dimension(d)
    d isa Integer && d > 0 || throw(ArgumentError("Expected a positive integer site dimension, got $d."))
    return Int(d)
end

"""
    register_site!(name; dimension, aliases = (), basis_index = nothing, charges = nothing)

Register a site type for this Julia session. `dimension` is a positive integer or
a function of the keywords passed to [`siteinds`](@ref). Pass one alias as a string
or several as a tuple of strings. The optional function
`basis_index(label, d)` maps a label to a one-based basis position or `nothing`.
Named states registered with [`register_state!`](@ref) take precedence. For
`siteinds(...; symmetry = "U1")`, the function `charges(d)` lists the integer
charge of each basis state. To support other symmetries, pass a dictionary from their
names to such functions.
"""
function register_site!(name::String; dimension, aliases = (), basis_index = nothing, charges = nothing)
    if isempty(name) || any(isspace, name) || ',' in name
        throw(ArgumentError("Expected a nonempty site name without whitespace or commas."))
    end
    dimension = dimension isa Function ? dimension : checked_dimension(dimension)
    tag = site_tag(name)
    string(tag) == name || throw(ArgumentError("Site name \"$name\" does not fit in an index tag."))
    aliases isa AbstractString && (aliases = (aliases,))
    keys = site_key.((name, aliases...))
    for key in keys
        isempty(key) && throw(ArgumentError("Empty site alias."))
        haskey(SITE_TYPES, key) && throw(ArgumentError("Site type or alias \"$key\" is already registered."))
    end
    charges = isnothing(charges) ? Dict() : charges isa AbstractDict ? charges : Dict("U1" => charges)
    site = SiteType(name, dimension, basis_index, charges)
    SITE_TAGS[tag] = site
    for key in keys
        SITE_TYPES[key] = site
    end
    return name
end

function site_type(name::AbstractString)
    return get(SITE_TYPES, site_key(name)) do
        throw(ArgumentError("Unknown site type \"$name\". Register it with register_site!."))
    end
end

# The original dimension-based API is also the fallback for untyped indices.
default_site_type(d) = get(SITE_TYPES, d, nothing)

function site_type(i)
    site = nothing
    ts = tags(i)
    for k in 1:length(ts)
        tag = ts[k]
        match = get(SITE_TAGS, tag) do
            get(SITE_TYPES, site_key(string(tag)), nothing)
        end
        isnothing(match) && continue
        isnothing(site) || site === match || throw(ArgumentError("Conflicting site types on $i."))
        site = match
    end
    isnothing(site) && return default_site_type(dim(i))
    if site.dimension isa Int && dim(i) != site.dimension
        throw(ArgumentError("$(site.name) requires dimension $(site.dimension), got $(dim(i))."))
    end
    return site
end

default_siteinds(g::AbstractGraph; kwargs...) = siteinds("S=1/2", g; kwargs...)

"""
    siteinds(sitetype, g[, d]; inds_per_site = 1, symmetry = nothing, kwargs...)

Create physical indices for the vertices of `g`. Pass site parameters as keywords
or supply the local dimension `d` directly. Overriding the dimension of `"S=1/2"`
or `"S=1"` produces an untyped index for compatibility with dimension-based lookup.

With `symmetry = "U1"` the indices carry the U(1) charge of the site type, which is
2Sz for spins and the particle number for bosons, and every tensor built on them is
stored in blocks of definite charge. States then need a definite total charge, and
gates have to conserve it.

The sites `"Fermion"` (spinless) and `"Electron"` always carry a symmetry: `"fZ2"`, the
parity of the number of fermions and the default, `"fU1"`, that number, or for electrons
`"fU1xfU1"`, the numbers of up and down spins. Exchange signs are part of the tensors, so no
ordering of the sites enters.

If there are several indices per site, those in the second
half are the bra copies of the first half and have the opposite charges.
"""
function siteinds(sitetype::String, g::AbstractGraph, d::Union{Nothing, Integer} = nothing;
        inds_per_site::Integer = 1, symmetry::Union{Nothing, String} = nothing, kwargs...)
    site = site_type(sitetype)
    dimension = something(d, site.dimension)
    if dimension isa Function
        dimension = dimension(; kwargs...)
    elseif !isempty(kwargs)
        throw(ArgumentError("Cannot pass site parameters with a fixed dimension."))
    end
    d = checked_dimension(dimension)
    tag = site.name
    if site.dimension isa Int && d != site.dimension
        default_site_type(site.dimension) === site || throw(ArgumentError("$tag has fixed dimension $(site.dimension)."))
        tag = ""
    end
    vs = collect(vertices(g))
    isnothing(symmetry) && always_graded(site) && (symmetry = "fZ2")
    I = DEFAULT_INDEX_TYPE[]
    indices = if isnothing(symmetry)
        [I[fresh_index(I, d; tags = tag) for _ in 1:inds_per_site] for _ in vs]
    else
        symmetry == "U(1)" && (symmetry = "U1")
        q = site_charges(site, d, symmetry)
        is_ket(k) = inds_per_site == 1 || 2k <= inds_per_site
        [I[fresh_index(I, d; tags = tag, charges = is_ket(k) ? q : map(c -> .-c, q), symmetry) for k in 1:inds_per_site] for _ in vs]
    end
    isempty(tag) || isempty(vs) || all(i -> site_type(i) === site, first(indices)) ||
        throw(ArgumentError("The site name \"$tag\" does not fit in an index tag of these tensors."))
    return Dictionary{vertextype(g), Vector{I}}(vs, indices)
end

function site_charges(site, d, symmetry)
    isempty(site.charges) && throw(ArgumentError("$(site.name) has no charges. Register it with register_site!(...; charges = d -> [...])."))
    haskey(site.charges, symmetry) ||
        throw(ArgumentError("$(site.name) has no symmetry $(repr(symmetry)). Choose from $(join(sort!(collect(keys(site.charges))), ", "))."))
    q = collect(site.charges[symmetry](d))
    length(q) == d || throw(DimensionMismatch("Expected $d charges for $(site.name), got $(length(q))."))
    return q
end
