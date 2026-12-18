# A site and its aliases share their operator and state tables.
mutable struct SiteType
    name::String
    dimension::Union{Int, Function}
    basis_index::Union{Nothing, Function}
    operators::Dict{Tuple{Int, String}, Union{AbstractMatrix, Function}}
    states::Dict{String, Union{AbstractVector, Function}}
end
SiteType(name, dimension, basis_index = nothing) =
    SiteType(name, dimension, basis_index, Dict(), Dict())

# Names and aliases select a basis. Integer keys support the original sitedim API.
const SITE_TYPES = Dict{Union{String, Int}, SiteType}()
site_key(name) = replace(lowercase(name), " " => "")

# Keep the backend's tag as the lookup key when building operators and states.
site_tag(name) = only(tags(new_index(1; tags = name)))
const SITE_TAGS = Dict{typeof(site_tag("Site")), SiteType}()

"""
    register_site!(name; dimension, aliases = (), basis_index = nothing)

Register a site type for this Julia session. `dimension` is a positive integer or
a function of the keywords passed to [`siteinds`](@ref). The optional function
`basis_index(label, d)` maps a state label to a one-based position in the local
basis, returning `nothing` for an unknown label. Named states registered with
[`register_state!`](@ref) take precedence.

```julia
register_site!("Atom"; dimension = 2)
register_state!("ground", [1.0, 0.0]; sitetype = "Atom")
register_op!("N", [0 0; 0 1]; sitetype = "Atom")
```
"""
function register_site!(name::String; dimension, aliases = (), basis_index = nothing)
    if isempty(name) || any(c -> isspace(c) || c == ',', name)
        throw(ArgumentError("Expected a nonempty site name without whitespace or commas."))
    end
    if !(dimension isa Function || (dimension isa Integer && dimension > 0))
        throw(ArgumentError("dimension must be a positive integer or a function."))
    end
    # Backends can silently truncate long tags, losing the site's identity.
    tag = site_tag(name)
    string(tag) == name || throw(ArgumentError("Site name \"$name\" does not fit in an index tag."))
    keys = site_key.((name, aliases...))
    for key in keys
        isempty(key) && throw(ArgumentError("Empty site alias."))
        haskey(SITE_TYPES, key) && throw(ArgumentError("Site type or alias \"$key\" is already registered."))
    end
    site = SiteType(name, dimension, basis_index)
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

function site_type(i::Index)
    site = nothing
    ts = tags(i)
    for k in 1:length(ts)
        tag = ts[k]
        # Indices supplied by the caller may use an alias or have extra tags.
        match = get(SITE_TAGS, tag) do
            get(SITE_TYPES, site_key(string(tag)), nothing)
        end
        isnothing(match) && continue
        if !isnothing(site) && site !== match
            throw(ArgumentError("Conflicting site types on $i."))
        end
        site = match
    end
    isnothing(site) && return get(SITE_TYPES, dim(i), nothing)
    if site.dimension isa Int && dim(i) != site.dimension
        throw(ArgumentError("$(site.name) requires dimension $(site.dimension), got $(dim(i))."))
    end
    return site
end

default_siteinds(g::AbstractGraph; kwargs...) = siteinds("S=1/2", g; kwargs...)

"""
    siteinds(sitetype, g[, d]; inds_per_site = 1, kwargs...)

Create physical indices for the vertices of `g`. Pass any site parameters as
keywords, or supply the local dimension `d` directly. The site type selects
the basis for [`op`](@ref) and [`state`](@ref). For compatibility, overriding
the dimension of `"S=1/2"` or `"S=1"` produces an untyped index.
"""
function siteinds(sitetype::String, g::AbstractGraph, d::Union{Nothing, Integer} = nothing;
        inds_per_site::Integer = 1, kwargs...)
    site = site_type(sitetype)
    if isnothing(d) && site.dimension isa Function
        d = site.dimension(; kwargs...)
    else
        isempty(kwargs) || throw(ArgumentError("Cannot pass site parameters with a fixed dimension."))
        d = something(d, site.dimension)
    end
    d isa Integer && d > 0 || throw(ArgumentError("Expected a positive integer dimension, got $d."))

    tag = site.name
    if site.dimension isa Int && site.dimension != d
        # Legacy spin constructors accept dimension overrides. Leave the index
        # untyped so its dimension determines the basis, as in 0.6.
        get(SITE_TYPES, site.dimension, nothing) === site ||
            throw(ArgumentError("$tag has fixed dimension $(site.dimension)."))
        tag = ""
    end
    vs = collect(vertices(g))
    indices = [Index[new_index(d; tags = tag) for _ in 1:inds_per_site] for _ in vs]
    return Dictionary{vertextype(g), Vector{Index}}(vs, indices)
end
