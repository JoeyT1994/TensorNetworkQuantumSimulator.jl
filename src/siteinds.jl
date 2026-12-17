# A site type defines the local basis. Its dimension can depend on the parameters
# of a particular system, so operator and state builders receive the index dimension.
struct SiteType
    name::String
    dimension::Union{Int, Function}
    basis_index::Union{Nothing, Function}
    operators::Dict{Tuple{Int, String}, Function}
    states::Dict{String, Function}
end
SiteType(name, dimension, basis_index = nothing) =
    SiteType(name, dimension, basis_index, Dict(), Dict())

const SITE_TYPES = Dict{String, SiteType}()
# Compatibility for untyped indices and register_op!(...; sitedim). A named
# site always uses its own definitions, even when its dimension matches a spin.
const DIMENSION_SITES = Dict{Int, SiteType}()

site_key(name) = replace(lowercase(name), " " => "")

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
    tag = only(tags(new_index(1; tags = name)))
    string(tag) == name || throw(ArgumentError("Site name \"$name\" does not fit in an index tag."))
    keys = site_key.((name, aliases...))
    for key in keys
        isempty(key) && throw(ArgumentError("Empty site alias."))
        haskey(SITE_TYPES, key) && throw(ArgumentError("Site type or alias \"$key\" is already registered."))
    end
    site = SiteType(name, dimension, basis_index)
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
    for tag in tags(i)
        site = get(SITE_TYPES, site_key(string(tag)), nothing)
        isnothing(site) && continue
        # Older callers could override a spin's dimension with a positional d.
        if site.dimension isa Int && dim(i) != site.dimension
            break
        end
        return site
    end
    return get(DIMENSION_SITES, dim(i), nothing)
end

function site_dimension(site::SiteType; kwargs...)
    f = site.dimension
    if f isa Int
        isempty(kwargs) || throw(ArgumentError("$(site.name) has fixed dimension $f."))
        return f
    end
    d = f(; kwargs...)
    d isa Integer && d > 0 || throw(ArgumentError("Invalid dimension $d for $(site.name)."))
    return Int(d)
end
site_dimension(name::AbstractString; kwargs...) = site_dimension(site_type(name); kwargs...)

default_siteinds(g::AbstractGraph; kwargs...) = siteinds("S=1/2", g; kwargs...)

"""
    siteinds(sitetype, g[, d]; inds_per_site = 1, kwargs...)

Create physical indices for the vertices of `g`. Pass any site parameters as
keywords, or supply the local dimension `d` directly. Each index carries its
site type for [`op`](@ref) and [`state`](@ref).
"""
function siteinds(sitetype::String, g::AbstractGraph, d::Union{Nothing, Integer} = nothing;
        inds_per_site::Integer = 1, kwargs...)
    site = site_type(sitetype)
    if isnothing(d)
        d = site_dimension(site; kwargs...)
    elseif !isempty(kwargs)
        throw(ArgumentError("Pass either the local dimension or the site parameters."))
    end
    d > 0 || throw(ArgumentError("The local dimension must be positive."))
    if site.dimension isa Int && site.dimension != d && get(DIMENSION_SITES, site.dimension, nothing) !== site
        throw(ArgumentError("$(site.name) has fixed dimension $(site.dimension)."))
    end
    vs = collect(vertices(g))
    indices = [Index[new_index(d; tags = site.name) for _ in 1:inds_per_site] for _ in vs]
    return Dictionary{vertextype(g), Vector{Index}}(vs, indices)
end
