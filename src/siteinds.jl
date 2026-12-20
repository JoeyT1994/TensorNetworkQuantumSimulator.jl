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

# Integer keys support the original sitedim API. Native tags avoid string
# allocations on each call to op and state.
site_key(name) = replace(lowercase(name), " " => "")
site_tag(name) = only(tags(new_index(1; tags = name)))
const SITE_TYPES = Dict{Union{String, Int}, SiteType}()
const SITE_TAGS = Dict{typeof(site_tag("Site")), SiteType}()

function checked_dimension(d)
    d isa Integer && d > 0 || throw(ArgumentError("Expected a positive integer site dimension, got $d."))
    return Int(d)
end

"""
    register_site!(name; dimension, aliases = (), basis_index = nothing)

Register a site type for this Julia session. `dimension` is a positive integer or
a function of the keywords passed to [`siteinds`](@ref). Pass one alias as a string
or several as a tuple of strings. The optional function
`basis_index(label, d)` maps a label to a one-based basis position or `nothing`.
Named states registered with [`register_state!`](@ref) take precedence.
"""
function register_site!(name::String; dimension, aliases = (), basis_index = nothing)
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

# The original dimension-based API is also the fallback for untyped indices.
default_site_type(d) = get(SITE_TYPES, d, nothing)

function site_type(i::Index)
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
    siteinds(sitetype, g[, d]; inds_per_site = 1, kwargs...)

Create physical indices for the vertices of `g`. Pass site parameters as keywords
or supply the local dimension `d` directly. Overriding the dimension of `"S=1/2"`
or `"S=1"` produces an untyped index for compatibility with dimension-based lookup.
"""
function siteinds(sitetype::String, g::AbstractGraph, d::Union{Nothing, Integer} = nothing;
        inds_per_site::Integer = 1, kwargs...)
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
    indices = [Index[new_index(d; tags = tag) for _ in 1:inds_per_site] for _ in vs]
    return Dictionary{vertextype(g), Vector{Index}}(vs, indices)
end
