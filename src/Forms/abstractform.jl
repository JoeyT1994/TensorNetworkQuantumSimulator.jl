# A Form wraps a `ket`, an `operator` and a `bra` tensor network (the bra may be stored
# or derived from the ket). Concrete subtypes must define `ket`, `operator`, and the
# per-vertex / per-edge dual accessors `bra_tensor` and `bra_virtualinds`. A whole-network
# `bra` is optional: `QuadraticForm` derives its bra lazily and does not provide one.
abstract type AbstractForm{V} <: AbstractTensorNetwork{V} end

#Forward onto the ket
for f in [
        :(graph),
        :datatype,
        :scalartype,
    ]
    @eval begin
        function $f(form::AbstractForm, args...; kwargs...)
            return $f(ket(form), args...; kwargs...)
        end
    end
end

tensor_type(form::AbstractForm) = tensor_type(ket(form))

function map_tensors!(f::Function, form::AbstractForm, vs = vertices(form))
    for layer in stored_layers(form)
        map_tensors!(f, layer, vs)
    end
    return form
end

function virtualinds(form::AbstractForm, edge::Edge)
    return [virtualinds(ket(form), edge); virtualinds(operator(form), edge); bra_virtualinds(form, edge)]
end

function bp_factors(form::AbstractForm, verts::Vector)
    factors = tensor_type(ket(form))[]
    for v in verts
        append!(factors, [ket(form)[v], operator(form)[v], bra_tensor(form, v)])
    end
    return factors
end

bp_factors(form::AbstractForm, v) = bp_factors(form, [v])
