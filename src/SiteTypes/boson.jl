# Each site can have its own maximum occupation number nmax.
function boson_dimension(; nmax = nothing)
    nmax isa Integer && nmax >= 0 || throw(ArgumentError("Boson sites require an integer nmax ≥ 0."))
    return nmax + 1
end

function occupation_index(label, d)
    n = tryparse(Int, label)
    return !isnothing(n) && 0 <= n < d ? n + 1 : nothing
end

register_site!("Boson"; dimension = boson_dimension, basis_index = occupation_index, charges = d -> 0:(d - 1))
register_state!("Vacuum", d -> basis_vector(d, 1); sitetype = "Boson")
register_op!("N", d -> diagm(Float64.(0:(d - 1))); sitetype = "Boson")
register_op!("A", d -> diagm(1 => sqrt.(1:(d - 1))); sitetype = "Boson")
register_op!("Adag", d -> diagm(-1 => sqrt.(1:(d - 1))); sitetype = "Boson")
for name in ("N2", "N²")
    register_op!(name, d -> diagm(Float64.(0:(d - 1)) .^ 2); sitetype = "Boson")
end
