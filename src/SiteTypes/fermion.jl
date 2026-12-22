# Fermions. An odd operator, one that changes the number of fermions by an odd amount, anticommutes
# with the odd ones on other sites, which the tensors take care of.
fermion_charges(q::Pair...) = Dict{String, Function}(name => (d -> c) for (name, c) in q)

register_site!("Fermion"; dimension = 2, basis_index = occupation_index, charges = fermion_charges("fZ2" => [0, 1], "fU1" => [0, 1]))
for (name, m) in (
        "N" => [0.0 0; 0 1],
        "C" => [0.0 1; 0 0],
        "Cdag" => [0.0 0; 1 0],
    )
    register_op!(name, m; sitetype = "Fermion")
end

# The basis is |0⟩, |↑⟩ = c†↑|0⟩, |↓⟩ = c†↓|0⟩, |↑↓⟩ = c†↑ c†↓|0⟩.
function electron_index(label, d)
    label in ("0", "Emp") && return 1
    label in ("↑", "Up") && return 2
    label in ("↓", "Dn") && return 3
    label in ("↑↓", "UpDn") && return 4
    return nothing
end
register_site!("Electron"; dimension = 4, basis_index = electron_index,
    charges = fermion_charges("fZ2" => [0, 1, 1, 0], "fU1" => [0, 1, 1, 2], "fU1xfU1" => [(0, 0), (1, 0), (0, 1), (1, 1)]))
let up = [0.0 1 0 0; 0 0 0 0; 0 0 0 1; 0 0 0 0], dn = [0.0 0 1 0; 0 0 0 -1; 0 0 0 0; 0 0 0 0]
    for (name, m) in (
            "Cup" => up, "Cdagup" => up', "Cdn" => dn, "Cdagdn" => dn',
            "Nup" => up' * up, "Ndn" => dn' * dn, "N" => up' * up + dn' * dn, "NupNdn" => up' * up * dn' * dn,
            "Sz" => (up' * up - dn' * dn) / 2, "S+" => up' * dn, "S-" => dn' * up,
        )
        register_op!(name, Matrix(m); sitetype = "Electron")
    end
end
