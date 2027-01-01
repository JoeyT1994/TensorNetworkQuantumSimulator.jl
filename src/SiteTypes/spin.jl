# The first basis vector is |↑⟩. Charges are 2Sz. The spin-1/2 gates follow Qiskit's conventions.
register_site!("S=1/2"; dimension = 2, aliases = ("Qubit", "Spin1/2", "SpinHalf"), charges = d -> [1, -1])
register_site!("S=1"; dimension = 3, aliases = ("Qutrit", "Spin1"), charges = d -> [2, 0, -2])
SITE_TYPES[2] = site_type("S=1/2")
SITE_TYPES[3] = site_type("S=1")

const σ0 = [1.0 0.0; 0.0 1.0]
const σx = [0.0 1.0; 1.0 0.0]
const σy = [0.0 -1.0im; 1.0im 0.0]
const σz = [1.0 0.0; 0.0 -1.0]
const HADAMARD = [1 1; 1 -1] / sqrt(2)
const SX_MATRIX = [(1 + im)/2 (1 - im)/2; (1 - im)/2 (1 + im)/2]
const SWAP_MATRIX = [1 0 0 0; 0 0 1 0; 0 1 0 0; 0 0 0 1]
const S_MATRIX = [1 0; 0 im]

# diag(1, e^{iθ})
phase_matrix(θ) = [1 0; 0 cis(θ)]

# `u` controlled on all preceding sites, i.e. applied when they are all |1⟩.
function controlled(u::AbstractMatrix, ncontrols::Integer = 1)
    n = 2^ncontrols * size(u, 1)
    m = Matrix{eltype(u)}(LinearAlgebra.I, n, n)
    m[(end - size(u, 1) + 1):end, (end - size(u, 1) + 1):end] = u
    return m
end

const CNOT_MATRIX = controlled(σx)

rn_matrix(θ, ϕ, λ) = [cos(θ / 2) -exp(im * λ) * sin(θ / 2); exp(im * ϕ) * sin(θ / 2) exp(im * (ϕ + λ)) * cos(θ / 2)]

rx_matrix(θ) = [cos(θ / 2) -im * sin(θ / 2); -im * sin(θ / 2) cos(θ / 2)]
ry_matrix(θ) = [cos(θ / 2) -sin(θ / 2); sin(θ / 2) cos(θ / 2)]
rz_matrix(θ) = [exp(-im * θ / 2) 0; 0 exp(im * θ / 2)]

# exp(-i θ/2 P⊗Q)
pauli_pair_rotation(θ, P, Q = P) = cos(θ / 2) * kron(σ0, σ0) - im * sin(θ / 2) * kron(P, Q)

for (name, build) in (
    "I" => σ0,
    "Id" => σ0,
    "X" => σx,
    "Y" => σy,
    "Z" => σz,
    "iY" => [0.0 1.0; -1.0 0.0],
    "H" => HADAMARD,
    "√NOT" => SX_MATRIX,
    "SXdg" => SX_MATRIX',
    "S" => S_MATRIX,
    "Sdg" => S_MATRIX',
    "Phase" => (d; θ::Number, kw...) -> phase_matrix(θ),
    "π/8" => [1 0; 0 1 / sqrt(2) + im / sqrt(2)],
    "Tdg" => [1 0; 0 1 / sqrt(2) - im / sqrt(2)],
    "Rx" => (d; θ::Number, kw...) -> rx_matrix(θ),
    "Ry" => (d; θ::Number, kw...) -> ry_matrix(θ),
    "Rz" => (d; θ::Number, kw...) -> rz_matrix(θ),
    # diag(1, e^{-iθ/2}): a Z rotation acting on |1⟩ only, at a halved angle
    "Rz+" => (d; θ::Number, kw...) -> phase_matrix(-θ / 2),
    # general rotation, U(θ, ϕ, λ) in qiskit's notation
    "Rn" => (d; θ::Number, ϕ::Number, λ::Number, kw...) -> rn_matrix(θ, ϕ, λ),
    "U2" => (d; ϕ::Number, λ::Number, kw...) -> rn_matrix(π / 2, ϕ, λ),
    # rotation by θ about cos(ϕ) X + sin(ϕ) Y
    "R" => (d; θ::Number, ϕ::Number, kw...) -> [cos(θ / 2) -im*exp(-im * ϕ)*sin(θ / 2); -im*exp(im * ϕ)*sin(θ / 2) cos(θ / 2)],
    "Proj0" => [1.0 0.0; 0.0 0.0],
    "Proj1" => [0.0 0.0; 0.0 1.0],
)
    register_op!(name, build; sitetype = "S=1/2", nsites = 1)
end

for (name, build) in (
    "CNOT" => CNOT_MATRIX,
    "CH" => controlled(HADAMARD),
    "CS" => controlled(S_MATRIX),
    "CSdg" => controlled(S_MATRIX'),
    "CSX" => controlled(SX_MATRIX),
    # e^{iγ} U(θ, ϕ, λ), controlled
    "CU" => (d; θ::Number, ϕ::Number, λ::Number, γ::Number, kw...) -> controlled(exp(im * γ) * rn_matrix(θ, ϕ, λ)),
    # CNOT on (1, 2) then on (2, 1)
    "DCX" => SWAP_MATRIX * CNOT_MATRIX * SWAP_MATRIX * CNOT_MATRIX,
    # echoed cross-resonance, (X⊗1 - Y⊗X)/√2
    "ECR" => (kron(σx, σ0) - kron(σy, σx)) / sqrt(2),
    "CY" => controlled(σy),
    "CZ" => controlled(σz),
    "CRx" => (d; θ::Number, kw...) -> controlled(rx_matrix(θ)),
    "CRy" => (d; θ::Number, kw...) -> controlled(ry_matrix(θ)),
    "CRz" => (d; θ::Number, kw...) -> controlled(rz_matrix(θ)),
    "CRn" => (d; θ::Number, ϕ::Number, λ::Number, kw...) -> controlled(rn_matrix(θ, ϕ, λ)),
    "CPHASE" => (d; θ::Number, kw...) -> controlled(phase_matrix(θ)),
    "SWAP" => SWAP_MATRIX,
    "√SWAP" => [1 0 0 0; 0 (1 + im)/2 (1 - im)/2 0; 0 (1 - im)/2 (1 + im)/2 0; 0 0 0 1],
    "iSWAP" => [1 0 0 0; 0 0 im 0; 0 im 0 0; 0 0 0 1],
    "√iSWAP" => [1 0 0 0; 0 1/√2 im/√2 0; 0 im/√2 1/√2 0; 0 0 0 1],
    "Rxx" => (d; θ::Number, kw...) -> pauli_pair_rotation(θ, σx),
    "Ryy" => (d; θ::Number, kw...) -> pauli_pair_rotation(θ, σy),
    "Rzz" => (d; θ::Number, kw...) -> pauli_pair_rotation(θ, σz),
    "Rzx" => (d; θ::Number, kw...) -> pauli_pair_rotation(θ, σz, σx),
    # diag(1, 1, 1, e^{-iθ/2}): a ZZ-type rotation acting on |11⟩ only, at a halved angle
    "Rz+z+" => (d; θ::Number, kw...) -> controlled(phase_matrix(-θ / 2)),
    # exp(-iθ (XX + YY) / 2)
    "Rxxyy" => (d; θ::Number, kw...) -> exp(-im * θ * 0.5 * (kron(σx, σx) + kron(σy, σy))),
    # exp(-iθ (XX + YY + ZZ) / 2)
    "Rxxyyzz" => (d; θ::Number, kw...) ->
        exp(-im * θ * 0.5 * (kron(σx, σx) + kron(σy, σy) + kron(σz, σz))),
    # qiskit's XXPlusYYGate and XXMinusYYGate: Rz(∓β)·exp(-iθ (XX ± YY)/4)·Rz(±β), Rz on the first site
    "xx_plus_yy" => (d; θ::Number, β::Number, kw...) -> [
        1 0 0 0
        0 cos(θ / 2) -im*sin(θ / 2)*exp(im * β) 0
        0 -im*sin(θ / 2)*exp(-im * β) cos(θ / 2) 0
        0 0 0 1
    ],
    "xx_minus_yy" => (d; θ::Number, β::Number, kw...) -> [
        cos(θ / 2) 0 0 -im*sin(θ / 2)*exp(-im * β)
        0 1 0 0
        0 0 1 0
        -im*sin(θ / 2)*exp(im * β) 0 0 cos(θ / 2)
    ],
)
    register_op!(name, build; sitetype = "S=1/2", nsites = 2)
end

register_op!("Toffoli", controlled(σx, 2); sitetype = "S=1/2", nsites = 3)
register_op!("Fredkin", controlled(SWAP_MATRIX); sitetype = "S=1/2", nsites = 3)
register_op!("CCCNOT", controlled(σx, 3); sitetype = "S=1/2", nsites = 4)

# Arbitrary spin in descending order of Sz, from S to -S.
function spin_dimension(; S = nothing)
    S isa Real && S >= 0 && isinteger(2S) ||
        throw(ArgumentError("Spin sites require a nonnegative integer or half-integer S."))
    return Int(2S) + 1
end

function spin_basis_index(label, d)
    # Work with twice the magnetic quantum number to keep half-integers exact.
    half = endswith(label, "/2")
    m = tryparse(Int, half ? chop(label; tail = 2) : label)
    isnothing(m) && return nothing
    offset = d - 1 - (half ? m : 2m)
    return 0 <= offset < 2d && iseven(offset) ? 1 + offset ÷ 2 : nothing
end

register_site!("Spin"; dimension = spin_dimension, basis_index = spin_basis_index, charges = d -> (d - 1):-2:(1 - d))
for name in ("↑", "Up", "Z+")
    register_state!(name, d -> basis_vector(d, 1); sitetype = "Spin")
end
for name in ("↓", "Dn", "Z-")
    register_state!(name, d -> basis_vector(d, d); sitetype = "Spin")
end

spin_raise(d) = diagm(1 => [sqrt(k * (d - k)) for k in 1:(d - 1)])
spin_z(d) = diagm((d - 1) / 2 .- (0:(d - 1)))
spin_x(d) = (p = spin_raise(d); (p + p') / 2)
spin_iy(d) = (p = spin_raise(d); (p - p') / 2)

# Store fixed spin matrices once. A variable spin uses the same formulas at its local dimension.
for (name, build) in (
    "S+" => spin_raise, "S-" => d -> spin_raise(d)', "Sz" => spin_z,
    "S2" => d -> ((d^2 - 1) / 4) * identity_matrix(d),
)
    register_op!(name, build; sitetype = "Spin")
    register_op!(name, build(2); sitetype = "S=1/2")
    register_op!(name, build(3); sitetype = "S=1")
end
for (name, build) in ("Sx" => spin_x, "iSy" => spin_iy, "Sy" => d -> -im * spin_iy(d))
    register_op!(name, build; sitetype = "Spin")
    register_op!(name, build(2); sitetype = "S=1/2")
end
register_op!("Sz2", d -> spin_z(d)^2; sitetype = "Spin")
register_op!("Sx2", d -> spin_x(d)^2; sitetype = "Spin")
register_op!("Sy2", d -> -spin_iy(d)^2; sitetype = "Spin")

# Keep the original rounding of 1/√2 and the exact squared matrices for spin 1.
let p = diagm(1 => fill(1 / √2, 2))
    register_op!("Sx", p + p'; sitetype = "S=1")
    register_op!("iSy", p - p'; sitetype = "S=1")
    register_op!("Sy", -im * (p - p'); sitetype = "S=1")
end
register_op!("I", identity_matrix(3); sitetype = "S=1")
register_op!("Id", identity_matrix(3); sitetype = "S=1")
register_op!("Sz2", spin_z(3)^2; sitetype = "S=1")
register_op!("Sx2", [0.5 0 0.5; 0 1 0; 0.5 0 0.5]; sitetype = "S=1")
register_op!("Sy2", [0.5 0 -0.5; 0 1 0; -0.5 0 0.5]; sitetype = "S=1")

const SPIN_ALIASES = [
    "Sˣ" => "Sx", "Sʸ" => "Sy", "iSʸ" => "iSy", "Sᶻ" => "Sz", "S⁺" => "S+", "Splus" => "S+",
    "Sp" => "S+", "S⁻" => "S-", "Sminus" => "S-", "Sm" => "S-", "S²" => "S2",
]

for ((n, sitetype), aliases) in (
    (1, "S=1/2") => [
        "σx" => "X", "σ1" => "X", "σy" => "Y", "σ2" => "Y", "σz" => "Z", "σ3" => "Z",
        "iσy" => "iY", "iσ2" => "iY", "√X" => "√NOT", "SX" => "√NOT", "P" => "Phase", "T" => "π/8", "Rn̂" => "Rn",
        "U" => "Rn", "U3" => "Rn", "U1" => "Phase",
        SPIN_ALIASES...,
        "ProjUp" => "Proj0", "projUp" => "Proj0", "ProjDn" => "Proj1", "projDn" => "Proj1",
    ],
    (2, "S=1/2") => [
        "CX" => "CNOT", "CRX" => "CRx", "CRY" => "CRy", "CRZ" => "CRz", "Cphase" => "CPHASE",
        "Swap" => "SWAP", "√Swap" => "√SWAP", "iSwap" => "iSWAP", "√iSwap" => "√iSWAP",
        "RXX" => "Rxx", "RYY" => "Ryy", "RZZ" => "Rzz", "RZX" => "Rzx", "Rxy" => "Rxxyy", "RXY" => "Rxxyy",
        "CRn̂" => "CRn", "CU3" => "CRn", "CU1" => "CPHASE",
    ],
    (3, "S=1/2") => ["CCNOT" => "Toffoli", "CCX" => "Toffoli", "TOFF" => "Toffoli",
        "CSWAP" => "Fredkin", "CSwap" => "Fredkin"],
    (1, "S=1") => SPIN_ALIASES,
    (1, "Spin") => SPIN_ALIASES,
)
    for (alias, canon) in aliases
        register_op!(alias, site_type(sitetype).operators[(n, canon)]; sitetype, nsites = n)
    end
end

for (name, v) in (
    "0" => [1.0, 0.0], "1" => [0.0, 1.0],
    "+" => [1.0, 1.0] / √2, "-" => [1.0, -1.0] / √2,
    "i" => [1.0, im] / √2, "-i" => [1.0, -im] / √2,
)
    register_state!(name, v; sitetype = "S=1/2")
end

for (name, v) in (
    "Up" => [1.0, 0.0, 0.0], "Z0" => [0.0, 1.0, 0.0], "Dn" => [0.0, 0.0, 1.0],
    "X+" => [1 / 2, 1 / √2, 1 / 2], "X0" => [-1 / √2, 0, 1 / √2], "X-" => [1 / 2, -1 / √2, 1 / 2],
    "Y+" => [-1 / 2, -im / √2, 1 / 2], "Y0" => [1 / √2, 0, 1 / √2], "Y-" => [-1 / 2, im / √2, 1 / 2],
)
    register_state!(name, v; sitetype = "S=1")
end

for (alias, canon) in ["Up" => "0", "Dn" => "1", "↑" => "0", "↓" => "1", "X+" => "+", "Xp" => "+",
        "X-" => "-", "Xm" => "-", "Y+" => "i", "Yp" => "i", "Y-" => "-i", "Ym" => "-i",
        "Z+" => "0", "Zp" => "0", "Z-" => "1", "Zm" => "1"]
    register_state!(alias, site_type("S=1/2").states[canon]; sitetype = "S=1/2")
end
for (alias, canon) in ["↑" => "Up", "0" => "Z0", "↓" => "Dn", "Z+" => "Up", "Z-" => "Dn"]
    register_state!(alias, site_type("S=1").states[canon]; sitetype = "S=1")
end
