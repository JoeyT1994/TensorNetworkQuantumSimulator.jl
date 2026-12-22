# Charges. A charge is a pair of integers, and a symmetry says what the two slots mean: each is added
# modulo the matching entry of `moduli`, which is 0 for U(1), n for Zₙ and 1 for a slot that is not
# used. States with an odd sum over the slots marked `fermionic` are fermionic.
const Charge = NTuple{2, Int}
const NEUTRAL = (0, 0)

struct Symmetry
    name::Symbol
    moduli::Charge
    fermionic::Charge
end
const U1 = Symmetry(:U1, (1, 0), (0, 0))
const fZ2 = Symmetry(:fZ2, (2, 1), (1, 0))              # fermion parity
const fU1 = Symmetry(:fU1, (1, 0), (0, 1))              # the number of fermions
const fU1xfU1 = Symmetry(:fU1xfU1, (0, 0), (1, 1))      # the numbers N↑ and N↓
const SYMMETRIES = Dict(string(s.name) => s for s in (U1, fZ2, fU1, fU1xfU1))

symmetry(name::AbstractString) = get(SYMMETRIES, name) do
    throw(ArgumentError("Unknown symmetry $(repr(name)). Choose one of $(join(sort!(collect(keys(SYMMETRIES))), ", "))."))
end

in_group(s::Symmetry, c::Charge) = map((n, q) -> n == 0 ? q : mod(q, n), s.moduli, c)
fuse(s::Symmetry, a::Charge, b::Charge) = in_group(s, a .+ b)
negate(s::Symmetry, a::Charge) = in_group(s, .-a)
is_fermionic(s::Symmetry) = s.fermionic != NEUTRAL
is_odd(s::Symmetry, c::Charge) = isodd(s.fermionic[1] * c[1] + s.fermionic[2] * c[2])

# Users see an integer where only one slot is used.
to_charge(s::Symmetry, q::Integer) = in_group(s, s.moduli[2] == 1 ? (Int(q), 0) : s.moduli[1] == 1 ? (0, Int(q)) :
    throw(ArgumentError("A charge of $(s.name) is a pair of integers, got $q.")))
to_charge(s::Symmetry, q::Tuple{Integer, Integer}) = in_group(s, Charge(q))
from_charge(s::Symmetry, c::Charge) = s.moduli[2] == 1 ? c[1] : s.moduli[1] == 1 ? c[2] : c

"""
    Sectors(symmetry, charges, dims)

The spaces of definite charge that make up a leg, in the order of its basis. A charge can appear more
than once, so a leg keeps the order of its local states whatever their charges are.
"""
struct Sectors
    symmetry::Symmetry
    charges::Vector{Charge}
    dims::Vector{Int}
    hash::UInt
    Sectors(symmetry, charges, dims) = new(symmetry, charges, dims, hash(symmetry.name, hash(charges, hash(dims))))
end
Base.hash(s::Sectors, h::UInt) = hash(s.hash, h)
Base.:(==)(a::Sectors, b::Sectors) =
    a.hash == b.hash && a.symmetry == b.symmetry && a.charges == b.charges && a.dims == b.dims

# From the charge of every basis state: neighbours of equal charge make up one sector.
function Sectors(symmetry::Symmetry, states::AbstractVector)
    charges, dims = Charge[], Int[]
    for q in states
        c = to_charge(symmetry, q)
        !isempty(charges) && charges[end] == c ? (dims[end] += 1) : (push!(charges, c); push!(dims, 1))
    end
    return Sectors(symmetry, charges, dims)
end

neutral_sectors(symmetry, d) = Sectors(symmetry, [NEUTRAL], [Int(d)])
negate(s::Sectors) = Sectors(s.symmetry, [negate(s.symmetry, c) for c in s.charges], s.dims)
