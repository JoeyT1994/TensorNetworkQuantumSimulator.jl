# Select the backend and the compatibility methods that need TNQS types to be defined.
include("ITensorsBackend.jl")
using .ITensorsBackend: Tensor, Index
const BACKEND_COMPAT = joinpath(@__DIR__, "ITensorsCompat.jl")
