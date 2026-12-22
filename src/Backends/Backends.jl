# The tensor library behind TensorInterface: "native" (the default), TNQS's own tensors, or "itensors",
# which has no charges or fermions. It is fixed when the package precompiles, by a LocalPreferences.toml next to the active
# Project.toml:
#
#     [TensorNetworkQuantumSimulator]
#     tensor_backend = "itensors"
const TENSOR_BACKEND = let uuid = Base.UUID("4de3b72a-362e-43dd-83ff-3f381eda9f9c")
    Base.record_compiletime_preference(uuid, "tensor_backend")    # precompile again if it changes
    get(Base.get_preferences(uuid), "tensor_backend", "native")
end

# BACKEND_COMPAT holds the compatibility methods that need TNQS types to be defined.
@static if TENSOR_BACKEND == "itensors"
    include("ITensorsBackend.jl")
    using .ITensorsBackend: Tensor, Index
    const BACKEND_COMPAT = joinpath(@__DIR__, "ITensorsCompat.jl")
elseif TENSOR_BACKEND == "native"
    include("Native/NativeBackend.jl")
    using .NativeBackend: Tensor, Index
    const BACKEND_COMPAT = nothing
else
    error("Unknown tensor_backend $(repr(TENSOR_BACKEND)). Use \"itensors\" or \"native\".")
end
