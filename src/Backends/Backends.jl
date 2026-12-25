# Keep the v0.7 tensor names and module paths bound to the same types as the library.
import LabelledTensors
using LabelledTensors: TensorInterface, NativeBackend, Tensor, Index
using .TensorInterface: tensor_backend, set_tensor_backend!, with_tensor_backend

# Batched gates and message updates operate on native storage directly.
# Use the ordinary algorithms when a package backend was requested.
function native_batching(choice)
    tensor_backend() === :labelledtensors && return choice
    choice === true && throw(ArgumentError("batched=true requires the :labelledtensors tensor backend. Omit batched to use the selected backend."))
    return false
end
