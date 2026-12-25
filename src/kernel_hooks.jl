# Fused double-layer BP paths (message updates and local observables) that never form the
# ket⊗bra tensor. `nothing` (e.g. for ρ insertions or larger regions) means the caller takes
# the generic contraction.
norm_message_kernel(net, vertex, incoming_ms) = nothing
norm_scalar_kernel(net, vertices, incoming_ms; kwargs...) = nothing

# The kernels pool their scratch buffers in a workspace, which a caller (e.g. a BP update) may
# already have opened.
function norm_message_kernel(tns::TensorNetworkState, v, incoming_ms::Vector, shared = siteinds(tns, v))
    tensor_backend() === :labelledtensors || return nothing
    return with_kernel_workspace(() -> fused_norm_message(tns[v], shared, incoming_ms))
end

function norm_scalar_kernel(tns::TensorNetworkState, vs::Vector, incoming_ms::Vector; op_strings::Function)
    tensor_backend() === :labelledtensors || return nothing
    if length(vs) == 2
        # Close each site onto the shared bond, then contract the two unnormalised messages.
        a, b = map(vs) do v
            ops = site_operators(tns, v, op_strings(v))
            isnothing(ops) && return nothing
            ms = filter(m -> hascommoninds(tns[v], m), incoming_ms)
            # An operator joins the physical legs just like an incoming message.
            # Only the identity leaves the ket and bra sharing the site index.
            shared = isempty(ops) ? siteinds(tns, v) : Index[]
            return norm_message_kernel(tns, v, append!(ms, ops), shared)
        end
        (isnothing(a) || isnothing(b)) && return nothing
        return scalar(contract(a, b))
    end
    length(vs) == 1 || return nothing
    v = only(vs)
    ops = site_operators(tns, v, op_strings(v))
    isnothing(ops) && return nothing
    return with_kernel_workspace(() -> fused_norm_scalar(tns[v], siteinds(tns, v), incoming_ms, ops))
end

function site_operators(tns, v, name)
    name isa String || return nothing
    name == "I" && return Tensor[]
    sinds = siteinds(tns, v)
    (name == "ρ" || length(sinds) != 1) && return nothing
    return Tensor[adapt_like(tns[v], op(name, only(sinds)))]
end
