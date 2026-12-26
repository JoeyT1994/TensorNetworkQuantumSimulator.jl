"""
    simple_update(o, ψ⃗; envs, normalize_tensors = true, sqrt_cutoff, apply_kwargs...)

Simple update of one or two local tensors in the presence of factorized environments under the action of a one- or two-site gate. This is a computationally cheaper but less accurate alternative to `full_update`. It is exact if no truncation is performed.

# Arguments
- `o::Tensor`: The gate to be applied.
- `ψ⃗::Vector{<:Tensor}`: The one or two local tensors being updated.
- `envs::Vector{Tensor}`: The factorized environment tensors associated with the tensors in `ψ⃗`.

# Keyword Arguments
- `normalize_tensors::Bool`: Whether to normalize the updated tensors. Default is `true`.
- `sqrt_cutoff`: Cutoff below which environment eigenvalues are treated as zero when forming their (inverse) square roots. Defaults to `10 * eps(real(scalartype(first(ψ⃗))))`.
- `apply_kwargs...`: Additional keyword arguments passed to the SVD factorization.

# Returns
- `updated_tensors::Vector{Tensor}`: The updated tensors after applying the gate.
- `s_values::Union{Nothing, Tensor}`: The singular values from the SVD (if applicable).
- `err::Number`: The truncation error from the SVD (if applicable).
"""
function simple_update(
        o::Tensor, ψ⃗::Vector{<:Tensor};
        envs, normalize_tensors = true, sqrt_cutoff = nothing, apply_kwargs...
    )

    if length(ψ⃗) == 1
        updated_tensors = Tensor[apply(o, only(ψ⃗))]
        s_values, err = nothing, 0
    else
        sqrt_cutoff = something(sqrt_cutoff, 10 * eps(real(scalartype(first(ψ⃗)))))
        sᵥ₁ = commoninds(ψ⃗[1], o)
        sᵥ₂ = commoninds(ψ⃗[2], o)
        bond = commoninds(ψ⃗[1], ψ⃗[2])
        Qᵥ₁, Rᵥ₁ = gauged_qr(ψ⃗[1], unioninds(bond, sᵥ₁), envs, sqrt_cutoff)
        Qᵥ₂, Rᵥ₂ = gauged_qr(ψ⃗[2], unioninds(bond, sᵥ₂), envs, sqrt_cutoff)
        rᵥ₁ = commoninds(Qᵥ₁, Rᵥ₁)
        rᵥ₂ = commoninds(Qᵥ₂, Rᵥ₂)
        oR = apply(o, contract(Rᵥ₁, Rᵥ₂))
        Rᵥ₁, Rᵥ₂, s_values, err = factorize_svd(
            oR,
            unioninds(rᵥ₁, sᵥ₁);
            ortho = "none",
            apply_kwargs...,
        )
        updated_tensors = [contract(Qᵥ₁, Rᵥ₁), contract(Qᵥ₂, Rᵥ₂)]
        if normalize_tensors
            s_values = normalize_gate_result(s_values)
        end
    end

    normalize_tensors && (updated_tensors = normalize_gate_result.(updated_tensors))

    return noprime.(updated_tensors), s_values, err
end

function normalize_gate_result(t)
    n = norm(t)
    iszero(n) && throw(DomainError(n, "Cannot normalize a zero gate result. Use normalize_tensors = false to keep it."))
    return t / n
end

# Split off the legs that participate in the gate. The environment acts only
# on the other legs, so it can be removed from Q immediately after the QR.
function gauged_qr(ψ, right, envs, cutoff)
    local_envs = filter(env -> hascommoninds(env, ψ), envs)
    fast = with_kernel_workspace() do
        tensor_backend() === :labelledtensors || return nothing
        TensorInterface.fused_gauged_qr(ψ, right, local_envs, cutoff; reduce_only = true)
    end
    isnothing(fast) || return fast

    roots = pseudo_sqrt_inv_sqrt.(local_envs; cutoff)
    weighted = contract([ψ; first.(roots)])
    Q, R = reduced_split(weighted, uniqueinds(weighted, right))
    return contract([Q; dag.(last.(roots))]), R
end
