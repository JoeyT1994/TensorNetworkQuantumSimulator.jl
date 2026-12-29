struct BilinearForm{V, B <: TensorNetworkState{V}, O <: TensorNetworkState{V}, K <: TensorNetworkState{V}} <: AbstractForm{V}
    bra::B  # Stored as the primed dual.
    operator::O
    ket::K
end

ket(blf::BilinearForm) = blf.ket
operator(blf::BilinearForm) = blf.operator
bra(blf::BilinearForm) = blf.bra
stored_layers(blf::BilinearForm) = (bra(blf), operator(blf), ket(blf))
bra_tensor(blf::BilinearForm, v) = bra(blf)[v]
bra_virtualinds(blf::BilinearForm, edge::Edge) = virtualinds(bra(blf), edge)

Base.copy(blf::BilinearForm) = BilinearForm(copy(blf.bra), copy(blf.operator), copy(blf.ket))

"""
    BilinearForm(ψ::TensorNetworkState, ϕ::TensorNetworkState)

Construct ⟨ψ|ϕ⟩ by conjugating the first state, as in `inner(ψ, ϕ)`.
"""
function BilinearForm(bra::TensorNetworkState, ket::TensorNetworkState)
    check_same_tensors(bra, ket)
    dtype = datatype(ket)
    @assert graph(ket) == graph(bra)
    check_charge_legs(bra, ket)
    bra = map_tensors(t -> dag(prime(t)), bra)
    sinds = siteinds(ket)
    verts = collect(vertices(ket))
    operator_tensors = [adapt(dtype)(reduce(contract, [dense(delta(dag(sind), prime(sind))) for sind in sinds[v]])) for v in verts]
    operator = TensorNetworkState(Dictionary(verts, operator_tensors))
    return BilinearForm(bra, operator, ket)
end
