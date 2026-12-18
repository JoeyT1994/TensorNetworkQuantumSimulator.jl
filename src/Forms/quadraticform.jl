struct QuadraticForm{V, K <: TensorNetworkState{V}, O <: TensorNetworkState{V}} <: AbstractForm{V}
    ket::K
    operator::O
end

ket(qf::QuadraticForm) = qf.ket
operator(qf::QuadraticForm) = qf.operator
stored_layers(qf::QuadraticForm) = (ket(qf), operator(qf))
#No whole-network `bra`: the dual is taken lazily per vertex/edge below, and there is no
#`prime`/`dag` for a TensorNetworkState to build one with.
bra_tensor(qf::QuadraticForm, v) = dag(prime(ket(qf)[v]))
bra_virtualinds(qf::QuadraticForm, edge::NamedEdge) = dag.(prime.(virtualinds(ket(qf), edge)))

Base.copy(qf::QuadraticForm) = QuadraticForm(copy(qf.ket), copy(qf.operator))

#Constructor: the operator is `f(v)` on every site of vertex v; the bra is the ket's dual
function QuadraticForm(ket::TensorNetworkState, f::Function = v -> "I")
    sinds = siteinds(ket)
    verts = collect(vertices(ket))
    dtype = datatype(ket)
    operator_tensors = adapt(dtype).([reduce(*, Tensor[op(f(v), sind) for sind in sinds[v]]) for v in verts])
    operator = TensorNetworkState(Dictionary(verts, operator_tensors))
    return QuadraticForm(ket, operator)
end
