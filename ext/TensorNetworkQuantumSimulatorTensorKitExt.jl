module TensorNetworkQuantumSimulatorTensorKitExt

import TensorNetworkQuantumSimulator as TNQS
import LabelledTensors.TensorInterface as TI
import TensorKit as TK
using TensorKit: ⊗

const Backend = Val{:tensorkit}
# A view into a larger charge buffer need not be a DenseVector.
storage(x::DenseVector) = x
storage(x) = copy(x)
space(legs) = reduce(⊗, map(i -> TK.ComplexSpace(TI.dim(i)), legs))

# Orient the contracted legs oppositely and let TensorKit choose how to
# permute and contract. Free legs keep their left-then-right output order.
function TNQS.backend_contract(::Backend, a, b, ca, fa, cb, fb)
    A, B = space(a.legs), space(b.legs)
    x = TK.TensorMap(storage(a.data), A, one(A))
    y = TK.TensorMap(storage(b.data), one(B), B)
    out = (Tuple(1:length(fa)), Tuple(length(fa)+1:length(fa)+length(fb)))
    z = TK.TensorOperations.tensorcontract(x, (Tuple(fa), Tuple(ca)), false,
        y, (Tuple(cb), Tuple(fb)), false, out)
    return z.data
end

as_map(M) = TK.TensorMap(storage(vec(M)), TK.ComplexSpace(size(M,1)), TK.ComplexSpace(size(M,2)))
as_matrix(t) = reshape(t.data, TK.dim(TK.codomain(t)), TK.dim(TK.domain(t)))
TNQS.backend_matmul(::Backend, A, B) = as_matrix(as_map(A) * as_map(B))
function TNQS.backend_svd(::Backend, M)
    u, s, v = TK.svd_compact(as_map(M))
    return (; U = as_matrix(u), S = s.data, Vt = as_matrix(v))
end
function TNQS.backend_qr(::Backend, M)
    q, r = TK.qr_compact(as_map(M))
    return as_matrix(q), as_matrix(r)
end

end
