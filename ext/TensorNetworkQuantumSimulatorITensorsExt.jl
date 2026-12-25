module TensorNetworkQuantumSimulatorITensorsExt

import TensorNetworkQuantumSimulator as TNQS
import ITensors as IT
using LabelledTensors: TensorInterface as TI

const Backend = Val{:itensors}
# Match by the same ID and prime level as LT. Tags are display metadata
# here and need not fit ITensors' tag constraints.
label(i) = IT.Index(i.id, TI.dim(i), IT.Neither, IT.TagSet(), TI.plev(i))
function TNQS.backend_contract(::Backend, a, b, ca, fa, cb, fb)
    ia, ib = label.(a.legs), label.(b.legs)
    c = IT.itensor(a.data, ia) * IT.itensor(b.data, ib)
    # The product already owns its storage. Reuse it for identity permutations,
    # including rank-zero results for which a CUDA permutation is invalid.
    return IT.data(IT.permute(c, [ia[fa]; ib[fb]]; allow_alias = true))
end

function TNQS.backend_matmul(::Backend, A, B)
    i, j, k = IT.Index(size(A,1)), IT.Index(size(A,2)), IT.Index(size(B,2))
    return IT.array(IT.itensor(A, i, j) * IT.itensor(B, j, k), i, k)
end
function TNQS.backend_svd(::Backend, M)
    i, j = IT.Index.(size(M))
    u, s, v = IT.svd(IT.itensor(M, i, j), (i,))
    l, r = IT.commonind(u,s), IT.commonind(s,v)
    return (; U = IT.array(u, i, l), S = IT.data(s), Vt = IT.array(v, r, j))
end
function TNQS.backend_qr(::Backend, M)
    i, j = IT.Index.(size(M))
    q, r = IT.qr(IT.itensor(M, i, j), (i,), (j,))
    k = IT.commonind(q,r)
    return IT.array(q, i, k), IT.array(r, k, j)
end

end
