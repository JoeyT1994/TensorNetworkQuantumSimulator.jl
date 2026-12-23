module TensorNetworkQuantumSimulatorITensorsExt

import ITensors as IT
import TensorNetworkQuantumSimulator as TNQS
using TensorNetworkQuantumSimulator: TensorInterface as TI

# Reuse the ID so neighbours converted in separate calls still share a bond.
tag_symbols(tags) = Symbol.(split(IT.TagSets.tagstring(tags), ','; keepempty = false))

function IT.Index(i::TNQS.Index)
    TI.isgraded(i) && throw(ArgumentError("Only ungraded TNQS indices can be converted to ITensors."))
    tags = IT.TagSet(join(TI.tags(i), ','))
    issetequal(tag_symbols(tags), TI.tags(i)) ||
        throw(ArgumentError("ITensors cannot represent the tags $(TI.tags(i)) without loss."))
    return IT.Index(i.id, TI.dim(i), IT.Neither, tags, TI.plev(i))
end

function TNQS.Index(i::IT.Index)
    IT.hasqns(i) && throw(ArgumentError("Cannot convert an ITensors QN index to a dense TNQS index."))
    return TNQS.Index(IT.id(i), IT.plev(i), IT.dim(i), tag_symbols(IT.tags(i)))
end

function IT.ITensor(t::TNQS.Tensor)
    is = IT.Index.(TI.inds(t))
    return IT.ITensor(eltype(t), TI.array(t), is)
end

function TNQS.Tensor(t::IT.ITensor)
    is = TNQS.Index.(IT.inds(t))
    return TI.wrap_array(copy(IT.array(t)), is)
end

end
