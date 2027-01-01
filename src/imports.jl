using LinearAlgebra
using StatsBase: StatsBase, Weights

using Dictionaries: AbstractDictionary, Dictionary, set!

include("tensors.jl")

using FastSimpleGraphs
import FastSimpleGraphs: graph, vertices, edges, remove_vertex!

# Use the shared interface so TNQS algorithms stay independent of tensor storage.
# `import` for the names this package extends with its own methods.
using .TensorInterface: Algorithm, @Algorithm_str
using .TensorInterface: inds, commonind, commoninds, unioninds, noncommonind, noncommoninds,
    hascommoninds, dim, plev, tags, isgraded, same_space, ungraded, charges, charge_leg, is_charge_leg,
    symmetry, is_fermionic, reduce_charge, twist, gram, metric_dag, outward, link_index, basis_projector, from_matrix,
    dag, prime, noprime, sim, replaceind, replaceinds,
    from_array, random_tensor, onehot, delta, dense, combiner, combinedind, directsum,
    scalar, map_diag, truncation_strategy, kept_singular_values,
    to_cpu, matrix, diagonal, fused_norm_message, fused_norm_scalar, with_kernel_workspace, threaded_map, map_workers
import .TensorInterface: truncate, inner, uniqueinds, datatype, scalartype

using Adapt: adapt
