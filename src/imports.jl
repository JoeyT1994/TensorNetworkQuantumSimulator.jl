using LinearAlgebra
using StatsBase

using Dictionaries: Dictionary, set!

using FastSimpleGraphs
import FastSimpleGraphs: graph, vertices, edges, remove_vertex!

# Tensor-level functions come from TensorInterface, never from a tensor library directly.
# `import` for the names this package extends with its own methods.
using .TensorInterface: Algorithm, @Algorithm_str
using .TensorInterface: inds, commonind, commoninds, unioninds, noncommonind, noncommoninds,
    hascommoninds, dim, plev, tags, isgraded, same_space,
    dag, prime, noprime, sim, replaceind, replaceinds,
    new_index, from_array, random_tensor, onehot, delta, dense, combiner, combinedind, directsum,
    scalar, apply, map_diag, factorize_svd, truncated_svd, truncation_strategy,
    to_cpu, matrix, diagonal, fused_norm_message, fused_norm_scalar, with_kernel_workspace
import .TensorInterface: contract, truncate, inner, uniqueinds, datatype, scalartype

using Adapt: adapt

using TypeParameterAccessors: unspecify_type_parameters
