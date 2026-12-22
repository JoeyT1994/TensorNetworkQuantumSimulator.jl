module TensorNetworkQuantumSimulator

include("tensor_interface.jl")
include("Backends/Backends.jl")
include("imports.jl")

include("siteinds.jl")
include("operators.jl")
include("SiteTypes/spin.jl")
include("SiteTypes/boson.jl")
include("SiteTypes/fermion.jl")
include("TensorNetworks/abstracttensornetwork.jl")
include("TensorNetworks/tensornetwork.jl")
include("TensorNetworks/tensornetworkstate.jl")
include("TensorNetworks/tensornetworkstate_constructors.jl")
include("TensorNetworks/symmetry.jl")
include("contraction_sequences.jl")
include("contract.jl")
include("Forms/abstractform.jl")
include("Forms/bilinearform.jl")
include("Forms/quadraticform.jl")
include("MessagePassing/abstractbeliefpropagationcache.jl")
include("MessagePassing/beliefpropagationcache.jl")
include("MessagePassing/boundarympscache.jl")
include("MessagePassing/loopcorrection.jl")
include("MessagePassing/ctmrg_rules.jl")
include("MessagePassing/ctmrg.jl")
include("utils.jl")
include("kernel_hooks.jl")

include("Batched/batched_arrays.jl")
include("Batched/batched_tensors.jl")
include("Batched/batched_bp.jl")
include("Batched/batched_gates.jl")

include("Apply/apply_gates.jl")
include("Apply/simple_update.jl")
include("Apply/full_update.jl")
include("Apply/gate_definitions.jl")
include("circuit_import.jl")
include("qasm.jl")
include("expect.jl")
include("hamiltonian.jl")
include("norm_sqr.jl")
include("inner.jl")
include("normalize.jl")
include("sampling.jl")
include("symmetric_gauge.jl")
include("entanglement.jl")
include("truncate.jl")
include("rdm.jl")

# extends the backend library's own functions for package types, so it comes last
isnothing(BACKEND_COMPAT) || include(BACKEND_COMPAT)


# The graph layer is FastSimpleGraphs: its names are available from this package too.
for name in names(FastSimpleGraphs)
    name === :FastSimpleGraphs || @eval export $name
end

# Graph names exported by TNQS through v0.6.
const NamedGraph = Graph
const NamedEdge = Edge
const named_grid = grid
const named_path_graph = chain
const named_comb_tree = comb_tree
const named_hexagonal_lattice_graph = hexagonal_lattice
const named_triangular_lattice_graph = triangular_lattice
const edge_color = edge_coloring
const nv = nvertices
const rem_vertex = remove_vertex
const rem_vertex! = remove_vertex!
export NamedGraph, NamedEdge, named_grid, named_path_graph, named_comb_tree,
    named_hexagonal_lattice_graph, named_triangular_lattice_graph, edge_color,
    nv, rem_vertex, rem_vertex!

export
    apply_gates,
    apply_gates_full_update,
    apply_circuit,
    register_gate!,
    register_alias!,
    unregister_gate!,
    truncate,
    expect,
    Hamiltonian,
    trotter_gates,
    maxvirtualdim,
    siteinds,
    zerostate,
    sample,
    TensorNetworkState,
    tensornetworkstate,
    random_tensornetworkstate,
    BeliefPropagationCache,
    rescale!,
    message,
    network,
    update,
    symmetric_gauge,
    symmetric_gauge!,
    messages,
    gauge_and_scale,
    identity_tensornetworkstate,
    random_tensornetwork,
    inner,
    datatype,
    scalartype,
    BoundaryMPSCache,
    CTMRGCache,
    register_site!,
    register_state!,
    register_op!,
    op,
    state,
    TensorNetwork,
    AbstractTensorNetwork,
    partitionfunction,
    freenergy,
    contract,
    TreeSA,
    GreedyMethod,
    SABipartite,
    Treewidth,
    ExactTreewidth,
    HyperND,
    ExhaustiveSearch,
    norm_sqr,
    map_virtualinds,
    map_virtualinds!,
    map_tensors,
    map_tensors!,
    normalize,
    QuadraticForm,
    BilinearForm,
    sample_certified,
    sample_directly_certified,
    virtualind,
    virtualinds,
    rescale,
    renyi_entropy,
    von_neumann_entanglement_entropy,
    second_renyi_entanglement_entropy,
    build_graph_from_circuit,
    Circuit,
    circuit_from_qasm,
    circuit_from_qiskit,
    reduced_density_matrix,
    rdm,
    norm_factors,
    drop_symmetry,
    toriccode_groundstate,
    ising_partitionfunction
end
