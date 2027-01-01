# API Reference

```@meta
CurrentModule = TensorNetworkQuantumSimulator
```

## Tensor Network States

```@docs
TensorNetworkState
tensornetworkstate
random_tensornetworkstate
zerostate
identity_tensornetworkstate
toriccode_groundstate
```

## Classical Partition Functions

```@docs
ising_partitionfunction
```

## Gate Application

Use [`Hamiltonian`](@ref) and [`trotter_gates`](@ref) to build gates for time evolution.

```@docs
apply_gates
apply_gates_full_update
simple_update
full_update
Circuit
circuit_from_qasm
circuit_from_qiskit
```

## Custom Gate Registration

```@docs
register_gate!
register_alias!
unregister_gate!
```

## Expectation Values and Observables

```@docs
expect
BilinearForm
inner
norm_sqr
reduced_density_matrix
```

## Entanglement Entropy

```@docs
renyi_entropy
von_neumann_entanglement_entropy
second_renyi_entanglement_entropy
```

## Normalization and Truncation

```@docs
normalize
truncate
```

## Sampling

```@docs
sample
sample_directly_certified
sample_certified
```

## Graphs and Planar Embeddings

See the [graph guide](graphs.md) for lattice constructors and edge coloring.
[FastSimpleGraphs](https://github.com/JoeyT1994/FastSimpleGraphs.jl) provides
these functions as well as `PlanarEmbedding`, `planar_embedding` and `vertex_polygon`.

## Message Passing

```@docs
CTMRGCache
update
update_iteration!
partitionfunction
freenergy
```

## Utilities

```@docs
safe_eigen
add
TensorNetworkQuantumSimulator.TensorInterface.Algorithm
```

## Operators and States

Each site type supplies its own operators and states. Qubit gates follow Qiskit's conventions.
For example, `op("Rzz", s1, s2; θ)` is `exp(-iθ/2 Z⊗Z)`. The first site is the most significant
in a multi-site matrix.

See [`siteinds`](@ref), [`register_site!`](@ref), [`register_state!`](@ref) and
[`register_op!`](@ref) for defining the local basis and its operators.

```@docs
op
state
```

## Index

```@index
Modules = [TensorNetworkQuantumSimulator]
```
