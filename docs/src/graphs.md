# Graphs

The starting point of most calculations is a `Graph` from [FastSimpleGraphs.jl](https://github.com/JoeyT1994/FastSimpleGraphs.jl) that encodes the geometry of your tensor network. Vertices correspond to tensors and edges correspond to pairs of tensors that share a bond in the tensor network.

## Built-in Lattice Constructors

![Built-in lattice geometries](lattices.svg)

Several common lattice geometries are provided out of the box:

```julia
g = grid((5, 5); periodic = true)         # 2D square lattice
g = grid((3, 3, 3); periodic = true)      # 3D cubic lattice
g = hexagonal_lattice(4, 4; periodic = false)         # hexagonal lattice
g = heavy_hexagonal_lattice(5, 5)               # heavy-hexagonal lattice (IBM topology)
g = lieb_lattice(5, 5)                          # Lieb lattice
g = triangular_lattice(5, 5)        # triangular lattice
g = kagome_lattice(3, 3)                        # kagome lattice
g = penrose_tiling(3)                           # Penrose tiling (3 generations of deflation)
g = chain(10)                        # 1D chain (MPS)
g = comb_tree((4, 4))                     # comb tree
```

Vertices are typically integers or tuples. For instance, `grid((5, 5))` produces vertices `(1,1), (1,2), ..., (5,5)`, and `chain(10)` produces integer vertices `1, 2, ..., 10`.

## Custom Graphs

Start with the vertex labels and connect them with `add_edge`. Each call
returns a new graph.

```jldoctest
julia> using TensorNetworkQuantumSimulator

julia> g = Graph(["a", "b", "c", "d"]);

julia> g = add_edge(g, "a" => "b");

julia> g = add_edge(g, "b" => "c");

julia> g = add_edge(g, "c" => "d");

julia> g = add_edge(g, "d" => "a");

julia> length(edges(g)), length(edge_coloring(g))
(4, 2)
```

## Graph Utilities

Standard graph queries and algorithms come from FastSimpleGraphs.jl and are exported by this package:

```julia
vertices(g)          # all vertices
edges(g)             # all edges
neighbors(g, v)      # neighbors of vertex v
nvertices(g)         # number of vertices
degree(g, v)         # degree of vertex v
is_tree(g)           # check if the graph is a tree
```

## Edge Coloring

`edge_coloring` splits the edges into groups that share no vertices. Gates within a
group can be applied without updating the BP environment between them.

```julia
g = grid((10, 10))
groups = edge_coloring(g)     # four groups on this square lattice
groups = edge_coloring(g, 4)  # request four groups explicitly
```

The number of groups is minimal on bipartite graphs, such as the square, cubic and
heavy-hex lattices, and at most one more than minimal on others.
