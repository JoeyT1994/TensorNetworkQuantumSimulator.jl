# Graphs

The starting point of most calculations is a `NamedGraph` from [NamedGraphs.jl](https://github.com/ITensor/NamedGraphs.jl) that encodes the geometry of your tensor network. Vertices correspond to tensors and edges correspond to pairs of tensors that share a bond in the tensor network.

## Built-in Lattice Constructors

![Built-in lattice geometries](lattices.svg)

Several common lattice geometries are provided out of the box:

```julia
g = named_grid((5, 5); periodic = true)         # 2D square lattice
g = named_grid((3, 3, 3); periodic = true)      # 3D cubic lattice
g = named_hexagonal_lattice_graph(4, 4; periodic = false)         # hexagonal lattice
g = heavy_hexagonal_lattice(5, 5)               # heavy-hexagonal lattice (IBM topology)
g = lieb_lattice(5, 5)                          # Lieb lattice
g = named_triangular_lattice_graph(5, 5)        # triangular lattice
g = kagome_lattice(3, 3)                        # kagome lattice
g = penrose_tiling(3)                           # Penrose tiling (3 generations of deflation)
g = named_path_graph(10)                        # 1D chain (MPS)
g = named_comb_tree((4, 4))                     # comb tree
```

Vertices are typically integers or tuples. For instance, `named_grid((5, 5))` produces vertices `(1,1), (1,2), ..., (5,5)`, and `named_path_graph(10)` produces integer vertices `1, 2, ..., 10`.

## Custom Graphs

You can construct arbitrary graph topologies using [NamedGraphs.jl](https://github.com/ITensor/NamedGraphs.jl) directly:

```julia
using NamedGraphs

# Build a custom graph from an edge list
g = NamedGraph(["a", "b", "c", "d"])
add_edge(g, "a" => "b")
add_edge(g, "b" => "c")
add_edge(g, "c" => "d")
add_edge(g, "d" => "a")
```

Any graph that [NamedGraphs.jl](https://github.com/ITensor/NamedGraphs.jl) can represent can be used as the basis for a tensor network state.

## Graph Utilities

Standard graph queries are available and many algorithms defined in [Graphs.jl](https://github.com/JuliaGraphs/Graphs.jl) are overloaded onto the `NamedGraph`:

```julia
vertices(g)          # all vertices
edges(g)             # all edges
neighbors(g, v)      # neighbors of vertex v
nv(g)                # number of vertices
degree(g, v)         # degree of vertex v
is_tree(g)           # check if the graph is a tree
```

## Edge Coloring

Each color is a group of bonds that share no sites. Gates in a group can
therefore be applied without updating the BP environment between them.

```julia
g = named_grid((10, 10))
groups = edge_color(g)     # four groups on this square lattice
groups = edge_color(g, 4)  # request four groups explicitly
```

A site with Δ neighbours needs at least Δ colors. TNQS assigns the first free
color on each bond. If both ends have free colors but none in common, it tries
swapping two colors along a path. This always achieves the minimum on bipartite
graphs, including square, cubic and heavy-hex lattices.

On other graphs, `edge_color(g)` can use an extra color. For example, a triangle
needs three colors even though each site has only two neighbours. If a particular
number of groups matters, use `edge_color(g, k)`.

```@docs
edge_color
```
