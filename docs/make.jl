using TensorNetworkQuantumSimulator
using Documenter

DocMeta.setdocmeta!(TensorNetworkQuantumSimulator, :DocTestSetup, :(using TensorNetworkQuantumSimulator); recursive = true)

makedocs(;
    modules = [TensorNetworkQuantumSimulator],
    authors = "Joseph Tindall <jtindall@flatironinstitute.org> and contributors",
    sitename = "TensorNetworkQuantumSimulator.jl",
    checkdocs = :exports,
    format = Documenter.HTML(;
        canonical = "https://JoeyT1994.github.io/TensorNetworkQuantumSimulator.jl",
        edit_link = "main",
        assets = String[],
    ),
    pages = [
        "Home" => "index.md",
        "Getting Started" => "getting_started.md",
        "Graphs" => "graphs.md",
        "Tensor Networks" => "states.md",
        "Gate Application" => "gates.md",
        "Circuits from Qiskit" => "qiskit.md",
        "Using from Python" => "python.md",
        "Expectation Values" => "expectation_values.md",
        "Entanglement Entropy" => "entanglement.md",
        "Sampling" => "sampling.md",
        "Caches" => "caches.md",
        "Advanced Topics" => "advanced.md",
        "IBM's Kicked Ising Experiment" => "kicked_ising.md",
        "API Reference" => "api.md",
        "Tensor Interface" => "tensor_interface.md",
    ],
)

deploydocs(;
    repo = "github.com/JoeyT1994/TensorNetworkQuantumSimulator.jl",
    devbranch = "main",
)
