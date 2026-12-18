@eval module $(gensym())
using Adapt: adapt
using Dictionaries: Dictionary
using TensorNetworkQuantumSimulator
using TensorNetworkQuantumSimulator: TensorInterface as TI
using Test
const TNQS = TensorNetworkQuantumSimulator

@testset "Network and cache storage" begin
    g = named_grid((2, 2))
    # Each vector has the concrete index type returned by the backend.
    vs = collect(vertices(g))
    sites = Dictionary(vs, [[TI.new_index(2; tags = "S=1/2")] for _ in vs])
    ψ = zerostate(g, sites)
    @test siteinds(ψ) === sites
    @test typeof(siteinds(copy(ψ))) === typeof(sites)
    @test TI.index_type(TNQS.tensor_type(ψ)) >: typeof(only(sites[first(vs)]))

    e = first(edges(g))
    for form in (QuadraticForm(ψ), BilinearForm(ψ, ψ))
        cache = BeliefPropagationCache(form)
        m = message(cache, e)
        TNQS.setmessage!(cache, e, [m])
        converted = adapt(Float32, cache)
        @test eltype(only(message(converted, e))) == Float32
        @test all(t -> eltype(t) == Float32, TNQS.bp_factors(network(converted), first(vs)))
        @test eltype(only(message(cache, e))) == Float64
        @test eltype(ψ[first(vs)]) == Float64
    end

    ctm = CTMRGCache(ψ, 2)
    @test eltype(messages(ctm)) === TNQS.tensor_type(ψ)
    @test typeof(copy(ctm)) === typeof(ctm)
    @test eltype(first(values(adapt(Float32, ctm).corners))) == Float32
end
end
