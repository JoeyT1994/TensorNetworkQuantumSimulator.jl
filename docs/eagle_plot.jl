include(joinpath(@__DIR__, "tutorial_plot.jl"))

# Kim et al., Nature 618, Fig. 4b.
# https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance/blob/main/Fig4b.ipynb
# Each row gives the angle, experimental estimate and the 15.9th and 84.1st
# percentiles of the bootstrap samples. The estimate can differ from their median.
# For each mitigated estimate and bootstrap sample, use the exponential fit
# if its uncertainty is < 0.5, then the linear fit under the same criterion,
# then the noise-scale-one value.
const IBM_MITIGATED = [
    (0.0000, 1.016889, 0.985217, 1.080899),
    (0.1000, 1.003875, 0.975664, 1.048327),
    (0.2000, 0.956159, 0.918072, 1.004203),
    (0.3000, 0.959664, 0.905219, 0.990099),
    (0.4000, 0.839468, 0.792251, 0.889091),
    (0.5000, 0.811859, 0.774347, 0.865192),
    (0.6000, 0.546410, 0.505968, 0.581404),
    (0.7000, 0.455186, 0.391861, 0.477975),
    (0.8000, 0.194694, 0.162855, 0.250171),
    (1.0000, 0.013018, 0.005472, 0.032373),
    (1.5707, 0.010163, -0.008574, 0.011096),
]
const IBM_RAW = [
    (0.0000, 0.568900, 0.565803, 0.573089),
    (0.1000, 0.566209, 0.562930, 0.569497),
    (0.2000, 0.527756, 0.524100, 0.531210),
    (0.3000, 0.491756, 0.488622, 0.496359),
    (0.4000, 0.425524, 0.421568, 0.430693),
    (0.5000, 0.369941, 0.365521, 0.374083),
    (0.6000, 0.244424, 0.240088, 0.248038),
    (0.7000, 0.150382, 0.146853, 0.155007),
    (0.8000, 0.069720, 0.067541, 0.074353),
    (1.0000, 0.007647, 0.003694, 0.012086),
    (1.5707, -0.002835, 0.001080, 0.006443),
]

function eagle_plot(angles, curves)
    ticks = [(θ, string(θ)) for θ in 0:0.2:1.4]
    push!(ticks, (last(angles), string(round(last(angles); digits = 2))))
    colors = ("#60aec4", "#167ab4", "#8150a9", "#152c51")
    return tutorial_plot(angles, curves; xlabel = "X rotation angle θₕ (rad)", ylabel = "⟨Z₆₂⟩ after 20 steps",
        ymin = -0.065, ymax = 1.11, xticks = ticks, yticks = 0:0.2:1,
        palette = colors[(end - length(curves) + 1):end],
        observations = (
            (; label = "IBM mitigated", color = "#c4420f", filled = false, data = IBM_MITIGATED),
            (; label = "IBM raw", color = "#57677a", filled = true, data = IBM_RAW),
        ))
end

# Optional command-line arguments for examples/ibm_eagle.jl.
function run_eagle_sweeps(args)
    length(args) <= 2 || error("Usage: julia --project=. examples/ibm_eagle.jl [8,16,32,64] [plot.svg]")
    dims = parse.(Int, split(first(args), ','))
    all(>(0), dims) || error("Bond dimensions must be positive")
    length(args) == 2 && length(dims) > 4 && error("Choose up to four bond dimensions for the plot")

    curves = ["χ = $χ" => eagle_sweep(χ) for χ in dims]
    if length(args) == 2
        fig = eagle_plot(EAGLE_ANGLES, curves)
        open(args[2], "w") do io
            show(io, MIME"text/html"(), fig)
        end
    end
end
