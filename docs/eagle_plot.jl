include(joinpath(@__DIR__, "tutorial_plot.jl"))

# Kim et al., Nature 618, Fig. 4b. Each row gives angle, estimate, lower
# error and upper error. Rounded to six decimals from the authors' notebook.
# https://github.com/youngseok-kim1/Evidence-for-the-utility-of-quantum-computing-before-fault-tolerance/blob/main/Fig4b.ipynb
# The plotted estimates use the exponential fit if its uncertainty is < 0.5,
# then the linear fit under the same criterion, then the noise-scale-one value.
# The errors are the bootstrap median minus the 15.9th percentile and the
# 84.1st percentile minus the median, as in the original plot.
const IBM_MITIGATED = [
    (0.0000, 1.016889, 0.039047, 0.056635),
    (0.1000, 1.003875, 0.029932, 0.042731),
    (0.2000, 0.956159, 0.037319, 0.048812),
    (0.3000, 0.959664, 0.037852, 0.047028),
    (0.4000, 0.839468, 0.044651, 0.052190),
    (0.5000, 0.811859, 0.039389, 0.051457),
    (0.6000, 0.546410, 0.038960, 0.036476),
    (0.7000, 0.455186, 0.038790, 0.047324),
    (0.8000, 0.194694, 0.035928, 0.051388),
    (1.0000, 0.013018, 0.010263, 0.022111),
    (1.5707, 0.010163, 0.005389, 0.009317),
]
const IBM_RAW = [
    (0.0000, 0.568900, 0.003857, 0.003429),
    (0.1000, 0.566209, 0.003758, 0.002808),
    (0.2000, 0.527756, 0.003792, 0.003317),
    (0.3000, 0.491756, 0.003373, 0.004364),
    (0.4000, 0.425524, 0.004174, 0.004950),
    (0.5000, 0.369941, 0.004920, 0.003643),
    (0.6000, 0.244424, 0.004440, 0.003509),
    (0.7000, 0.150382, 0.003810, 0.004343),
    (0.8000, 0.069720, 0.002692, 0.004121),
    (1.0000, 0.007647, 0.004507, 0.003885),
    (1.5707, -0.002835, 0.002086, 0.003277),
]

function eagle_plot(angles, curves)
    ticks = zip((0, π/8, π/4, 3π/8, π/2), ("0", "π/8", "π/4", "3π/8", "π/2"))
    return tutorial_plot(angles, curves; xlabel = "X rotation angle θₕ (rad)", ylabel = "⟨Z₆₂⟩ at step 20",
        ymin = -0.08, ymax = 1.12, xticks = ticks, yticks = 0:0.25:1,
        observations = ("Mitigated" => IBM_MITIGATED, "Raw" => IBM_RAW))
end
