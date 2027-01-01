# Render the small data series computed in the tutorials without a plotting dependency.
function tutorial_plot(times, series; xlabel, ylabel, ymax, ymin = 0,
        xticks = zip(times, round.(times; digits = 3)),
        yticks = range(ymin, ymax; length = 5), observations = (),
        palette = ("#1462a6", "#be4d19", "#087d6b", "#793faa"))
    # Give the experimental comparison its own legend row.
    bottom = isempty(observations) ? 258 : 330
    key_y = isempty(observations) ? 22 : 50
    key_x(i) = isempty(observations) ? 628 - (length(series) + 1 - i) * 112 : 24 + 88 * (i - 1)
    x(t) = 62 + 548 * t / last(times)
    y(v) = bottom - (bottom - 70) * (v - ymin) / (ymax - ymin)
    svg = IOBuffer()
    print(svg, """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 $(bottom + 50)" width="100%"
             role="img" aria-label="$ylabel versus $xlabel" font-family="sans-serif"
             font-size="14" fill="#23364b">
          <rect width="640" height="$(bottom + 50)" fill="#f8fafc" rx="8"/>
          <text x="22" y="27" font-weight="bold">$ylabel</text>
          <text x="336" y="$(bottom + 42)" text-anchor="middle">$xlabel</text>
        """)
    for v in yticks
        print(svg, """
            <path d="M62 $(y(v))h548" stroke="#cfd8e1"/>
            <text x="52" y="$(y(v)+5)" text-anchor="end">$(round(v; digits = 3))</text>
            """)
    end
    for (t, label) in xticks
        print(svg, """<text x="$(x(t))" y="$(bottom + 19)" text-anchor="middle">$label</text>""")
    end
    for (i, (label, values)) in enumerate(series)
        color = palette[i]
        left = key_x(i)
        points = join(("$(x(t)),$(y(v))" for (t, v) in zip(times, values)), " ")
        print(svg, """
            <path d="M$left $(key_y)h18" stroke="$color" stroke-width="3"/>
            <text x="$(left+25)" y="$(key_y+5)">$label</text>
            <polyline points="$points" stroke="$color" stroke-width="2.5" fill="none"/>
            """)
        for (t, v) in zip(times, values)
            print(svg, """<circle cx="$(x(t))" cy="$(y(v))" r="3.5" fill="$color"><title>$label, $xlabel = $t, $ylabel = $(round(v; digits = 5))</title></circle>""")
        end
    end
    # Experimental points are independent estimates with asymmetric uncertainties.
    for (j, obs) in enumerate(observations)
        (; label, color, filled, data) = obs
        radius, fill = filled ? (2.5, color) : (4, "white")
        left = key_x(length(series) + 1) + (j - 1) * 140
        print(svg, """
            <circle cx="$(left+7)" cy="$key_y" r="$radius" fill="$fill" stroke="$color" stroke-width="2"/>
            <text x="$(left+18)" y="$(key_y+5)">$label</text>
            """)
        for (t, v, lower, upper) in data
            hi, lo = y(upper), y(lower)
            print(svg, """
                <path d="M$(x(t)) $hi V$lo M$(x(t)-4) $hi h8 M$(x(t)-4) $lo h8" stroke="$color" stroke-width="1.5"/>
                <circle cx="$(x(t))" cy="$(y(v))" r="$radius" fill="$fill" stroke="$color" stroke-width="2">
                    <title>$label, $xlabel = $t, $ylabel = $v</title>
                </circle>
                """)
        end
    end
    print(svg, "</svg>")
    return Base.HTML(String(take!(svg)))
end
