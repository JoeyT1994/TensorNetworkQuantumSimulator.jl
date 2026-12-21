# Render the small data series computed in the tutorials without a plotting dependency.
function tutorial_plot(times, series; xlabel, ylabel, ymax, ymin = 0,
        xticks = zip(times, round.(times; digits = 3)),
        yticks = range(ymin, ymax; length = 5), observations = ())
    x(t) = 62 + 548 * t / last(times)
    y(v) = 258 - 188 * (v - ymin) / (ymax - ymin)
    palette = ("#1462a6", "#be4d19", "#087d6b", "#793faa")
    key(i) = 628 - (length(series) + length(observations) + 1 - i) * 112
    svg = IOBuffer()
    print(svg, """
        <svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 308" width="100%"
             role="img" aria-label="$ylabel versus $xlabel" font-family="sans-serif"
             font-size="14" fill="#23364b">
          <rect width="640" height="308" fill="#f8fafc" rx="8"/>
          <text x="22" y="27" font-weight="bold">$ylabel</text>
          <text x="336" y="300" text-anchor="middle">$xlabel</text>
        """)
    for v in yticks
        print(svg, """
            <path d="M62 $(y(v))h548" stroke="#cfd8e1"/>
            <text x="52" y="$(y(v)+5)" text-anchor="end">$(round(v; digits = 3))</text>
            """)
    end
    for (t, label) in xticks
        print(svg, """<text x="$(x(t))" y="277" text-anchor="middle">$label</text>""")
    end
    for (i, (label, values)) in enumerate(series)
        color = palette[i]
        left = key(i)
        points = join(("$(x(t)),$(y(v))" for (t, v) in zip(times, values)), " ")
        print(svg, """
            <path d="M$left 22h18" stroke="$color" stroke-width="3"/>
            <text x="$(left+25)" y="27">$label</text>
            <polyline points="$points" stroke="$color" stroke-width="2.5" fill="none"/>
            """)
        for (t, v) in zip(times, values)
            print(svg, """<circle cx="$(x(t))" cy="$(y(v))" r="3.5" fill="$color"><title>$label, $xlabel = $t, $ylabel = $(round(v; digits = 5))</title></circle>""")
        end
    end
    # Experimental points are independent estimates with asymmetric uncertainties.
    for (j, (label, data)) in enumerate(observations)
        i = length(series) + j
        color, left = palette[i], key(i)
        print(svg, """
            <circle cx="$(left+7)" cy="22" r="4" fill="white" stroke="$color" stroke-width="2"/>
            <text x="$(left+18)" y="27">$label</text>
            """)
        for (t, v, minus, plus) in data
            hi, lo = y(v + plus), y(v - minus)
            print(svg, """
                <path d="M$(x(t)) $hi V$lo M$(x(t)-4) $hi h8 M$(x(t)-4) $lo h8" stroke="$color" stroke-width="1.5"/>
                <circle cx="$(x(t))" cy="$(y(v))" r="4" fill="white" stroke="$color" stroke-width="2">
                    <title>$label, $xlabel = $t, $ylabel = $v</title>
                </circle>
                """)
        end
    end
    print(svg, "</svg>")
    return Base.HTML(String(take!(svg)))
end
