# s_a⟨v_x²⟩ and s_a⟨v_y²⟩ (lab) from part_MSDx, part_MSDy at t → 0, and the fluid-frame values
# to leading order in the fluctuation: δv_x = u'_x/γ², δv_y = u'_y/γ (boost along x).
# s_a is the rest value (record s_a / γ).
using HDF5, Printf, Statistics
root = ARGS[1]
function ext(fs, key)
    a1 = Float64[]; a2 = Float64[]; t1 = t2 = 0.0
    for f in fs
        h5open(f) do g
            t = read(g["part_t"]); m = read(g[key])
            i = findfirst(>(0), t)
            t1, t2 = t[i], t[i+1]
            push!(a1, m[i] / t[i]^2); push!(a2, m[i+1] / t[i+1]^2)
        end
    end
    f1, f2 = mean(a1), mean(a2)
    return (t2 * f1 - t1 * f2) / (t2 - t1), f1
end
@printf("%-20s %6s %6s  %8s %8s  %8s %8s  %6s\n", "set", "v", "s_a0", "x lab", "y lab", "x' fl", "y' fl", "x'/y'")
for set in sort(readdir(root))
    d = joinpath(root, set)
    isdir(d) || continue
    fs = filter(f -> endswith(f, ".h5"), readdir(d; join=true))
    isempty(fs) && continue
    sa = NaN; v = 0.0
    for l in eachline(replace(fs[1], ".h5" => ".toml"))
        m = match(r"^\s*s_a\s*=\s*([0-9.eE+-]+)", l); m === nothing || isnan(sa) && (sa = parse(Float64, m[1]))
    end
    h5open(fs[1]) do g
        a = attributes(g)
        v = haskey(a, "v0") ? read(a["v0"]) : (haskey(a, "boost") ? read(a["boost"]) : 0.0)
    end
    occursin("v08", set) && (v = 0.8)
    γ = 1 / sqrt(1 - v^2)
    sa0 = sa / γ
    x0, _ = ext(fs, "part_MSDx"); y0, _ = ext(fs, "part_MSDy")
    xf = x0 * γ^4; yf = y0 * γ^2
    @printf("%-20s %6.2f %6.1f  %8.4f %8.4f  %8.4f %8.4f  %6.3f\n", set, v, sa0, sa0 * x0, sa0 * y0, sa0 * xf, sa0 * yf, xf / yf)
end
