# defaults_waves_v08.jl — stage 2 of docs/defaults_plan.tex in motion: the plane waves of the fluid moving
# at v along x (nersc/campaign_defaults_v08_s2.txt, examples/sound.jl --v) against the exact modes, and
# against the cutoff correction found at rest (sec:s2waves) carried to the lab frame.
#
# The five waves (the tag v08_<set>_<wave>_lh<ℓ/h>_kl<kℓ>):
#   sound_xp, sound_xm   k along the flow, the sound going down (+1) and up (−1) the flow in the fluid frame;
#   sound_y              k transverse to the flow;
#   shear_x, shear_y     k along and transverse to the flow.
#
# The prediction: at rest Γ'/Γ'_exact = 1 + α (k'h)², Ω'/ω'_exact = 1 + c₂ (k'h)² (DW_ALPHA, DW_C2; the
# C4 values 0.10, −0.035 by default).  The rest-frame dispersion with this factor,
#     ω'(k') = ±c_s k' (1 + c₂ (k'h)²) − i (ν k'²/2)(1 + α (k'h)²)      (sound),
# is solved for the lab ω at the lab k (ω' = γ(ω − v k_x), k'_x = γ(k_x − v ω), complex), with and
# without the factor; the ratio is the predicted Γ/Γ_exact and Ω/Ω_exact.  Shear: Γ = Γ'/γ at
# k' = (k_x/γ, k_y), so the factor is 1 + α (k'h)².  h is taken the same in both frames.
#
# Reads:  <ROOT>/<tag>/<tag>.toml ([numbers], [outcome] Gamma, omega, Gamma_exact, omega_exact) and, for
#         shear, <tag>_mode.csv (|c(t)|: the rate over the first tenth, as at rest).
# Writes: the table to stdout; DW_FIG=1 defaults_v08_s2_waves.png in SR_FIGDIR (--project=.).
#
# Run (login node): julia --project=. examples/defaults_waves_v08.jl [ROOT]
using TOML, Printf, Statistics

const ROOT = length(ARGS) >= 1 ? ARGS[1] : joinpath(ENV["SCRATCH"], "sph", "defaults_v08_s2")
const ALPHA = parse(Float64, get(ENV, "DW_ALPHA", "0.10"))
const C2 = parse(Float64, get(ENV, "DW_C2", "-0.035"))
const PFX = get(ENV, "DW_PREFIX", "")      # the prefix of the tags (qv_, tv_: campaign_quads_v08.txt)
const WAVES = ("sound_xp", "sound_xm", "sound_y", "shear_x", "shear_y")

# the rate of ln|c(t)| over the first tenth of the run
function first_tenth(csv)
    t, a = Float64[], Float64[]
    for (i, l) in enumerate(eachline(csv))
        i == 1 && continue
        x = parse.(Float64, split(l, ","))
        push!(t, x[1])
        push!(a, x[2])
    end
    j = max(3, (length(t) - 1) ÷ 10 + 1)
    tt = t[1:j]
    la = log.(a[1:j])
    return -sum((tt .- mean(tt)) .* (la .- mean(la))) / sum(abs2, tt .- mean(tt))
end

# the lab ω of the sound at lab k (along x, or along y), the rest dispersion with the factor (a, c2)
function sound_lab(k, along, br, v, cs, ν, h, a, c2)
    γ = 1 / sqrt(1 - v^2)
    F(kp) = br * cs * kp * (1 + c2 * (kp * h)^2) - im * ν * kp^2 / 2 * (1 + a * (kp * h)^2)
    if along
        G = ω -> γ * (ω - v * k) - F(γ * (k - v * ω))
        ω = complex(v * k + br * cs * k / γ)
    else
        G = ω -> γ * ω - F(sqrt(k^2 + (γ * v * ω)^2))
        ω = complex(cs * k / γ)
    end
    for _ in 1:100
        g = G(ω)
        d = 1e-7 * max(1, abs(ω))
        ω -= g / ((G(ω + d) - g) / d)
    end
    return ω
end

function predicted(wave, k, v, cs, ν, h)
    γ = 1 / sqrt(1 - v^2)
    if startswith(wave, "shear")
        kp = wave == "shear_x" ? k / γ : k
        return (G=1 + ALPHA * (kp * h)^2, O=NaN)
    end
    along = wave != "sound_y"
    br = wave == "sound_xm" ? -1 : 1
    w0 = sound_lab(k, along, br, v, cs, ν, h, 0.0, 0.0)
    w1 = sound_lab(k, along, br, v, cs, ν, h, ALPHA, C2)
    return (G=imag(w1) / imag(w0), O=real(w1) / real(w0))
end

rs = []
for d in sort(readdir(ROOT))
    m = match(Regex("^" * PFX * raw"v08_(c\dh\d)_(sound_xp|sound_xm|sound_y|shear_x|shear_y)_lh([0-9.]+)_kl([0-9.]+)$"), d)
    m === nothing && continue
    f = joinpath(ROOT, d, d * ".toml")
    isfile(f) || continue
    r = TOML.parsefile(f)
    o = get(r, "outcome", Dict())
    haskey(o, "Gamma") || continue
    c = r["numbers"]["cutoff"]
    fl = r["numbers"]["fluid"]
    v = fl["v"]
    h = fl["ell"] / c["ell_over_h"]
    k = c["kh"] / h
    cs = sqrt(fl["cs2"])
    ν = fl["ell"]
    wave = m[2]
    Γx = o["Gamma_exact"]
    G = o["Gamma"] / Γx
    csv = joinpath(ROOT, d, d * "_mode.csv")
    G1 = startswith(wave, "shear") && isfile(csv) ? first_tenth(csv) / Γx : G
    O = abs(o["omega_exact"]) > 1e-9 ? o["omega"] / o["omega_exact"] : NaN
    p = predicted(wave, k, v, cs, ν, h)
    push!(rs, (; tag=d, set=m[1], wave, lh=parse(Float64, m[3]), kl=parse(Float64, m[4]), kh=c["kh"], G, G1, O,
               Gp=p.G, Op=p.O, Gt=Γx * r["driver"]["t_end"]))
end

println("defaults_waves_v08.jl: $(length(rs)) runs in $ROOT (α = $ALPHA, c₂ = $C2 at rest)")
@printf("%-8s %-9s %6s %6s %6s | %8s %8s %8s | %8s %8s | %6s\n", "set", "wave", "l/h", "kl", "kh", "G/Gex",
        "G1/Gex", "pred", "W/Wex", "pred", "Gex t")
for w in WAVES, r in sort(filter(r -> r.wave == w, rs); by=r -> (r.set, r.kh, r.lh))
    @printf("%-8s %-9s %6g %6g %6.3f | %8.4f %8.4f %8.4f | %8.4f %8.4f | %6.2f\n", r.set, r.wave, r.lh, r.kl, r.kh,
            r.G, r.G1, r.Gp, r.O, r.Op, r.Gt)
end

if get(ENV, "DW_FIG", "0") == "1"
    include(joinpath(@__DIR__, "plotsetup.jl"))
    lhs = sort(unique(r.lh for r in rs))
    cmap = get_cmap("viridis")
    col(lh) = cmap((findfirst(==(lh), lhs) - 1) / max(1, length(lhs) - 1))
    mk = Dict("c4h3" => "o", "c4h2" => "s")
    title = Dict("sound_xp" => "sound along, +1 (down the flow)", "sound_xm" => "sound along, \$-1\$ (up the flow)",
                 "sound_y" => "sound transverse", "shear_x" => "shear, \$k\$ along", "shear_y" => "shear, \$k\$ transverse")
    fig, axs = subplots(2, 5; figsize=(19, 7.2), sharex=true)
    for (j, w) in enumerate(WAVES), (i, (fld, pf)) in enumerate(((:G1, :Gp), (:O, :Op)))
        ax = axs[i, j]
        R = filter(r -> r.wave == w, rs)
        if i == 2 && startswith(w, "shear")
            ax.axis("off")
            continue
        end
        for r in R
            ax.plot(r.kh, getfield(r, fld), mk[r.set]; color=col(r.lh), mfc=r.set == "c4h3" ? col(r.lh) : "white")
            ax.plot(r.kh, getfield(r, pf), "x"; color="k", ms=6)
        end
        ax.axhline(1; color="gray", lw=0.6)
        i == 1 && ax.set_title(title[w]; fontsize=11)
        i == 2 && ax.set_xlabel("\$kh\$ (lab)")
        j == 1 && ax.set_ylabel(i == 1 ? "\$\\Gamma/\\Gamma_{\\rm exact}\$" : "\$\\Omega/\\Omega_{\\rm exact}\$")
    end
    for j in 4:5        # the shear columns have no Ω row: their kh axis on the Γ row
        axs[1, j].tick_params(labelbottom=true)
        axs[1, j].set_xlabel("\$kh\$ (lab)")
    end
    axs[2, 1].ticklabel_format(useOffset=false)
    hs = [axs[1, 1].plot([], [], "o"; color=col(lh))[1] for lh in lhs]
    push!(hs, axs[1, 1].plot([], [], "o"; color="gray")[1], axs[1, 1].plot([], [], "s"; color="gray", mfc="white")[1],
          axs[1, 1].plot([], [], "x"; color="k")[1])
    labs = vcat(["\$\\ell/h=$lh\$" for lh in lhs], ["\$h/a=3\$", "\$h/a=2\$", "rest cutoff seen in the lab"])
    fig.legend(hs, labs; loc="lower center", ncol=length(labs), fontsize=10, bbox_to_anchor=(0.5, -0.03))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(figpath("defaults_v08_s2_waves.png"); dpi=200)
    println("wrote ", figpath("defaults_v08_s2_waves.png"))
end
