# eres_e1_plots.jl — the figures and numbers of stage E1 (docs/energy_residual.tex) from the
# runs of nersc/campaign_eres.txt.
#
# Run:  SR_DATADIR=$SCRATCH/sph/eres SR_FIGDIR=<dir> julia --project=. examples/eres_e1_plots.jl
#
# Figures eres_conservation.png, eres_noise.png, eres_wave.png, eres_gradient.png,
# eres_waves_raw.png, eres_waves.png; the numbers are printed.
using Printf, DelimitedFiles, Statistics
include(joinpath(@__DIR__, "eres_dispersion.jl"))
include(joinpath(@__DIR__, "plotsetup.jl"))

const D = get(ENV, "SR_DATADIR", pwd())
const HES = ("1.0", "0.5")
const COL = Dict("1.0" => "C0", "0.5" => "C3")
dfile(t, he) = joinpath(D, "eres_$(t)_he$he", @sprintf("eres_%s_he%.2f.txt", t, parse(Float64, he)))

readnum(f) = readdlm(f; comments=true, comment_char='#')
header(f) = first(l for l in eachline(f) if startswith(l, "#"))
hdrval(h, k) = parse(Float64, match(Regex("$k=([0-9.eE+-]+)"), h)[1])

# ── conservation and the noise ───────────────────────────────────────────────
fig, axs = subplots(2, 2; figsize=(10, 7))
fign, axn = subplots(1, 1; figsize=(6, 4.2))
for he in HES
    f = dfile("noise", he)
    isfile(f) || (println("missing $f"); continue)
    d = readnum(f)
    h = header(f)
    gdt = hdrval(h, "gamma_E dt")
    gt, tt = d[:, 1], d[:, 2]
    E0 = d[1, 4]
    lab = "h_e/h = $he"
    axs[1].plot(tt, (d[:, 4] .- E0) ./ E0, COL[he]; label=lab)
    axs[2].plot(tt, hypot.(d[:, 5] .- d[1, 5], d[:, 6] .- d[1, 6]) ./ E0, COL[he]; label=lab)
    axs[3].plot(tt, d[:, 7] .- d[1, 7], COL[he]; label=lab)
    axs[4].plot(tt, d[:, 9], COL[he]; label="max|Δm|, " * lab)
    axs[4].plot(tt, d[:, 10], COL[he] * "--"; label="max|Δx|, " * lab)
    ds = diff(d[:, 7])
    @printf("noise h_e/h=%s: max|ΔΣE/ΣE| = %.1e, max|ΔΣxE|/(ΣE h) = %.1e, min step of Σs = %.2e (of max %.2e), max|Δm| = %g, max|Δx| = %g\n",
            he, maximum(abs, (d[:, 4] .- E0) ./ E0),
            maximum(hypot.(d[:, 5] .- d[1, 5], d[:, 6] .- d[1, 6])) / E0,
            minimum(ds), maximum(ds), maximum(d[:, 9]), maximum(d[:, 10]))

    # the variance of β⁰ against the white-noise prediction on the lattice,
    # ⟨(1 − Γ(k)Δt)^{2n}⟩ over the zone
    rs, ws, latt = eres_lattice_star(3.0, parse(Float64, he))

    # the realizations: the first run and those of ERES_SEED, averaged
    vs = [d[:, 3] ./ d[1, 3]]
    for sd in 101:108
        fs = joinpath(D, "eres_noise_he$(he)_s$sd", @sprintf("eres_noise_he%.2f_s%d.txt",
                                                             parse(Float64, he), sd))
        isfile(fs) || continue
        ds = readnum(fs)
        size(ds, 1) == size(d, 1) && push!(vs, ds[:, 3] ./ ds[1, 3])
    end
    for vv in vs[2:end]
        axn.semilogy(gt, vv, COL[he]; lw=0.4, alpha=0.5)
    end
    v = sum(vs) ./ length(vs)
    verr = length(vs) > 1 ? [std(getindex.(vs, i)) / sqrt(length(vs)) for i in eachindex(gt)] :
           zero(v)
    pred = [eres_bz_average(g -> (1 - g * gdt)^(2 * round(Int, x / gdt)), rs, ws, latt; n=48)
            for x in gt]
    m0 = eres_bz_average(identity, rs, ws, latt)
    axn.semilogy(gt, v, COL[he]; lw=2, label="mean of $(length(vs)) runs, " * lab)
    axn.semilogy(gt, pred, COL[he] * "--"; lw=1, label="lattice theory (white noise)")
    axn.semilogy(gt, exp.(-2m0 .* gt), COL[he] * ":"; lw=1,
                 label=@sprintf("e^{-2 m₀ γ_E t}, m₀ = %.2f", m0))
    i1 = findfirst(>=(1 - 1e-9), gt)
    i5 = findfirst(>=(5 - 1e-9), gt)
    i01 = findfirst(>=(0.1 - 1e-9), gt)
    @printf("noise h_e/h=%s (%d runs): var/var0 at γt=0.1 %.4f(%.0f) theory %.4f; γt=1 %.4f(%.0f) theory %.4f; γt=5 %.4f(%.0f) theory %.4f; m₀ = %.4f\n",
            he, length(vs), v[i01], 1e4 * verr[i01], pred[i01], v[i1], 1e4 * verr[i1], pred[i1],
            v[i5], 1e4 * verr[i5], pred[i5], m0)
end
titles = ("(a) total energy, (ΣE − ΣE₀)/ΣE₀", "(b) energy dipole, |Δ Σ x E| / (ΣE₀ h)",
          "(c) entropy, Σs − Σs₀", "(d) momenta and positions")
for (i, ax) in enumerate(axs)
    ax.set_xlabel("t / t_mic")
    ax.set_title(titles[i])
    ax.legend(; fontsize=9)
end
axs[4].set_ylim(-0.1, 1)
fig.tight_layout()
fig.savefig(figpath("eres_conservation.png"))
axn.set_xlabel("γ_E t")
axn.set_ylabel("var β⁰ (t) / var β⁰ (0)")
axn.set_ylim(1e-3, 1.2)
axn.legend(; fontsize=8)
fign.savefig(figpath("eres_noise.png"))

# ── the temperature wave ─────────────────────────────────────────────────────
fig, axs = subplots(1, 2; figsize=(11, 4.3))
kk = range(0.05, 3.2; length=200)
for he in HES
    f = dfile("wave", he)
    isfile(f) || (println("missing $f"); continue)
    lines = readlines(f)
    hef = parse(Float64, he)
    rs, ws, latt = eres_lattice_star(3.0, hef)
    kpts = Float64[]
    gpts = Float64[]
    for (j, hl) in enumerate(filter(l -> startswith(l, "# wave"), lines))
        nk = parse(Int, match(r"n=(\d+)", hl)[1])
        kh = hdrval(hl, "kh")
        gdt = hdrval(hl, "gamma_E dt")
        rows = [parse.(Float64, split(l)) for l in lines
                if !startswith(l, "#") && parse(Int, split(l)[1]) == nk]
        gt = [r[2] for r in rows]
        A = [r[4] for r in rows]
        y = log.(abs.(A ./ A[1]))
        ok = y .> log(1e-4)                                    # above the roundoff floor
        s = -sum(gt[ok] .* y[ok]) / sum(gt[ok] .^ 2)           # slope per γ_E t
        Γ = (1 - exp(-s * gdt)) / gdt                          # per step, (1 − ΓΔt)
        th = eres_gamma(SVector(kh, 0.0), rs, ws)
        push!(kpts, kh * hef)
        push!(gpts, Γ)
        @printf("wave h_e/h=%s n=%d kh=%.4f k h_e=%.4f: Γ/γ_E = %.6e, lattice %.6e (ratio %.5f), c4 (k h_e)^4 = %.3e\n",
                he, nk, kh, kh * hef, Γ, th, Γ / th, eres_c4(rs, ws, hef)[1] * (kh * hef)^4)
        axs[1].plot(gt, y, COL[he]; alpha=0.4 + 0.6j / 6, lw=1.2,
                    label=j == 1 ? "h_e/h = $he (n = 1…8)" : nothing)
    end
    th = [eres_gamma(SVector(k / hef, 0.0), rs, ws) for k in kk]
    c4 = eres_c4(rs, ws, hef)[1]
    axs[2].loglog(kpts, gpts, "o"; color=COL[he], label="runs, h_e/h = $he")
    axs[2].loglog(kk, th, "-"; color=COL[he], lw=1, label="lattice theory, h_e/h = $he")
    axs[2].loglog(kk, c4 .* kk .^ 4, ":"; color=COL[he], lw=1,
                  label=@sprintf("%.4f (k h_e)⁴", c4))
end
axs[1].set_xlabel("γ_E t")
axs[1].set_ylabel("ln |A(t)/A(0)|,  A the cos(kx) mode of β⁰")
axs[1].set_title("(a) the decay of the temperature wave")
axs[1].legend(; fontsize=9)
axs[2].set_xlabel("k h_e")
axs[2].set_ylabel("Γ / γ_E")
axs[2].set_title("(b) the rate against k h_e")
axs[2].legend(; fontsize=8)
fig.tight_layout()
fig.savefig(figpath("eres_wave.png"))

# ── the uniform gradient ─────────────────────────────────────────────────────
fig, axs = subplots(2, 1; figsize=(8, 6.5), sharex=true)
for he in HES
    f = dfile("gradient", he)
    isfile(f) || (println("missing $f"); continue)
    d = readnum(f)
    hef = parse(Float64, he)
    t0 = d[d[:, 1] .== 0, :]
    o = sortperm(t0[:, 2])
    axs[1].plot(t0[o, 2], t0[o, 4], "."; ms=2, color=COL[he], label="h_e/h = $he, γ_E t = 0")
    Lh = maximum(t0[:, 2]) + 0.2
    far = [minimum(abs.(x .- (Lh / 4, 3Lh / 4, Lh / 4 + Lh, 3Lh / 4 - Lh))) > 4hef
           for x in t0[:, 2]]
    @printf("gradient h_e/h=%s: max |δE| far from the kinks (> 4 h_e) = %.1e, at the kinks %.1e\n",
            he, maximum(abs, t0[far, 4]), maximum(abs, t0[.!far, 4]))
    for (gt, ls) in ((10.0, "."), (100.0, "x"))
        dd = d[d[:, 1] .≈ gt, :]
        isempty(dd) && continue
        oo = sortperm(dd[:, 2])
        axs[2].plot(dd[oo, 2], (dd[oo, 3] .- t0[sortperm(t0[:, 2]), 3][1:length(oo)]) ./ t0[1, 3],
                    ls; ms=gt == 10 ? 2 : 3, color=COL[he],
                    label="h_e/h = $he, γ_E t = $(Int(gt))")
    end
end
axs[1].set_ylabel("δE / (Δt γ_E C T² β⁰)")
axs[1].set_title("(a) the transfer of one step against x (kinks at L/4, 3L/4)")
axs[2].set_ylabel("Δβ⁰ / β⁰ since t = 0")
axs[2].set_xlabel("x / h")
axs[2].set_title("(b) the change of the profile")
for ax in axs
    ax.axvline(6.0; color="k", lw=0.5)
    ax.axvline(18.0; color="k", lw=0.5)
    ax.legend(; fontsize=8)
end
fig.tight_layout()
fig.savefig(figpath("eres_gradient.png"))

# ── the stage 2 waves ────────────────────────────────────────────────────────
function wave_record(tag)
    f = joinpath(D, tag, "$tag.toml")
    isfile(f) || return nothing
    r = Dict{String,Float64}()
    for l in eachline(f)
        m = match(r"^(Gamma|Gamma_hydro|kh|h|dt|omega|omega_hydro) = ([0-9.eE+-]+)$", l)
        # the last occurrence: h and kh appear first as the inputs (config.physics), then
        # as the values of the run after the box is snapped to the lattice
        m === nothing || (r[m[1]] = parse(Float64, m[2]))
    end
    return r
end

const KHS = ("0.33", "0.50", "0.67", "1.00")
const SOUNDPTS = []
const CS = 1 / sqrt(2)
fig, axs = subplots(1, 2; figsize=(11, 4.3))
rs1 = Dict(he => eres_lattice_star(3.0, parse(Float64, he)) for he in HES)
println("\nstage 2 waves: ΔΓ = Γ(γ_E) − Γ(0); prediction ½Γ_E(k) (sound), 0 (shear)")
for (iw, wave) in enumerate(("sound", "shear"))
    for he in HES, (G, mk) in ((0.5, "s"), (2, "o"))
        xs = Float64[]
        ys = Float64[]
        for kh in KHS
            r0 = wave_record("eres_$(wave)_kh$(kh)_G0_he1.0")
            r1 = wave_record("eres_$(wave)_kh$(kh)_G$(G)_he$(he)")
            (r0 === nothing || r1 === nothing) && continue
            γE = G * CS / r1["h"]
            ΔΓ = r1["Gamma"] - r0["Gamma"]
            th = eres_gamma(SVector(r1["kh"], 0.0), rs1[he][1], rs1[he][2])
            # the coupling of the particle temperatures to the wave: W̃(kh)² (c_s k/ω_R)², with
            # ω_R measured in the run without the step
            Wk = eres_kernel_ft(r1["kh"])
            cpl = Wk^2 * (CS * r1["kh"] / r1["h"] / r0["omega"])^2
            push!(xs, r1["kh"])
            push!(ys, ΔΓ / γE)
            wave == "sound" && push!(SOUNDPTS, (r1["kh"], he, G, ΔΓ / γE, th / 2, cpl))
            @printf("  %-5s kh=%.3f G=%-3g h_e/h=%s: Γ0 = %.6f, ΔΓ/γ_E = %+.4e, ½Γ_E/γ_E = %.4e (ratio %.3f; W̃²(c_s k/ω)² = %.3f), ΔΓ/Γ0 = %+.3f, γ_E Δt = %.3f\n",
                    wave, r1["kh"], G, he, r0["Gamma"], ΔΓ / γE, th / 2,
                    wave == "sound" ? ΔΓ / γE / (th / 2) : NaN, cpl, ΔΓ / r0["Gamma"],
                    γE * r1["dt"])
        end
        isempty(xs) && continue
        axs[iw].plot(xs, ys, mk; color=COL[he], mfc=G == 2 ? COL[he] : "none",
                     label="γ_E h/c_s = $G, h_e/h = $he")
    end
    for he in HES
        th = [eres_gamma(SVector(k, 0.0), rs1[he][1], rs1[he][2]) / 2 for k in kk[kk .< 1.1]]
        wave == "sound" && axs[iw].plot(kk[kk .< 1.1], th, "-"; color=COL[he], lw=1,
                                        label="½ Γ_E(k)/γ_E, lattice, h_e/h = $he")
        if wave == "sound"
            p = sort([q for q in SOUNDPTS if q[2] == he && q[3] == 2]; by=first)
            axs[iw].plot(first.(p), [q[5] * q[6] for q in p], "x"; color=COL[he], ms=8,
                         label="× W̃² (c_s k/ω_R)², h_e/h = $he")
        end
    end
    wave == "sound" && axs[iw].set_yscale("log")
    axs[iw].axhline(0; color="k", lw=0.5)
    axs[iw].set_xlabel("k h")
    axs[iw].set_ylabel("ΔΓ / γ_E")
    axs[iw].set_title(wave == "sound" ? "(a) sound" : "(b) shear")
    axs[iw].legend(; fontsize=8)
end
fig.tight_layout()
fig.savefig(figpath("eres_waves.png"))

# the raw curves: |c(t)|/|c(0)| at kh = 0.67 for every setting
fig, axs = subplots(1, 2; figsize=(11, 4.3))
for (iw, wave) in enumerate(("sound", "shear"))
    for (G, he, st) in ((0, "1.0", "k-"), (0.5, "1.0", "C0--"), (2, "1.0", "C0-"),
                        (0.5, "0.5", "C3--"), (2, "0.5", "C3-"))
        tag = "eres_$(wave)_kh0.67_G$(G)_he$(he)"
        f = joinpath(D, tag, "$(tag)_mode.csv")
        isfile(f) || continue
        d = readdlm(f, ','; skipstart=1)
        r = wave_record(tag)
        axs[iw].semilogy(d[:, 1] .* CS ./ r["h"], d[:, 2] ./ d[1, 2], st; lw=1,
                         label=G == 0 ? "γ_E = 0" : "γ_E h/c_s = $G, h_e/h = $he")
    end
    axs[iw].set_xlabel("t c_s / h")
    axs[iw].set_ylabel("|c(t)| / |c(0)|")
    axs[iw].set_title(wave == "sound" ? "(a) sound, kh = 0.67" : "(b) shear, kh = 0.67")
    axs[iw].legend(; fontsize=8)
end
fig.tight_layout()
fig.savefig(figpath("eres_waves_raw.png"))
println("figures in ", figpath(""))
