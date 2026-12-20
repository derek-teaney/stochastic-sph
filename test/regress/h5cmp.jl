# h5cmp.jl a.h5 b.h5: every dataset bit-identical (attributes and metadata strings ignored);
# H5CMP_COMMON=1: only the datasets in both
using HDF5
function walk(g, p="", out=Dict{String,Any}())
    for k in keys(g)
        o = g[k]
        q = p * "/" * k
        if o isa HDF5.Group
            walk(o, q, out)
        else
            out[q] = read(o)
        end
    end
    out
end
a = h5open(walk, ARGS[1])
b = h5open(walk, ARGS[2])
skip(k) = occursin(r"wall|commit|date|host|meta"i, k)
# The statistics of the Hastings log ratios (hast_lq_*) are sums accumulated with atomic adds
# by the threads of the stochastic step: their order, hence their last bits, change from run
# to run with identical code.
#
# Not compared (reported).
nondet(k) = startswith(k, "/hast_lq_")
# H5CMP_COMMON=1: compare only the datasets in both files, and list the others (the records that
# are on by default since 2026-12-19 exist only on one side against an older reference)
common = get(ENV, "H5CMP_COMMON", "0") == "1"
only = sort(collect(symdiff(keys(a), keys(b))))
keyset = common ? intersect(keys(a), keys(b)) : union(keys(a), keys(b))
bad = [k
       for k in keyset
       if !skip(k) && !nondet(k) &&
              (!haskey(a, k) || !haskey(b, k) || !isequal(a[k], b[k]))]
nd = sort([k
           for k in union(keys(a), keys(b))
           if nondet(k) && !(haskey(a, k) && haskey(b, k) && isequal(a[k], b[k]))])
println(length(keys(a)), " datasets; ",
        isempty(bad) ? "IDENTICAL" : "DIFFER: " * join(bad, ", "),
        isempty(nd) ? "" :
        "  (thread-order sums, not compared, differ: " * join(nd, ", ") * ")")
common && !isempty(only) && println("  in one file only (not compared): ", join(only, ", "))
isempty(bad) || exit(1)
