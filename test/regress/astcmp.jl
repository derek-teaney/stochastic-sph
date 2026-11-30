# astcmp.jl <ref> [files...]: the code of each file is unchanged against git <ref> — the parsed expressions, line numbers removed,
# are equal (comments are not in them).  The gate of a stage that changes only comments (docs/focus_plan.tex, Q13).  Without files:
# every .jl file changed since <ref> (git diff --name-only).
strip_lines(x) = x
strip_lines(x::LineNumberNode) = nothing
function strip_lines(x::Expr)
    args = [strip_lines(a) for a in x.args if !(a isa LineNumberNode)]
    return Expr(x.head, args...)
end
# Two rewrites of the formatter that leave the code the same (docs/module_plan.tex, "Formatting and readability"):
#
# statements joined with ; at top level parse as one nested :toplevel; split onto lines they parse as
# separate statements.  Nested :toplevel blocks are flattened.
flat(x) = x
function flat(x::Expr)
    args = Any[]
    for a in x.args
        a = flat(a)
        if x.head === :toplevel && a isa Expr && a.head === :toplevel
            append!(args, a.args)
        else
            push!(args, a)
        end
    end
    return Expr(x.head, args...)
end
#
# the keyword arguments of a call, f(x, k = v) or f(x; k = v): the same call.  Not in a signature,
# where f(x, k = v) is an optional positional argument and f(x; k = v) a keyword.
kwnorm(x, sig = false) = x
function kwnorm(x::Expr, sig = false)
    if x.head === :call && !sig
        pos = Any[]
        kws = Any[]
        for a in x.args
            if a isa Expr && a.head === :parameters
                append!(kws, a.args)
            elseif a isa Expr && a.head === :kw
                push!(kws, a)
            else
                push!(pos, a)
            end
        end
        args = Any[kwnorm(a) for a in pos]
        if !isempty(kws)
            push!(args, Expr(:parameters, [kwnorm(k) for k in kws]...))
        end
        return Expr(:call, args...)
    end
    isdef = x.head in (:function, :(=), :macro)
    args = Any[]
    for (i, a) in enumerate(x.args)
        insig = (isdef && i == 1) || (sig && x.head in (:where, :(::)))
        push!(args, kwnorm(a, insig))
    end
    return Expr(x.head, args...)
end
parsed(code) = kwnorm(flat(strip_lines(Meta.parseall(code))))

ref = ARGS[1]
files = length(ARGS) > 1 ? ARGS[2:end] :
        filter(f -> endswith(f, ".jl") && isfile(f),
               split(readchomp(`git diff --name-only $ref`), '\n'))
bad = String[]
for f in files
    old = try
        read(`git show $ref:$f`, String)
    catch
        println("new file (not compared): $f")
        continue
    end
    a = parsed(old)
    b = parsed(read(f, String))
    same = a == b
    println(same ? "  same code  " : "  CHANGED    ", f)
    same || push!(bad, f)
end
isempty(bad) ? println("astcmp: the code is unchanged in $(length(files)) files") :
(println("astcmp: code changed in ", join(bad, ", ")); exit(1))
