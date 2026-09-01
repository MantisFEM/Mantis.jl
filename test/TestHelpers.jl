using Test

const COLOR_GREEN = "\x1b[32m"
const COLOR_RED = "\x1b[31m"
const COLOR_RESET = "\x1b[0m"

# Useful to generate dictionaries for `@expected`
function _print_dict(name, keys, test_func)
    println("$(name) = Dict(")
    for key in keys
        println("\t$(key) => $(test_func(key)),")
    end
    println(")")

    return nothing
end

# Turns macro arguments into a call to `func`, treating `name=value` arguments as keywords.
function _forward_call(func, args)
    is_kw(a) = Meta.isexpr(a, :(=))
    pos = [esc(a) for a in args if !is_kw(a)]
    kws = [Expr(:kw, a.args[1], esc(a.args[2])) for a in args if is_kw(a)]

    return Expr(:call, func, Expr(:parameters, kws...), pos...)
end

"""
    @expected expected_dict test_func [op=isequal]

Check `op(test_func(k), expected_dict[k])` for every key `k` of `expected_dict`.

Every failing key is reported to `stderr`, and the result is `true` only if all keys pass.

# Examples
```julia-repl
julia> vals = Dict(i => i for i in 1:3);

julia> @expected vals i -> sqrt(i^2)
true

julia> @expected vals i -> i^2
Error on key 3.
Expected: 3
Obtained: 9
Error on key 2.
Expected: 2
Obtained: 4
false
```
"""
macro expected(args...)
    return _forward_call(_expected, args)
end

function _expected(expected_dict, test_func; op=isequal)
    all_passed = true
    for k in keys(expected_dict)
        val = test_func(k)
        exp_val = expected_dict[k]
        if !op(val, exp_val)
            println(
                stderr,
                "$(COLOR_RED)Error on key $(k)$(COLOR_RESET).\n",
                "Expected: ",
                "$(COLOR_GREEN)$(exp_val)$(COLOR_RESET)\n",
                "Obtained: ",
                "$(COLOR_RED)$(val)$(COLOR_RESET)",
            )
            # NOTE: We purposefully do not break the loop here to know all the failing keys.
            all_passed = false
        end
    end

    return all_passed
end

"""
    @compare iter f1 f2 [f3 ...] [op=isequal]

Check `op(f1(i), fk(i))` for every `i` in `iter` and every `k ≥ 2`.

Every failing index is reported to `stderr`, and the result is `true` only if all indices
pass.

# Examples
```julia-repl
julia> @compare 1:3 (i -> i) (i -> sqrt(i^2))
true

julia> @compare 1:3 (i -> i) (i -> i^2) (i -> Int(2*i/2))
Error on index 2.
  f1: 2
  f2: 4
  f3: 2
Error on index 3.
  f1: 3
  f2: 9
  f3: 3
false
```
"""
macro compare(args...)
    return _forward_call(_compare, args)
end

function _compare(iter, fs...; op=isequal)
    length(fs) >= 2 || throw(ArgumentError("@compare needs at least two functions"))
    all_passed = true
    for i in iter
        vals = map(f -> f(i), fs)
        # f1 is the reference, so it always counts as matching.
        matches = (true, map(v -> op(vals[1], v), Base.tail(vals))...)
        if !all(matches)
            println(stderr, "$(COLOR_RED)Error on index $(i)$(COLOR_RESET).")
            for (j, (v, match)) in enumerate(zip(vals, matches))
                color = match ? COLOR_GREEN : COLOR_RED
                println(stderr, "  f$(j): $(color)$(v)$(COLOR_RESET)")
            end

            # NOTE: We purposefully do not break the loop here to know all the failing
            # indices.
            all_passed = false
        end
    end

    return all_passed
end

export expected, compare
