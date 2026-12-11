using Test

const COLOR_GREEN = "\x1b[32m"
const COLOR_RED = "\x1b[31m"
const COLOR_RESET = "\x1b[0m"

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

export expected
