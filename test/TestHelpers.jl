using Test

const COLOR_GREEN = "\x1b[32m"
const COLOR_RED = "\x1b[31m"
const COLOR_RESET = "\x1b[0m"

function _print_dict(name, keys, test_func)
    println("$(name) = Dict(")
    for key in keys
        println("\t$(key) => $(test_func(key)),")
    end
    println(")")

    return nothing
end

# The comparison is done by a function that is compiled once, instead of by a loop that is
# inlined (and lowered and compiled) at every call site of `@expected`. The arguments are
# not specialized on, since the functions that they call are compiled on their own anyway.
@noinline function _check_expected(
    @nospecialize(expected_dict), @nospecialize(test_func), @nospecialize(match_op)
)
    all_passed = true
    for k in keys(expected_dict)
        val = test_func(k)
        exp_val = expected_dict[k]
        if !match_op(val, exp_val)
            println(
                stderr,
                "Error on key: ",
                "$(COLOR_RED)$(k)$(COLOR_RESET).\n",
                "Expected: ",
                "$(COLOR_GREEN)$(exp_val)$(COLOR_RESET)\n",
                "Obtained: ",
                "$(COLOR_RED)$(val)$(COLOR_RESET)",
            )
            all_passed = false
        end
    end

    return all_passed
end

macro expected(expected_dict, test_func, match_op=isequal)
    return esc(:(_check_expected($expected_dict, $test_func, $match_op)))
end

export expected
