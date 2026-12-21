module FormOperatorTests

using Test

@testset "Pullback" verbose = true begin
    include("Pullback.jl")
end
@testset "Algebraic" verbose = true begin
    include("Algebraic.jl")
end
@testset "Codifferential" verbose = true begin
    include("CodifferentialTests.jl")
end
@testset "Hodge" verbose = true begin
    include("HodgeTests.jl")
end
@testset "PartialDerivative" verbose = true begin
    include("PartialDerivativeTests.jl")
end
@testset "Wedge" verbose = true begin
    include("WedgeTests.jl")
end
@testset "ExteriorDerivative" verbose = true begin
    include("ExteriorDerivativeTests.jl")
end
@testset "Integral" verbose = true begin
    include("IntegralTests.jl")
end
@testset "Jump" verbose = true begin
    include("JumpTests.jl")
end
@testset "PatchTrace" verbose = true begin
    include("PatchTraceTests.jl")
end

end
