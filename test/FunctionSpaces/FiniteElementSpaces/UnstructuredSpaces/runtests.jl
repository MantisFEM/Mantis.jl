module UnstructuredSpacesTests

using Test

@testset "GTBSplines" begin
    include("GTBSplinesTests.jl")
end
@testset "C0Space" begin
    include("C0spaceTests.jl")
end
@testset "Polarsplines" begin
    include("PolarSplineTests.jl")
end

end
