module GeometryTests

using Test

@testset "CartesianGeometry" begin
    include("CartesianGeometryTests.jl")
end
@testset "MappedGeometry" begin
    include("MappedGeometryTests.jl")
end
@testset "TensorProductGeometry" begin
    include("TensorProductGeometryTests.jl")
end
@testset "FEGeometry" begin
    # nitpick: the file is still called `DiscreteGeometryTests.jl`, but it tests
    # `FEGeometry`.
    include("DiscreteGeometryTests.jl")
end
@testset "UnstructuredGeometry" begin
    include("UnstructuredGeometryTests.jl")
end
@testset "SkeletonGeometry" begin
    include("SkeletonGeometryTests.jl")
end
@testset "Metric" begin
    include("MetricTests.jl")
end
@testset "ErrorBehaviour" begin
    include("GeometryErrorsTests.jl")
end
@testset "Hierarchical" verbose = true begin
    include("Hierarchical/runtests.jl")
end

end
