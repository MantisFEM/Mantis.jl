module TopologyTests

using Test

@testset "Patches" begin
    include("PatchesTests.jl")
end
@testset "MeshTopology" begin
    include("MeshTopologyTests.jl")
end
@testset "SkeletonTopology" begin
    include("SkeletonTopologyTests.jl")
end

end
