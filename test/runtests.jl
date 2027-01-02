using Test
using TensorTrainNumerics

include("Aqua.jl")
# JET loads as an empty stub on Julia versions it does not support, such as prereleases.
if isempty(VERSION.prerelease)
    include("JET.jl")
else
    @info "Skipping JET tests on prerelease Julia $VERSION"
end
include("test_tt_operators.jl")
include("test_interpolations.jl")
include("test_tt_tools.jl")
include("test_tt_operations.jl")
include("test_als.jl")
include("test_mals.jl")
include("test_amen.jl")
include("test_dmrg.jl")
include("test_non_linear_solver.jl")
include("test_qtt_tools.jl")
include("test_qtt_multidim.jl")
include("test_solver_api.jl")
include("test_euler.jl")
include("test_vectorinterface.jl")
include("test_manopt.jl")
include("test_tt_transformations.jl")
include("test_tdvp.jl")
include("test_tt_cross_interpolation.jl")
include("test_ad.jl")
