using Test

@testset "index_to_point" begin
    # 1D case
    @test isapprox(index_to_point((1,)), 0.0)
    @test isapprox(index_to_point((2,)), 1.0)
    # 2D case
    @test isapprox(index_to_point((1, 1)), 0.0)
    @test isapprox(index_to_point((2, 2)), 1.0)
    # 3D case
    @test isapprox(index_to_point((1, 1, 1)), 0.0)
    @test isapprox(index_to_point((2, 2, 2)), 1.0)
end

@testset "tuple_to_index" begin
    # 1D case
    @test tuple_to_index((1,)) == 1
    @test tuple_to_index((2,)) == 2
    # 2D case
    @test tuple_to_index((1, 1)) == 1
    @test tuple_to_index((1, 2)) == 2
    @test tuple_to_index((2, 1)) == 3
    @test tuple_to_index((2, 2)) == 4
    # 3D case
    @test tuple_to_index((1, 1, 1)) == 1
    @test tuple_to_index((1, 1, 2)) == 2
    @test tuple_to_index((1, 2, 1)) == 3
    @test tuple_to_index((2, 1, 1)) == 5
    @test tuple_to_index((2, 2, 2)) == 8
end
@testset "function_to_tensor" begin
    # 1D: f(x) = x
    f1(x) = x
    tensor1 = function_to_tensor(f1, 1; a = 0.0, b = 1.0)
    @test size(tensor1) == (2,)
    @test isapprox(tensor1[1], 0.0)
    @test isapprox(tensor1[2], 1.0)

    # 2D: f(x) = x
    f2(x) = x
    tensor2 = function_to_tensor(f2, 2; a = 0.0, b = 1.0)
    @test size(tensor2) == (2, 2)
    @test isapprox(tensor2[1, 1], 0.0)
    @test isapprox(tensor2[2, 2], 1.0)

    # 2D: f(x) = x^2
    f3(x) = x^2
    tensor3 = function_to_tensor(f3, 2; a = 0.0, b = 1.0)
    @test isapprox(tensor3[1, 1], 0.0)
    @test isapprox(tensor3[2, 2], 1.0)
end

@testset "function_to_qtt on a general interval" begin
    d, a, b = 6, 2.0, 5.0
    x = range(a, b; length = 2^d)
    @test qtt_to_vector(function_to_qtt(identity, d; a, b)) ≈ x
    @test qtt_to_vector(function_to_qtt(t -> sin(3t), d; a, b)) ≈ sin.(3 .* x)
    @test qtt_to_vector(function_to_qtt(t -> t^2 - 1, d; a, b)) ≈
        qtt_to_vector(qtt_polynomial([-1.0, 0.0, 1.0], d; a, b))
    @test index_to_point((2, 2); L = 3.0) ≈ 3.0
    # bits (2, 1) are j = 2 of 0:3, the point -1 + 2·(2/3)
    @test function_to_tensor(identity, 2; a = -1.0, b = 1.0)[2, 1] ≈ 1 / 3
end

@testset "qtt_trapezoidal_weights is the trapezoidal rule" begin
    for (d, a, b) in ((1, 0.0, 1.0), (6, 0.0, 1.0), (8, -1.0, 2.0))
        N = 2^d
        h = (b - a) / (N - 1)
        w = qtt_trapezoidal_weights(d; a, b)
        weights = qtt_to_vector(w)
        @test weights ≈ h .* [i == 1 || i == N ? 0.5 : 1.0 for i in 1:N]
        # exact for constants and linear functions
        @test sum(weights) ≈ b - a
        @test dot(weights, range(a, b; length = N)) ≈ (b^2 - a^2) / 2
        @test dot(w, qtt_polynomial([0.0, 1.0], d; a, b)) ≈ (b^2 - a^2) / 2
    end
end

@testset "single-site (d = 1) QTT constructors" begin
    # One site holds the two grid points a and b.
    a, b = 0.2, 0.7
    x = [a, b]
    @test qtt_to_vector(qtt_sin(1; a, b, λ = 1.3)) ≈ sin.(1.3π .* x)
    @test qtt_to_vector(qtt_cos(1; a, b, λ = 1.3)) ≈ cos.(1.3π .* x)
    @test qtt_to_vector(qtt_exp(1; a, b, α = 2.0, β = 0.5)) ≈ exp.(2.0 .* x .+ 0.5)
    @test qtt_to_vector(qtt_polynomial([1.0, -2.0, 3.0], 1; a, b)) ≈ [1 - 2t + 3t^2 for t in x]
    @test qtt_to_vector(qtt_chebyshev(3, 1)) ≈ [1.0, -1.0]       # T₃ at the Lobatto nodes x = 1, 0
    @test qtto_to_matrix(toeplitz_to_qtto(2.0, 3.0, 5.0, 1)) ≈ [2.0 3.0; 5.0 2.0]
    @test qtto_to_matrix(shift(1)) ≈ [0.0 1.0; 0.0 0.0]
    @test eltype(shift(1)) == eltype(shift(2)) == Float64
    @test qtto_to_matrix(∇(1)) ≈ [1.0 0.0; -1.0 1.0]
    @test qtto_to_matrix(fourier_qtto(1)) ≈ [1 1; 1 -1] ./ sqrt(2)
    @test qtto_to_matrix(fourier_qtto(1; sign = 1.0, normalize = false)) ≈ [1 1; 1 -1]
    # The single-site results agree with restricting the d = 2 constructions.
    @test qtt_to_vector(qtt_sin(2; a, b = a + 3 * (b - a), λ = 1.3))[1:2] ≈ qtt_to_vector(qtt_sin(1; a, b, λ = 1.3))
end

@testset "tensor_to_grid" begin
    # 1D
    tensor1 = [10.0, 20.0]
    grid1 = tensor_to_grid(tensor1)
    @test grid1 == [10.0, 20.0]

    # 2D
    tensor2 = [1.0 2.0; 3.0 4.0]
    grid2 = tensor_to_grid(tensor2)
    # tuple_to_index((1,1))=1, (1,2)=2, (2,1)=3, (2,2)=4
    @test grid2 == [1.0, 2.0, 3.0, 4.0]

    tensor3 = reshape(1:8, 2, 2, 2)
    grid3 = tensor_to_grid(tensor3)
    # Build expected output using tuple_to_index
    expected3 = zeros(8)
    for t in CartesianIndices(tensor3)
        expected3[tuple_to_index(Tuple(t))] = tensor3[t]
    end
    @test grid3 == expected3
end


@testset "qtt_polynomial" begin
    coef = [0.0, 1.0]  # p(x) = x
    d = 3
    tt = qtt_polynomial(coef, d; a = 0.0, b = 1.0)
    # Check types and shapes
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 2)
    @test size(tt.cores[d]) == (2, 2, 1)
    # Check that the first core is filled as expected for x=0 and x=1
    @test isapprox((tt.cores[1])[1, 1, 2], 1.0)  # not 0.0
    @test isapprox(tt.cores[1][2, 1, 2], 1.0)  # φ(1,1) for x^1
end

@testset "qtt_cos" begin
    d = 3
    λ = 1.0
    a = 0.0
    b = 1.0
    tt = qtt_cos(d; a = a, b = b, λ = λ)
    # Check structure
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 2)
    @test size(tt.cores[d]) == (2, 2, 1)
    # Check first core values at x=a
    t₁ = a
    @test isapprox(tt.cores[1][1, 1, 1], cos(λ * π * t₁))
    @test isapprox(tt.cores[1][1, 1, 2], -sin(λ * π * t₁))
end

@testset "qtt_sin" begin
    d = 3
    λ = 1.0
    a = 0.0
    b = 1.0
    tt = qtt_sin(d; a = a, b = b, λ = λ)
    # Check structure
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 2)
    @test size(tt.cores[d]) == (2, 2, 1)
    # Check first core values at x=a
    t₁ = a
    @test isapprox(tt.cores[1][1, 1, 1], sin(λ * π * t₁))
    @test isapprox(tt.cores[1][1, 1, 2], cos(λ * π * t₁))
end

@testset "qtt_exp" begin
    d = 3
    α = 2.0
    β = 0.5
    a = 0.0
    b = 1.0
    tt = qtt_exp(d; a = a, b = b, α = α, β = β)
    # Check structure
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 1)
    @test size(tt.cores[d]) == (2, 1, 1)
    # Check first core values
    h = (b - a) / (2^d - 1)
    t₁ = a
    @test isapprox(tt.cores[1][1, 1, 1], exp(α * t₁ + β))
    t₁ = a + h * 2^(d - 1)
    @test isapprox(tt.cores[1][2, 1, 1], exp(α * t₁ + β))
end

@testset "qtt_chebyshev" begin
    # Basic test for n=0 (should correspond to T₀(x)=1)
    d = 3
    n = 0
    tt = qtt_chebyshev(n, d)
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 2)
    @test size(tt.cores[d]) == (2, 2, 1)

    # Check that the first core is filled as expected for n=0
    N = 2^d
    x_nodes, _ = gauss_chebyshev_lobatto(N; shifted = true)
    θ = acos.(clamp.(2 .* x_nodes .- 1, -1.0, 1.0))
    # For n=0, cos(0*θ)=1, sin(0*θ)=0
    @test isapprox(tt.cores[1][1, 1, 1], 1.0)
    @test isapprox(tt.cores[1][1, 1, 2], 0.0)
    @test isapprox(tt.cores[1][2, 1, 1], 1.0)
    @test isapprox(tt.cores[1][2, 1, 2], 0.0)

    # Test for n=1 (should correspond to T₁(x)=x)
    n = 1
    tt1 = qtt_chebyshev(n, d)
    # Check first core values
    @test isapprox(tt1.cores[1][1, 1, 1], cos(n * θ[1]))
    @test isapprox(tt1.cores[1][1, 1, 2], -sin(n * θ[1]))
    @test isapprox(tt1.cores[1][2, 1, 1], cos(n * θ[2^(d - 1) + 1]))
    @test isapprox(tt1.cores[1][2, 1, 2], -sin(n * θ[2^(d - 1) + 1]))

    # Check last core values
    @test isapprox(tt1.cores[d][2, 1, 1], cos(n * θ[2]))
    @test isapprox(tt1.cores[d][2, 2, 1], sin(n * θ[2]))

    # Check that the identity block is set in intermediate d
    for k in 2:(d - 1)
        @test tt1.cores[k][1, 1, 1] ≈ 1.0
        @test tt1.cores[k][1, 2, 2] ≈ 1.0
        @test tt1.cores[k][1, 1, 2] ≈ 0.0
        @test tt1.cores[k][1, 2, 1] ≈ 0.0
    end
end

@testset "qtt_chebyshev end-to-end" begin
    for d in 2:5
        N = 2^d
        x_nodes, _ = gauss_chebyshev_lobatto(N; shifted = true)
        θ = acos.(clamp.(2 .* x_nodes .- 1, -1.0, 1.0))  # θ[j+1] = π·j/(N-1)

        for n in [0, 1, 2, 3, N ÷ 2, N - 1]
            v = qtt_to_vector(qtt_chebyshev(n, d))
            expected = cos.(n .* θ)  # T_n(cos(θ_j)) = cos(n·θ_j)
            @test v ≈ expected atol = 1.0e-12
        end
    end
end

@testset "qtt_chebyshev on fine grids" begin
    # d = 50 is only feasible if the nodes are never enumerated.
    for d in (20, 50), n in (1, 3, 50)
        tt = qtt_chebyshev(n, d)
        @test maximum(tt.ranks) ≤ 2
        for j in (0, 1, 2, 2^(d - 1), 2^d ÷ 3, 2^d - 2, 2^d - 1)
            bits = reverse(digits(j, base = 2, pad = d))
            value = only(prod(tt.cores[k][bits[k] + 1, :, :] for k in 1:d))
            @test value ≈ Float64(cospi(big(n) * j / (big(2)^d - 1))) atol = 1.0e-12
        end
    end
end

@testset "function_to_qtt" begin
    # Test for f(x) = sin(x)
    d = 3
    a = 0.0
    b = 1.0
    f(x) = sin(π * x)
    g(x) = cos(π * x)
    Q(x) = exp(x)
    tt = function_to_qtt(f, d; a = a, b = b)
    tt2 = function_to_qtt(g, d, a = a, b = b)
    tt3 = function_to_qtt(Q, d; a = a, b = b)
    # Check structure
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test size(tt.cores[1]) == (2, 1, 2)
    @test size(tt.cores[d]) == (2, 2, 1)

    A = qtt_sin(d; a = a, b = b)
    @test qtt_to_function(tt) ≈ qtt_to_function(A)
    @test qtt_to_function(tt2) ≈ qtt_to_function(qtt_cos(d; a = a, b = b))
    @test qtt_to_function(tt3) ≈ qtt_to_function(qtt_exp(d; a = a, b = b, α = 1.0, β = 0.0))
end

@testset "to_qtt and to_ttv" begin
    @testset "single-core big-endian split and merge" begin
        values = Float64.(1:6)
        tt = TTVector{Float64, 1}([reshape(values, 6, 1, 1)], (6,), [1, 1])

        qtt = to_qtt(tt, [[2, 3]])
        @test nsites(qtt) == 2
        @test qtt.dims == (2, 3)
        @test tt_to_tensor(qtt) ≈ [1.0 2.0 3.0; 4.0 5.0 6.0] atol = 1.0e-12

        merged = to_ttv(qtt, [2])
        @test nsites(merged) == 1
        @test merged.dims == (6,)
        @test vec(tt_to_tensor(merged)) ≈ values atol = 1.0e-12
    end

    @testset "round-trip preserves multi-core dense tensor" begin
        tensor = reshape(Float64.(1:24), 4, 6)
        tt = tt_decomp(tensor)

        qtt = to_qtt(tt, [[2, 2], [2, 3]])
        @test nsites(qtt) == 4
        @test qtt.dims == (2, 2, 2, 3)

        merged = to_ttv(qtt, [2, 2])
        @test nsites(merged) == 2
        @test merged.dims == (4, 6)
        @test tt_to_tensor(merged) ≈ tensor atol = 1.0e-11
    end

    @testset "to_ttv uses the earlier core as the coarser index" begin
        tensor = reshape(Float64.(1:16), 2, 2, 2, 2)
        qtt = tt_decomp(tensor)

        merged = to_ttv(qtt, [2, 2])
        expected = zeros(Float64, 4, 4)
        for i1 in 1:2, i2 in 1:2, i3 in 1:2, i4 in 1:2
            expected[(i1 - 1) * 2 + i2, (i3 - 1) * 2 + i4] = tensor[i1, i2, i3, i4]
        end

        @test tt_to_tensor(merged) ≈ expected atol = 1.0e-12
    end

    @testset "threshold truncates small relative singular values" begin
        values = [1.0, 0.0, 0.0, 1.0e-3]
        tt = TTVector{Float64, 1}([reshape(values, 4, 1, 1)], (4,), [1, 1])

        exact = to_qtt(tt, [[2, 2]])
        truncated = to_qtt(tt, [[2, 2]]; threshold = 1.0e-2)

        @test exact.ranks == [1, 2, 1]
        @test truncated.ranks == [1, 1, 1]
        @test vec(tt_to_tensor(to_ttv(exact, [2]))) ≈ values atol = 1.0e-12
        @test vec(tt_to_tensor(to_ttv(truncated, [2]))) ≈ [1.0, 0.0, 0.0, 0.0] atol = 1.0e-12
    end

    @testset "invalid split and merge metadata throws" begin
        tt = TTVector{Float64, 1}([reshape(Float64.(1:4), 4, 1, 1)], (4,), [1, 1])

        @test_throws AssertionError to_qtt(tt, [[2, 2], [2]])
        @test_throws AssertionError to_qtt(tt, [[2, 3]])

        qtt = to_qtt(tt, [[2, 2]])
        @test_throws AssertionError to_ttv(qtt, [1])
        @test_throws AssertionError to_ttv(qtt, [1, 2])
    end
end

@testset "qtt_basis_vector" begin
    d = 3
    # Test for position 1 (should be [1,0,0,0,0,0,0,0])
    tt = qtt_basis_vector(d, 1)
    # Convert to full vector using qtt_to_function if available, else reconstruct manually
    if @isdefined(qtt_to_function)
        v = qtt_to_function(tt)
        expected = zeros(2^d)
        expected[1] = 1.0
        @test v ≈ expected
    end
    # Test for position 5 (should be [0,0,0,0,1,0,0,0])
    tt5 = qtt_basis_vector(d, 5)
    if @isdefined(qtt_to_function)
        v5 = qtt_to_function(tt5)
        expected5 = zeros(2^d)
        expected5[5] = 1.0
        @test v5 ≈ expected5
    end
    # Test for custom value
    tt3 = qtt_basis_vector(d, 3, 7.5)
    if @isdefined(qtt_to_function)
        v3 = qtt_to_function(tt3)
        expected3 = zeros(2^d)
        expected3[3] = 7.5
        @test v3 ≈ expected3
    end
    # Check that only one entry in each core is nonzero per position
    for pos in 1:(2^d)
        tt = qtt_basis_vector(d, pos)
        for k in 1:d
            nonzeros = count(!iszero, tt.cores[k][:, 1, 1])
            @test nonzeros == 1
        end
    end
end

@testset "qtt_trapezoidal_weights" begin
    d = 8
    a = 0.0
    b = 1.0
    tt = qtt_trapezoidal_weights(d; a = a, b = b)
    # Check structure
    @test hasproperty(tt, :cores)
    @test length(tt.cores) == d
    @test maximum(tt.ranks) ≤ 3
    A = qtt_sin(d, λ = 3.0)
    w = qtt_trapezoidal_weights(d)
    I1 = TensorTrainNumerics.dot(w, A)
    @test isapprox(I1, 2 / (3 * π), atol = 1.0e-4)

    B = qtt_cos(d)
    w2 = qtt_trapezoidal_weights(d)
    I2 = TensorTrainNumerics.dot(w2, B)
    @test isapprox(I2, 0.0, atol = 1.0e-4)

end

@testset "function_to_qtt" begin
    d = 8
    a = 0.0
    b = 1.0
    f(x) = sin(π * x)
    g(x) = cos(π * x)
    Q(x) = exp(x)
    tt = function_to_qtt(f, d; a = a, b = b)
    tt2 = function_to_qtt(g, d, a = a, b = b)
    tt3 = function_to_qtt(Q, d; a = a, b = b)
    @test qtt_to_function(tt) ≈ qtt_to_vector(tt)
    @test qtt_to_function(tt2) ≈ qtt_to_vector(tt2)
    @test qtt_to_function(tt3) ≈ qtt_to_vector(tt3)

    dims = (2, 2, 2, 2, 2, 2)
    A = rand_tt(dims, 5; normalize = true)
    @test qtt_to_function(A) ≈ qtt_to_vector(A)

end
