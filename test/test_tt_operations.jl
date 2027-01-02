using Test
using Random
using LinearAlgebra

@testset "tt_to_diag_tto for TTVector" begin
    # Test 1: tt_to_diag_tto on a simple 2D TTVector (all ranks 1, should match diag of full vector)
    dims = (3, 2)
    rks = [1, 1, 1]
    # Construct a TTVector with explicit values
    core1 = reshape([1.0, 2.0, 3.0], 3, 1, 1)
    core2 = reshape([4.0, 5.0], 2, 1, 1)
    x = TTVector{Float64, 2}([core1, core2], dims, rks)
    # Full vector
    full_x = vec([core1[i, 1, 1] * core2[j, 1, 1] for i in 1:3, j in 1:2])
    # Diagonal TT-matrix
    Xdiag = tt_to_diag_tto(x)
    # Reconstruct full matrix from TTOperator
    # For all (i1,i2), (j1,j2): sum over ranks (but all ranks are 1)
    mat = zeros(Float64, 6, 6)
    for i1 in 1:3, i2 in 1:2, j1 in 1:3, j2 in 1:2
        v = Xdiag.cores[1][i1, j1, 1, 1] * Xdiag.cores[2][i2, j2, 1, 1]
        mat[(i1 - 1) * 2 + i2, (j1 - 1) * 2 + j2] = v
    end
    # Should be diagonal with full_x on the diagonal
    @test all(mat[i, j] == 0.0 for i in 1:6, j in 1:6 if i != j)

    # Test 2: tt_to_diag_tto preserves dimensions and ranks
    dims3 = (2, 2, 2)
    rks3 = [1, 2, 2, 1]
    x3 = rand_tt(dims3, rks3)
    X3diag = tt_to_diag_tto(x3)
    @test X3diag.row_dims == x3.dims
    @test X3diag.ranks == x3.ranks
    @test length(X3diag.cores) == 3
    @test all(size(core, 1) == size(core, 2) == d for (core, d) in zip(X3diag.cores, x3.dims))
    @test all(size(core, 3) == r for (core, r) in zip(X3diag.cores, x3.ranks[1:(end - 1)]))
    @test all(size(core, 4) == r for (core, r) in zip(X3diag.cores, x3.ranks[2:end]))

end


@testset "Hadamard product and function reconstruction tests" begin
    d = 8
    x_points = LinRange(0, 1, 2^d)

    # Define tensor train vectors
    A1 = qtt_exp(d)
    A2 = qtt_sin(d, λ = π)
    A3 = qtt_cos(d, λ = π)
    A4 = qtt_polynomial([0.0, 2.0, 3.0, -8.0, -5.0], d; a = 0.0, b = 1.0)

    # Test 1: cos(π^2 * x) * sin(π^2 * x)
    expected1 = cos.(π^2 * x_points) .* sin.(π^2 * x_points)
    result1 = qtt_to_function(A2 ⊕ A3)
    @test isapprox(result1, expected1; atol = 1.0e-12)

    # Test 2: exp(x) * sin(π^2 * x)
    expected2 = exp.(x_points) .* sin.(π^2 * x_points)
    result2 = qtt_to_function(A1 ⊕ A2)
    @test isapprox(result2, expected2; atol = 1.0e-12)

    # Test 3: Polynomial values * sin(π^2 * x)
    values_polynom(x) = 2 * x + 3 * x^2 - 8 * x^3 - 5 * x^4
    expected3 = values_polynom.(x_points) .* sin.(π^2 * x_points)
    result3 = qtt_to_function(A4 ⊕ A2)
    @test isapprox(result3, expected3; atol = 1.0e-12)

    # Test 4: Polynomial values * cos(π^2 * x)
    expected4 = values_polynom.(x_points) .* cos.(π^2 * x_points)
    result4 = qtt_to_function(A4 ⊕ A3)
    @test isapprox(result4, expected4; atol = 1.0e-12)
end


@testset "Hadamard TTM algorithm vs naive" begin
    d = 8
    x_points = LinRange(0, 1, 2^d)

    A1 = qtt_exp(d)
    A2 = qtt_sin(d, λ = π)
    A3 = qtt_cos(d, λ = π)
    A4 = qtt_polynomial([0.0, 2.0, 3.0, -8.0, -5.0], d; a = 0.0, b = 1.0)

    expected1 = cos.(π^2 * x_points) .* sin.(π^2 * x_points)
    @test isapprox(qtt_to_function(hadamard_ttm(A2, A3)), expected1; atol = 1.0e-10)

    expected2 = exp.(x_points) .* sin.(π^2 * x_points)
    @test isapprox(qtt_to_function(hadamard_ttm(A1, A2)), expected2; atol = 1.0e-10)

    values_polynom(x) = 2 * x + 3 * x^2 - 8 * x^3 - 5 * x^4
    expected3 = values_polynom.(x_points) .* sin.(π^2 * x_points)

    @test isapprox(qtt_to_function(hadamard_ttm(A4, A2)), expected3; atol = 1.0e-4)

    expected4 = values_polynom.(x_points) .* cos.(π^2 * x_points)
    @test isapprox(qtt_to_function(hadamard_ttm(A4, A3)), expected4; atol = 1.0e-4)

    @test euclidean_distance(hadamard_ttm(A2, A3), hadamard(A2, A3)) / norm(hadamard(A2, A3)) < 1.0e-5
    @test euclidean_distance(hadamard_ttm(A1, A2), hadamard(A1, A2)) / norm(hadamard(A1, A2)) < 1.0e-5
    @test euclidean_distance(hadamard_ttm(A4, A2), hadamard(A4, A2)) / norm(hadamard(A4, A2)) < 1.0e-5
    @test euclidean_distance(hadamard_ttm(A4, A3), hadamard(A4, A3)) / norm(hadamard(A4, A3)) < 1.0e-5

    ttm_loose = hadamard_ttm(A1, A2; trunc_tol = 1.0e-8)
    @test isapprox(qtt_to_function(ttm_loose), expected2; atol = 1.0e-3)
end

@testset "Hadamard TTM truncates each local spectrum with trunc_tol" begin
    spectrum = [1.0, 0.08, 0.08]
    x = tt_decomp(ones(3, 3))
    y = tt_decomp(Matrix(Diagonal(spectrum)))

    result = hadamard_ttm(x, y; trunc_tol = 0.12)   # tail norm 0.113 ≤ 0.12·‖s‖

    @test result.ranks == [1, 1, 1]
end

@testset "add!" begin
    x = rand_tt((2, 3), [1, 2, 1])
    y = rand_tt((2, 3), [1, 3, 1])
    expected_tensor = tt_to_tensor(x + y)
    add!(x, y)
    @test isapprox(tt_to_tensor(x), expected_tensor; atol = 1.0e-12)
    @test x.ranks == [1, 5, 1]
    @test x.orthogonality == [1, 2]
end

@testset "TTOperator callable" begin
    dims = (2, 3)
    A = rand_tto(dims, 2)
    v = rand_tt(dims, [1, 2, 1])
    @test isapprox(tt_to_tensor(A(v)), tt_to_tensor(A * v); atol = 1.0e-12)
    @test isapprox(tt_to_tensor(A(v, Val(false))), tt_to_tensor(A * v); atol = 1.0e-12)
    @test_throws MethodError A(v, Val(:x))
end

@testset "adjoint and the KrylovKit (x, Val) calling convention" begin
    dims = (2, 3, 2)
    A = TTOperator([randn(ComplexF64, n, n, r1, r2) for (n, r1, r2) in zip(dims, (1, 2, 2), (2, 2, 1))], dims, [1, 2, 2, 1])
    x = TTVector([randn(ComplexF64, n, r1, r2) for (n, r1, r2) in zip(dims, (1, 2, 2), (2, 2, 1))], dims, [1, 2, 2, 1])
    M = reshape(tto_to_tensor(A), prod(dims), :)
    v = vec(tt_to_tensor(x))
    @test reshape(tto_to_tensor(A'), prod(dims), :) ≈ M'
    @test tto_to_tensor((A')') ≈ tto_to_tensor(A)
    @test vec(tt_to_tensor(A(x, Val(false)))) ≈ M * v
    @test vec(tt_to_tensor(A(x, Val(true)))) ≈ M' * v
end

@testset "TTOperator * TTOperator" begin
    dims = (2, 3)
    A = rand_tto(dims, 2)
    B = rand_tto(dims, 2)
    C = A * B
    n = prod(dims)
    A_mat = reshape(tto_to_tensor(A), n, n)
    B_mat = reshape(tto_to_tensor(B), n, n)
    C_mat = reshape(tto_to_tensor(C), n, n)
    @test isapprox(C_mat, A_mat * B_mat; atol = 1.0e-12)
    @test C.row_dims == A.row_dims
    @test C.ranks == A.ranks .* B.ranks
end

@testset "Inner core product ⨝ (TTOperator)" begin
    Random.seed!(42)

    # d = 1: the inner core product reduces to a plain Kronecker product of the
    # two operator matrices (no bond structure to interleave).
    A1 = rand_tto((3,), 1)
    B1 = rand_tto((4,), 1)
    C1 = A1 ⨝ B1
    A1_mat = reshape(tto_to_tensor(A1), 3, 3)
    B1_mat = reshape(tto_to_tensor(B1), 4, 4)
    C1_mat = reshape(tto_to_tensor(C1), 12, 12)
    @test C1.row_dims == (12,)
    @test C1.ranks == [1, 1]
    @test isapprox(C1_mat, kron(A1_mat, B1_mat); atol = 1.0e-12)

    # Dimensions and ranks: physical dims multiply, ranks multiply elementwise.
    A = rand_tto((2, 2, 2), 2)
    B = rand_tto((2, 2, 2), 3)
    C = A ⨝ B
    @test nsites(C) == 3
    @test C.row_dims == (4, 4, 4)
    @test C.ranks == A.ranks .* B.ranks

    # Multi-site semantics: (A ⨝ B) interleaves the two operators site-by-site,
    # so every dense entry factorises into the matching entries of A and B.
    As = rand_tto((2, 3), 2)
    Bs = rand_tto((3, 2), 2)
    Cs = As ⨝ Bs
    TA = tto_to_tensor(As)            # (2,3,2,3)
    TB = tto_to_tensor(Bs)            # (3,2,3,2)
    TC = tto_to_tensor(Cs)            # (6,6,6,6)
    nB1, nB2 = 3, 2
    decode(c, nB) = (div(c - 1, nB) + 1, mod(c - 1, nB) + 1)   # (A-index, B-index)
    ok = true
    for σ1 in 1:6, σ2 in 1:6, τ1 in 1:6, τ2 in 1:6
        (iA1, iB1) = decode(σ1, nB1); (iA2, iB2) = decode(σ2, nB2)
        (jA1, jB1) = decode(τ1, nB1); (jA2, jB2) = decode(τ2, nB2)
        ref = TA[iA1, iA2, jA1, jA2] * TB[iB1, iB2, jB1, jB2]
        ok &= isapprox(TC[σ1, σ2, τ1, τ2], ref; atol = 1.0e-12)
    end
    @test ok
end

@testset "Outer core product ∙ (TTOperator)" begin
    dims = (2, 3, 2)
    A = rand_tto(dims, 2)
    B = rand_tto(dims, 2)
    # The outer core product is ordinary operator composition: A ∙ B == A * B.
    C_outer = A ∙ B
    C_mul = A * B
    n = prod(dims)
    @test C_outer.row_dims == C_mul.row_dims
    @test C_outer.ranks == C_mul.ranks
    @test isapprox(reshape(tto_to_tensor(C_outer), n, n), reshape(tto_to_tensor(C_mul), n, n); atol = 1.0e-12)
end

@testset "Core product identities (⨝ inner vs ∙ outer)" begin
    Random.seed!(7)
    # singular values of the dense operator — invariant under the interleaved-vs-
    # sequential bit reordering, so they make ⨝ and ⊗ directly comparable.
    svals(M) = sort(LinearAlgebra.svdvals(reshape(tto_to_tensor(M), prod(M.row_dims), prod(M.row_dims))))

    A = rand_tto((2, 2), 2)
    B = rand_tto((2, 2), 2)
    C = rand_tto((2, 2), 2)
    Id = id_tto(2)

    # ⨝ is the Kronecker PRODUCT: the same operator as the sequential ⊗/kron, only
    # the bit ordering differs, so the singular values coincide.
    @test maximum(abs, svals(A ⨝ B) - svals(A ⊗ B)) < 1.0e-10

    # The Kronecker SUM is (A⨝I)+(I⨝B), spectrally equal to the sequential
    # (A⊗I)+(I⊗B) — and a Kronecker product is NOT a Kronecker sum.
    @test maximum(abs, svals((A ⨝ Id) + (Id ⨝ B)) - svals((A ⊗ Id) + (Id ⊗ B))) < 1.0e-10
    @test maximum(abs, svals(A ⨝ B) - svals((A ⨝ Id) + (Id ⨝ B))) > 1.0e-3

    # ⨝ inherits associativity from the Kronecker product (exact, same ordering).
    n3 = prod((A ⨝ B ⨝ C).row_dims)
    @test isapprox(
        reshape(tto_to_tensor((A ⨝ B) ⨝ C), n3, n3),
        reshape(tto_to_tensor(A ⨝ (B ⨝ C)), n3, n3); atol = 1.0e-12
    )

    # ⨝ grows the physical space; ∙ (= operator composition) keeps it.
    @test (A ⨝ B).row_dims == (4, 4)
    @test (A ∙ B).row_dims == A.row_dims

    # ∙ is operator composition, so composing with the identity is a no-op.
    n = prod(A.row_dims)
    Adense = reshape(tto_to_tensor(A), n, n)
    @test isapprox(reshape(tto_to_tensor(A ∙ Id), n, n), Adense; atol = 1.0e-12)
    @test isapprox(reshape(tto_to_tensor(Id ∙ A), n, n), Adense; atol = 1.0e-12)
end

@testset "Array{TTVector} * Vector (linear combination)" begin
    dims = (2, 3)
    a = rand_tt(dims, [1, 2, 1])
    b = rand_tt(dims, [1, 3, 1])
    coeffs = [2.0, -1.5]
    result = [a, b] * coeffs
    expected = 2.0 * tt_to_tensor(a) + (-1.5) * tt_to_tensor(b)
    @test isapprox(tt_to_tensor(result), expected; atol = 1.0e-12)
end

@testset "TTVector / scalar" begin
    x = rand_tt((2, 3), [1, 2, 1])
    a = 3.0
    y = x / a
    @test isapprox(tt_to_tensor(y), tt_to_tensor(x) / a; atol = 1.0e-12)
end

@testset "unary minus" begin
    x = rand_tt((2, 3, 2), [1, 2, 2, 1])
    A = rand_tto((2, 3, 2), 2)
    @test tt_to_tensor(-x) ≈ -tt_to_tensor(x)
    @test tto_to_tensor(-A) ≈ -tto_to_tensor(A)
    @test tt_to_tensor(x + (-x)) ≈ zeros(2, 3, 2) atol = 1.0e-14
end

@testset "Scalar multiplication owns mutable TT storage" begin
    for α in (0.0, 2.0)
        x = rand_tt((2, 3), [1, 2, 1])
        y = α * x
        @test y.ranks !== x.ranks
        @test y.orthogonality !== x.orthogonality
        @test all(y.cores[i] !== x.cores[i] for i in eachindex(x.cores))

        A = rand_tto((2, 3), 2)
        B = α * A
        @test B.ranks !== A.ranks
        @test B.orthogonality !== A.orthogonality
        @test all(B.cores[i] !== A.cores[i] for i in eachindex(A.cores))
    end
end

@testset "outer_product" begin
    dims = (2, 3)
    x = rand_tt(dims, [1, 2, 1])
    y = rand_tt(dims, [1, 3, 1])
    M = outer_product(x, y)

    @test M.row_dims == dims
    @test M.ranks == x.ranks .* y.ranks

    # Full tensor: M[i1,i2, j1,j2] = x[i1,i2] * conj(y[j1,j2])
    Tx = tt_to_tensor(x)
    Ty = tt_to_tensor(y)
    TM = tto_to_tensor(M)
    for i1 in 1:dims[1], i2 in 1:dims[2], j1 in 1:dims[1], j2 in 1:dims[2]
        @test isapprox(TM[i1, i2, j1, j2], Tx[i1, i2] * conj(Ty[j1, j2]); atol = 1.0e-12)
    end

    # Key property: (x ⊗ y†) * z = ⟨y, z⟩ * x
    z = rand_tt(dims, [1, 2, 1])
    Mz = M * z
    @test isapprox(tt_to_tensor(Mz), TensorTrainNumerics.dot(y, z) * tt_to_tensor(x); atol = 1.0e-12)
end

@testset "kron for TTVector" begin
    a = rand_tt((2, 3), [1, 2, 1])
    b = rand_tt((4, 5), [1, 3, 1])
    c = kron(a, b)
    @test nsites(c) == nsites(a) + nsites(b)
    @test c.dims == (2, 3, 4, 5)
    @test c.ranks[1] == 1 && c.ranks[end] == 1
    Ta = tt_to_tensor(a)
    Tb = tt_to_tensor(b)
    Tc = tt_to_tensor(c)
    for i1 in 1:2, i2 in 1:3, j1 in 1:4, j2 in 1:5
        @test isapprox(Tc[i1, i2, j1, j2], Ta[i1, i2] * Tb[j1, j2]; atol = 1.0e-12)
    end
end

@testset "kron for TTOperator" begin
    A = rand_tto((2, 3), 2)
    B = rand_tto((4, 5), 2)
    C = kron(A, B)
    @test nsites(C) == nsites(A) + nsites(B)
    @test C.row_dims == (2, 3, 4, 5)
    @test C.ranks[1] == 1 && C.ranks[end] == 1

    # Property: kron(A, B) * kron(a, b) ≈ kron(A*a, B*b)
    a = rand_tt((2, 3), [1, 2, 1])
    b = rand_tt((4, 5), [1, 3, 1])
    lhs = tt_to_tensor(kron(A, B) * kron(a, b))
    rhs = tt_to_tensor(kron(A * a, B * b))
    @test isapprox(lhs, rhs; atol = 1.0e-12)
end

@testset "Norms" begin

    d = 8
    A1 = qtt_exp(d)
    A2 = qtt_sin(d, λ = π)
    A3 = qtt_cos(d, λ = π)
    A4 = qtt_polynomial([0.0, 2.0, 3.0, -8.0, -5.0], d; a = 0.0, b = 1.0)

    @test euclidean_distance(A1, A1) == 0.0
    @test euclidean_distance_normalized(A1, A1) == 0.0

    S1 = qtt_to_function(A1)
    S2 = qtt_to_function(A2)

    @test isapprox(sqrt(LinearAlgebra.dot(S1, S1) - 2 * real(LinearAlgebra.dot(S1, S2)) + LinearAlgebra.dot(S2, S2)), euclidean_distance(A1, A2), atol = 1.0e-10)
    @test isapprox(sqrt(1.0 + LinearAlgebra.dot(S1, S1) / LinearAlgebra.dot(S2, S2) - 2.0 * real(LinearAlgebra.dot(S2, S1)) / LinearAlgebra.dot(S2, S2)), euclidean_distance_normalized(A1, A2), atol = 1.0e-12)

end

@testset "single-core (N = 1) addition" begin
    Random.seed!(42)
    x = rand_tt((4,), [1, 1])
    y = rand_tt((4,), [1, 1])
    @test tt_to_tensor(x + y) ≈ tt_to_tensor(x) .+ tt_to_tensor(y)

    z = copy(x)
    add!(z, y)
    @test tt_to_tensor(z) ≈ tt_to_tensor(x) .+ tt_to_tensor(y)

    A1 = rand_tto((3,), 1)
    B1 = rand_tto((3,), 1)
    @test tto_to_tensor(A1 + B1) ≈ tto_to_tensor(A1) .+ tto_to_tensor(B1)
end

@testset "mixed eltype promotion" begin
    Random.seed!(7)
    dims = (2, 3, 2)
    n = prod(dims)
    x = rand_tt(dims, [1, 2, 2, 1])
    y = complex(rand_tt(dims, [1, 2, 2, 1]))

    s = x + y
    @test eltype(s) == ComplexF64
    @test tt_to_tensor(s) ≈ tt_to_tensor(x) .+ tt_to_tensor(y)
    @test tt_to_tensor(x - y) ≈ tt_to_tensor(x) .- tt_to_tensor(y)
    @test TensorTrainNumerics.dot(x, y) ≈ sum(conj(tt_to_tensor(x)) .* tt_to_tensor(y))
    @test TensorTrainNumerics.dot(y, x) ≈ sum(conj(tt_to_tensor(y)) .* tt_to_tensor(x))

    A = rand_tto(dims, 2)
    Ac = complex(rand_tto(dims, 2))
    @test tto_to_tensor(A + Ac) ≈ tto_to_tensor(A) .+ tto_to_tensor(Ac)
    @test tto_to_tensor(A - Ac) ≈ tto_to_tensor(A) .- tto_to_tensor(Ac)

    w = A * y                       # Float64 operator × ComplexF64 vector
    @test eltype(w) == ComplexF64
    Amat = reshape(tto_to_tensor(A), n, n)
    @test vec(tt_to_tensor(w)) ≈ Amat * vec(tt_to_tensor(y))

    P = Ac * A                      # ComplexF64 operator × Float64 operator
    @test eltype(P) == ComplexF64
    @test reshape(tto_to_tensor(P), n, n) ≈ reshape(tto_to_tensor(Ac), n, n) * Amat
end

@testset "eltype preservation for narrow float types" begin
    Random.seed!(11)
    x = rand_tt(Float32, (2, 2, 2), [1, 2, 2, 1])
    y = rand_tt(Float32, (2, 2, 2), [1, 2, 2, 1])
    @test eltype(x + y) == Float32
    @test eltype(x - y) == Float32
    @test tt_to_tensor(x - y) ≈ tt_to_tensor(x) .- tt_to_tensor(y)
end

@testset "dot is a LinearAlgebra.dot method" begin
    # One shared function: no export conflict between the two packages,
    # and the generic `dot` name works on TT vectors unqualified.
    @test TensorTrainNumerics.dot === LinearAlgebra.dot
    Random.seed!(21)
    x = rand_tt((2, 3, 2), [1, 2, 2, 1])
    y = complex(rand_tt((2, 3, 2), [1, 2, 2, 1]))
    @test LinearAlgebra.dot(x, y) ≈ sum(conj(tt_to_tensor(x)) .* tt_to_tensor(y))
end

@testset "hadamard_ttm keyword names" begin
    Random.seed!(7)
    x = rand_tt((2, 2, 2, 2), 3)
    y = rand_tt((2, 2, 2, 2), 3)
    z = hadamard_ttm(x, y; max_bond = 2)
    @test maximum(z.ranks) ≤ 2
    @test_throws MethodError hadamard_ttm(x, y; rmax = 2)
    @test_throws MethodError hadamard_ttm(x, y; tol = 1.0e-3)
end

@testset "hadamard_ttm truncation matches rounding of the exact product" begin
    d = 10
    f = function_to_qtt(t -> exp(-20 * (t - 0.4)^2) + 0.3 * sin(9t), d)
    g = function_to_qtt(t -> 1 / (1 + 25 * (t - 0.6)^2), d)
    ref = vec(tt_to_tensor(f)) .* vec(tt_to_tensor(g))
    err(z) = norm(vec(tt_to_tensor(z)) - ref)

    for trunc_tol in (1.0e-4, 1.0e-8)
        z = hadamard_ttm(f, g; trunc_tol)
        rounded = tt_round!(hadamard(f, g); trunc_tol)
        @test maximum(z.ranks) ≤ maximum(rounded.ranks) + 2
        @test err(z) ≤ 5 * trunc_tol * norm(f) * norm(g)
    end

    # The rank cap applies to every bond of the intermediate chain, so the error
    # at a given cap is larger than that of rounding the exact product, and it
    # falls as the cap grows.
    for (max_bond, bound) in ((16, 1.0e-5), (24, 1.0e-7))
        z = hadamard_ttm(f, g; max_bond)
        @test maximum(z.ranks) ≤ max_bond
        @test err(z) ≤ bound * norm(ref)
    end

    # The result has its orthogonality center on the first core.
    z = hadamard_ttm(f, g; trunc_tol = 1.0e-8)
    @test z.orthogonality == [1, 1]
    for k in 2:d
        n, rl, rr = size(z.cores[k])
        M = reshape(permutedims(z.cores[k], (2, 1, 3)), rl, n * rr)
        @test M * M' ≈ I
    end
end

@testset "norm of a TTVector" begin
    Random.seed!(1234)
    for T in (Float32, Float64, ComplexF64, BigFloat)
        x = rand_tt(Float64, (3, 4, 2, 3), [1, 3, 5, 2, 1])
        x = TTVector{T, 4}([T.(c) for c in x.cores], x.dims, x.ranks)
        @test norm(x) ≈ norm(vec(tt_to_tensor(x)))
        @test norm(x) isa real(T)
    end
    x = TTVector{Int, 2}([reshape([1, 2], 2, 1, 1), reshape([3, 4], 2, 1, 1)], (2, 2), [1, 1, 1])
    @test norm(x) ≈ norm([3, 4, 6, 8])
    @test iszero(norm(zeros_tt((2, 3, 2), [1, 2, 2, 1])))

    # The cores of the difference have size ‖a‖, far larger than the norm of the result.
    a = rand_tt((8, 8, 8, 8, 8, 8), 4)
    for ε in (1.0e-6, 1.0e-8, 1.0e-10)
        @test norm(a - (1 + ε) * a) ≈ ((1 + ε) - 1) * norm(a) rtol = 1.0e-14 / ε
    end
    @test norm(a - a) ≤ 1.0e-13 * norm(a)
end
