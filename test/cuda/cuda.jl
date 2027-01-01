# Not part of `runtests.jl`, since it needs a GPU. Run it with `julia --project=test/cuda test/cuda/cuda.jl`.
using MooncakeSparse, Mooncake, CUDA, LinearAlgebra, SparseArrays, Test
using CUDA.cuSPARSE: CuSparseMatrixCSC, CuSparseMatrixCSR
using Mooncake: prepare_derivative_cache, prepare_gradient_cache, value_and_derivative!!, value_and_gradient!!
using MooncakeSparse: toarray

CUDA.allowscalar(false)

gradient(f, args...) = Base.tail(value_and_gradient!!(prepare_gradient_cache(f, args...), f, args...)[2])
derivative(f, args, tangents) = value_and_derivative!!(prepare_derivative_cache(f, args...), (f, Mooncake.zero_tangent(f)), zip(args, tangents)...)[2]

same(x, y) = x == y
same(x::Number, y::Number) = x ≈ y

# The rules on the GPU must agree with the ones on the CPU, which `core.jl` compares with finite differences.
@testset "$(nameof(G)), $(nameof(op)), $side, $T, α=$α, β=$β" for G in (CuSparseMatrixCSC, CuSparseMatrixCSR),
        op in (identity, adjoint), side in (:left_vector, :left_matrix, :right),
        T in (Float32, Float64, ComplexF64), (α, β) in ((true, false), (T(0.7), true), (real(T)(0.7), T(-0.4)))

    S = sprandn(T, 7, 5, 0.4)
    m, n = size(op(S))
    C, B = side == :right ? (randn(T, 3, n), randn(T, 3, m)) :
        side == :left_matrix ? (randn(T, m, 3), randn(T, n, 3)) : (randn(T, m), randn(T, n))

    function loss(C, S, B, α, β)
        D = copy(C)
        side == :right ? mul!(D, B, op(S), α, β) : mul!(D, op(S), B, α, β)
        return sum(abs2, D)
    end

    dC, dS, dB, dα, dβ = gradient(loss, C, S, B, α, β)
    gS = G(S)
    gC, gdS, gB, gα, gβ = gradient(loss, CuArray(C), gS, CuArray(B), α, β)

    @test Array(gC) ≈ dC
    @test SparseMatrixCSC(toarray(gS, gdS)) ≈ toarray(S, dS)
    @test Array(gB) ≈ dB
    @test same(gα, dα)
    @test same(gβ, dβ)

    # The derivative along the gradient is the squared norm of the gradient.
    gradients = (gC, gdS, gB, gα, gβ)
    norm2 = sum(x -> x isa Mooncake.NoTangent ? 0.0 : sum(abs2, x), (dC, nonzeros(toarray(S, dS)), dB, dα, dβ))
    @test derivative(loss, (CuArray(C), gS, CuArray(B), α, β), gradients) ≈ norm2
end

@testset "Sums and scalings, $(nameof(G)), $T, x=$x" for G in (CuSparseMatrixCSC, CuSparseMatrixCSR), T in (Float64, ComplexF64), x in (T(0.7), 0.0, 2)
    A, B, W = sprandn(T, 7, 5, 0.4), sprandn(T, 7, 5, 0.4), randn(T, 5, 3)
    loss(A, B, x, W) = sum(abs2, (x * A - B / 3 + A * x + B / (x + 1)) * W)
    dA, dB, dx = gradient(loss, A, B, x, W)
    gA, gB = G(A), G(B)
    gdA, gdB, gdx = gradient(loss, gA, gB, x, CuArray(W))
    @test SparseMatrixCSC(toarray(gA, gdA)) ≈ toarray(A, dA)
    @test SparseMatrixCSC(toarray(gB, gdB)) ≈ toarray(B, dB)
    @test x isa Int ? gdx == dx : gdx ≈ dx
    norm2 = sum(x -> x isa Mooncake.NoTangent ? 0.0 : sum(abs2, x), (nonzeros(toarray(A, dA)), nonzeros(toarray(B, dB)), dx))
    @test derivative(loss, (gA, gB, x, CuArray(W)), (gdA, gdB, gdx, CUDA.zeros(T, 5, 3))) ≈ norm2
end

@testset "Product of sparse matrices, $(nameof(G)), $T" for G in (CuSparseMatrixCSC, CuSparseMatrixCSR), T in (Float64, ComplexF64)
    A, B, W = sprandn(T, 7, 5, 0.4), sprandn(T, 5, 6, 0.3), randn(T, 6, 3)
    for (X, Y, f) in ((A, B, (X, Y, W) -> sum(abs2, (X * Y) * W)), (sparse(A'), B, (X, Y, W) -> sum(abs2, (X' * Y) * W)), (A, sparse(B'), (X, Y, W) -> sum(abs2, (X * Y') * W)))
        dX, dY, _ = gradient(f, X, Y, W)
        gX, gY = G(X), G(Y)
        gdX, gdY, _ = gradient(f, gX, gY, CuArray(W))
        @test SparseMatrixCSC(toarray(gX, gdX)) ≈ toarray(X, dX)
        @test SparseMatrixCSC(toarray(gY, gdY)) ≈ toarray(Y, dY)
        norm2 = sum(abs2, nonzeros(toarray(X, dX))) + sum(abs2, nonzeros(toarray(Y, dY)))
        @test derivative(f, (gX, gY, CuArray(W)), (gdX, gdY, CUDA.zeros(T, 6, 3))) ≈ norm2
    end
end
