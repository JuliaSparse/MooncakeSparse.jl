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
