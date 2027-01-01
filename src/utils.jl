function tangentdata(x::Union{Tangent, MutableTangent})
    return tangentdata(x.fields)
end

function tangentdata(x::NamedTuple{(:fields,)})
    return tangentdata(x.fields)
end

function tangentdata(x::NamedTuple)
    return x
end

function tangentdata(x::FData)
    return x.data
end

function toarray(X::AbstractArray, dX)
    return dX
end

function toarray(X::SparseMatrixCSC, dX)
    dnzval = tangentdata(dX).nzval
    # The inner constructor: the outer one checks the structure on every call, and may
    # resize the buffers, which belong to X and its tangent.
    return SparseMatrixCSC{eltype(dnzval), eltype(X.colptr)}(X.m, X.n, X.colptr, X.rowval, dnzval)
end

# Position in `A` of the stored entry `(i, j)` of `parent(A)`, and its value in `A`.
position(::AbstractSparseMatrix, i, j) = (i, j)
position(::AdjOrTrans, i, j) = (j, i)
value(::AbstractMatrix, x) = x
value(::Adjoint, x) = conj(x)

# The cotangent of the coefficient `x` has its type, so it is real for a real `x`.
function project(x, dx)
    return oftype(x, x isa Real ? real(dx) : dx)
end

function toarray(X::Adjoint, dX)
    return adjoint(toarray(parent(X), tangentdata(dX).parent))
end

function toarray(X::Transpose, dX)
    return transpose(toarray(parent(X), tangentdata(dX).parent))
end

function toarray(X::Hermitian, dX)
    dY = toarray(parent(X), tangentdata(dX).data)
    return Hermitian(dY, Symbol(X.uplo))
end

function toarray(X::Symmetric, dX)
    dY = toarray(parent(X), tangentdata(dX).data)
    return Symmetric(dY, Symbol(X.uplo))
end

function primaltangent(x::CoDual)
    return (primal(x), tangent(x))
end

function primaltangent(x::CoDual{<:AbstractArray})
    X = primal(x)
    dX = tangent(x)
    return (X, toarray(X, dX))
end

function primaltangent(x::Dual)
    return (primal(x), tangent(x))
end

function primaltangent(x::Dual{<:AbstractArray})
    X = primal(x)
    dX = tangent(x)
    return (X, toarray(X, dX))
end

# Primal and tangent of a factor of the five-argument `mul!`.
factor(x) = primaltangent(x)
factor(x::Union{CoDual{<:StridedArray}, Dual{<:StridedArray}}) = arrayify(x)

function tflip(::Val{:N})
    return Val(:T)
end

function tflip(::Val{:T})
    return Val(:N)
end

function cflip(::Val{:N})
    return Val(:C)
end

function cflip(::Val{:C})
    return Val(:N)
end

function unwrap(A::AbstractArray, tA::Val=Val(:N), cA::Val=Val(:N))
    return A, tA, cA
end

function unwrap(A::Transpose, tA::Val, cA::Val)
    return unwrap(transpose(A), tflip(tA), cA)
end

function unwrap(A::Adjoint, tA::Val, cA::Val)
    return unwrap(A', tflip(tA), cflip(cA))
end

function intriangle(uplo::Char, i::Integer, j::Integer)
    return (uplo == 'L' && i >= j) || (uplo == 'U' && i <= j)
end

# SELected UPDate: compute the selected low-rank update
#
#   C ← α A B + conj(α) Bᴴ Aᴴ + β C
#
# The update is only applied to the structural nonzeros of C.
function selupd!(C::HermSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), C.uplo,         A,          B,       α, β)
    selupd!(parent(C), C.uplo, adjoint(B), adjoint(A), conj(α), true)
    return C
end

function selupd!(C::ConjHermSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), adjoint(transpose(A)), adjoint(transpose(B)), conj(α), conj(β))
    return C
end

# SELected UPDate: compute the selected low-rank update
#
#   C ← α A B + α Bᵀ Aᵀ + β C
#
# The update is only applied to the structural nonzeros of C.
function selupd!(C::SymSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), C.uplo,           A,            B,  α, β)
    selupd!(parent(C), C.uplo, transpose(B), transpose(A), α, true)
    return C
end

function selupd!(C::ConjSymSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), adjoint(transpose(A)), adjoint(transpose(B)), conj(α), conj(β))
    return C
end

# SELected UPDate: compute the selected low-rank update
#
#   C ← α A B + β C
#
# The update is only applied to the structural nonzeros of C
function selupd!(C::SparseMatrixCSC, uplo::Char, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    AP, tA, cA = unwrap(A)
    BP, tB, cB = unwrap(B)
    return selupd_impl!(C, AP, BP, α, β, tA, cA, tB, cB, uplo)
end

# SELected UPDate: compute the selected low-rank update
#
#   C ← α A B + β C
#
# The update is only applied to the structural nonzeros of C
function selupd!(C::SparseMatrixCSC, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    AP, tA, cA = unwrap(A)
    BP, tB, cB = unwrap(B)
    return selupd_impl!(C, AP, BP, α, β, tA, cA, tB, cB)
end

function selupd!(C::AdjSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), adjoint(B), adjoint(A), conj(α), conj(β))
    return C
end

function selupd!(C::TransSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(C), transpose(B), transpose(A), α, β)
    return C
end

function selupd!(C::ConjSparse, A::AbstractVecOrMat, B::AbstractVecOrMat, α, β)
    selupd!(parent(parent(C)), adjoint(transpose(A)), adjoint(transpose(B)), conj(α), conj(β))
    return C
end

function selupd_impl!(C::SparseMatrixCSC, A::AbstractVector, B::AbstractVector, α, β, ::Val{tA}, ::Val{cA}, ::Val{tB}, ::Val{cB}) where {tA, cA, tB, cB}
    @assert size(C) == (length(A), length(B))

    @inbounds for j in axes(C, 2)
        if cB === :C
            Bj = conj(B[j])
        else
            Bj = B[j]
        end

        for p in nzrange(C, j)
            i = rowvals(C)[p]

            if cA === :C
                Ai = conj(A[i])
            else
                Ai = A[i]
            end

            if iszero(β)
                nonzeros(C)[p] = α * Ai * Bj
            else
                nonzeros(C)[p] = β * nonzeros(C)[p] + α * Ai * Bj
            end
        end
    end

    return C
end

function selupd_impl!(C::SparseMatrixCSC, A::AbstractVector, B::AbstractVector, α, β, ::Val{tA}, ::Val{cA}, ::Val{tB}, ::Val{cB}, uplo::Char) where {tA, cA, tB, cB}
    @assert size(C, 1) == size(C, 2) == length(A) == length(B)

    @inbounds for j in axes(C, 2)
        if cB === :C
            Bj = conj(B[j])
        else
            Bj = B[j]
        end

        for p in nzrange(C, j)
            i = rowvals(C)[p]

            if intriangle(uplo, i, j)
                if i == j
                    γ = α / 2
                else
                    γ = α
                end  

                if cA === :C
                    Ai = conj(A[i])
                else
                    Ai = A[i]
                end

                if iszero(β)
                    nonzeros(C)[p] = γ * Ai * Bj
                else
                    nonzeros(C)[p] = β * nonzeros(C)[p] + γ * Ai * Bj
                end
            end
        end
    end

    return C
end

function selupd_impl!(C::SparseMatrixCSC, A::AbstractMatrix, B::AbstractMatrix, α, β, tA::Val{TA}, cA::Val{CA}, tB::Val{TB}, cB::Val{CB}, args...) where {TA, CA, TB, CB}
    if TA === :N && TB === :N
        @assert size(A, 1) == size(C, 1)
        @assert size(B, 2) == size(C, 2)
        @assert size(A, 2) == size(B, 1)
    elseif TA === :N && TB !== :N
        @assert size(A, 1) == size(C, 1)
        @assert size(B, 1) == size(C, 2)
        @assert size(A, 2) == size(B, 2)
    elseif TA !== :N && TB === :N
        @assert size(A, 2) == size(C, 1)
        @assert size(B, 2) == size(C, 2)
        @assert size(A, 1) == size(B, 1)
    else
        @assert size(A, 2) == size(C, 1)
        @assert size(B, 1) == size(C, 2)
        @assert size(A, 1) == size(B, 2)
    end

    if TA === :N
        rng = axes(A, 2)
    else
        rng = axes(A, 1)
    end

    if iszero(β)
        fill!(nonzeros(C), β)
    else
        rmul!(nonzeros(C), β)
    end

    for k in rng
        if TA === :N
            Ak = view(A, :, k)
        else
            Ak = view(A, k, :)
        end

        if TB === :N
            Bk = view(B, k, :)
        else
            Bk = view(B, :, k)
        end

        selupd_impl!(C, Ak, Bk, α, true, tA, cA, tB, cB, args...)
    end

    return C
end

