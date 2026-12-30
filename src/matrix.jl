function ldivwith!(A::AbstractMatrix, F, X::AbstractVecOrMat)
    ldiv!(F, X)
    return X
end

function ldivwith!(Y::AbstractVecOrMat, A::AbstractMatrix, F, X::AbstractVecOrMat)
    copyto!(Y, X)
    ldivwith!(A, F, Y)
    return Y
end

"""
    ldivwith(A, F, B)

Solve AX = B using a factorization F.
"""
function ldivwith(A::AbstractMatrix, F, X::AbstractVecOrMat)
    Y = similar(X, promote_type(eltype(F), eltype(X)))
    return ldivwith!(Y, A, F, X)
end

"""
    rdivwith(B, A, F)

Solve XA = B using a factorization F.
"""
function rdivwith!(X::AbstractMatrix, A::AbstractMatrix, F)
    rdiv!(X, F)
    return X
end

function rdivwith!(Y::AbstractMatrix, X::AbstractMatrix, A::AbstractMatrix, F)
    copyto!(Y, X)
    rdivwith!(Y, A, F)
    return Y
end

function rdivwith(X::AbstractMatrix, A::AbstractMatrix, F)
    Y = similar(X, promote_type(eltype(F), eltype(X)))
    return rdivwith!(Y, X, A, F)
end

function lmul_fwd_impl!!(cdC, cdA, cdB)
    C, dC = primaltangent(cdC)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)

    mul!(dC, dA, B)
    mul!(dC, A, dB, true, true)

    mul!(C, A, B)

    return cdC
end

function rmul_fwd_impl!!(cdC, cdA, cdB)
    C, dC = primaltangent(cdC)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)

    mul!(dC, dA, B)
    mul!(dC, A, dB, true, true)

    mul!(C, A, B)

    return cdC
end

function mul_fwd_impl!!(cdC, cdA, cdB, cdα, cdβ)
    C, dC = factor(cdC)
    A, dA = factor(cdA)
    B, dB = factor(cdB)
    α, β = primal(cdα), primal(cdβ)
    dα = α isa Bool ? false : tangent(cdα)
    dβ = β isa Bool ? false : tangent(cdβ)

    # d(α A B + β C) = α (A dB + dA B) + dα A B + β dC + dβ C, where C is the old value.
    mul!(dC, A, dB, α, β)
    mul!(dC, dA, B, α, true)
    iszero(dα) || mul!(dC, A, B, dα, true)
    iszero(dβ) || (dC .+= dβ .* C)

    mul!(C, A, B, α, β)

    return cdC
end

function dot_fwd_impl!!(cdx, cdA, cdy)
    x, dx = primaltangent(cdx)
    A, dA = primaltangent(cdA)
    y, dy = primaltangent(cdy)

    z = dot(x, A, y)
    dz = dot(dx, A, y) + dot(x, dA, y) + dot(x, A, dy)

    return Dual(z, dz)
end

function lmul_rev_impl!!(cdC, cdA, cdB)
    C, dC = primaltangent(cdC)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)

    D = copy(C)

    mul!(C, A, B)

    function pullback!!(::NoRData)
        mul!(dB, A', dC, true, true)
        selupd!(dA, dC, B', true, true)
        # The product overwrites C, so the old value of C has no cotangent.
        fill!(dC, zero(eltype(dC)))
        copyto!(C, D)

        return NoRData(), NoRData(), NoRData(), NoRData()
    end

    return cdC, pullback!!
end

# Pullback of C = α A B, in a single pass over the stored entries of the sparse factor:
#
#   dA ← dA + conj(α) dC Bᴴ
#   dB ← dB + conj(α) Aᴴ dC
#
# The cotangent of the sparse factor is updated only on its stored entries. Return
# s = ⟨A B, dC⟩, the cotangent of α.
function mul_pullback!(dA::SparseMatrixCSC, dB::StridedVecOrMat, A::SparseMatrixCSC, B::StridedVecOrMat, dC, α)
    rv, nz, dnz = rowvals(A), nonzeros(A), nonzeros(dA)
    s = zero(eltype(dC))

    @inbounds for k in axes(dC, 2), j in axes(A, 2)
        w = conj(B[j, k])
        q = zero(eltype(dC))
        @simd for p in nzrange(A, j)
            c = dC[rv[p], k]
            dnz[p] += conj(α) * c * w
            q += conj(nz[p]) * c
        end
        dB[j, k] += conj(α) * q
        s += w * q
    end

    return s
end

function mul_pullback!(dA::AdjOrTransSparse, dB::StridedVecOrMat, A::AdjOrTransSparse, B::StridedVecOrMat, dC, α)
    P, dnz = parent(A), nonzeros(parent(dA))
    rv, nz = rowvals(P), nonzeros(P)
    s = zero(eltype(dC))

    @inbounds for k in axes(dC, 2), j in axes(P, 2)
        c = dC[j, k]
        w = conj(α) * c
        q = zero(eltype(dC))
        @simd for p in nzrange(P, j)
            i = rv[p]
            h = conj(value(A, nz[p]))
            dnz[p] += value(A, w * conj(B[i, k]))
            dB[i, k] += w * h
            q += h * conj(B[i, k])
        end
        s += c * q
    end

    return s
end

function mul_pullback!(dA::StridedMatrix, dB::MaybeAdjOrTransSparse, A::StridedMatrix, B::MaybeAdjOrTransSparse, dC, α)
    P, dnz = parent(B), nonzeros(parent(dB))
    rv, nz = rowvals(P), nonzeros(P)
    s = zero(eltype(dC))

    @inbounds for j in axes(P, 2), p in nzrange(P, j)
        r, c = position(B, rv[p], j)
        h = conj(value(B, nz[p]))
        w = conj(α) * h
        q = zero(eltype(dC))
        @simd for k in axes(dC, 1)
            dA[k, r] += w * dC[k, c]
            q += conj(A[k, r]) * dC[k, c]
        end
        dnz[p] += value(B, conj(α) * q)
        s += h * q
    end

    return s
end

function rmul_rev_impl!!(cdC, cdA, cdB)
    C, dC = primaltangent(cdC)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)

    D = copy(C)

    mul!(C, A, B)

    function pullback!!(::NoRData)
        mul!(dA, dC, B', true, true)
        selupd!(dB, A', dC, true, true)
        fill!(dC, zero(eltype(dC)))
        copyto!(C, D)

        return NoRData(), NoRData(), NoRData(), NoRData()
    end

    return cdC, pullback!!
end

function mul_rev_impl!!(cdC, cdA, cdB, cdα, cdβ)
    C, dC = factor(cdC)
    A, dA = factor(cdA)
    B, dB = factor(cdB)
    α, β = primal(cdα), primal(cdβ)

    D = copy(C)

    mul!(C, A, B, α, β)

    function pullback!!(::NoRData)
        s = mul_pullback!(dA, dB, A, B, dC, α)
        dα = α isa Bool ? NoRData() : project(α, s)
        dβ = β isa Bool ? NoRData() : project(β, dot(D, dC))

        # Cotangent of the old value of C.
        dC .*= conj(β)

        copyto!(C, D)

        return NoRData(), NoRData(), NoRData(), NoRData(), dα, dβ
    end

    return cdC, pullback!!
end

function dot_rev_impl!!(cdx, cdA, cdy)
    x, dx = primaltangent(cdx)
    A, dA = primaltangent(cdA)
    y, dy = primaltangent(cdy)

    z = dot(x, A, y)

    function pullback!!(Δz)
        # z is antilinear in x, so the cotangent of x takes conj(Δz).
        mul!(dx, A,  y, conj(Δz), true)
        mul!(dy, A', x, Δz, true)
        selupd!(dA, x, y', Δz, true)
        return NoRData(), NoRData(), NoRData(), NoRData()
    end

    return CoDual(z, NoFData()), pullback!!
end

function ldiv_fwd_impl!!(cdA, cdF, cdX)
    A, dA = primaltangent(cdA)
    X, dX = primaltangent(cdX)
    F = primal(cdF)

    ldivwith!(A, F, X)
    mul!(dX, dA, X, -1, true)
    ldivwith!(A, F, dX)

    return cdX
end

function ldiv_rev_impl!!(cdA, cdF, cdX)
    A, dA = primaltangent(cdA)
    X, dX = primaltangent(cdX)
    F = primal(cdF)
    Y = copy(X)

    ldivwith!(A, F, X)

    function pullback!!(::NoRData)
        ldivwith!(A', F', dX)
        selupd!(dA, dX, X', -1, true)
        copyto!(X, Y)
        return NoRData(), NoRData(), zero_rdata(F), NoRData()
    end

    return cdX, pullback!!
end

function rdiv_fwd_impl!!(cdX, cdA, cdF)
    X, dX = primaltangent(cdX)
    A, dA = primaltangent(cdA)
    F = primal(cdF)

    rdivwith!(X, A, F)
    mul!(dX, X, dA, -1, true)
    rdivwith!(dX, A, F)

    return cdX
end

function rdiv_rev_impl!!(cdX, cdA, cdF)
    X, dX = primaltangent(cdX)
    A, dA = primaltangent(cdA)
    F = primal(cdF)
    Y = copy(X)

    rdivwith!(X, A, F)

    function pullback!!(::NoRData)
        rdivwith!(dX, A', F')
        selupd!(dA, X', dX, -1, true)
        copyto!(X, Y)
        return NoRData(), NoRData(), zero_rdata(F), NoRData()
    end

    return cdX, pullback!!
end

