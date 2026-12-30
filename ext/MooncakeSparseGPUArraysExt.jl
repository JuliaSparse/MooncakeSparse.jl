module MooncakeSparseGPUArraysExt

using GPUArrays: AbstractGPUArray, AbstractGPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR
using LinearAlgebra: Adjoint, dot, mul!
using Mooncake: Mooncake, @is_primitive, CoDual, Dual, MinimalCtx, get_tangent_field
using MooncakeSparse: MooncakeSparse, Coefficient, MulFloat, mul_fwd_impl!!, mul_rev_impl!!
using SparseArrays: nonzeros

const GPUVecOrMat{T} = Union{AbstractGPUArray{T, 1}, AbstractGPUArray{T, 2}}
const GPUMatrix{T} = AbstractGPUArray{T, 2}
const GPUSparse{T} = Union{AbstractGPUSparseMatrixCSC{T}, AbstractGPUSparseMatrixCSR{T}}
const MaybeAdjGPUSparse{T} = Union{GPUSparse{T}, Adjoint{T, <:GPUSparse{T}}}

function MooncakeSparse.toarray(X::M, dX) where {M <: AbstractGPUSparseMatrixCSC}
    return M(X.colPtr, X.rowVal, get_tangent_field(dX, :nzVal), size(X))
end

function MooncakeSparse.toarray(X::M, dX) where {M <: AbstractGPUSparseMatrixCSR}
    return M(X.rowPtr, X.colVal, get_tangent_field(dX, :nzVal), size(X))
end

# Rows and columns of the stored entries. The compressed ones are found inside the kernel.
expand(ptr, inds) = Broadcast.broadcasted(searchsortedlast, Ref(ptr), eachindex(inds))
indices(A::AbstractGPUSparseMatrixCSC) = (A.rowVal, expand(A.colPtr, A.rowVal))
indices(A::AbstractGPUSparseMatrixCSR) = (expand(A.rowPtr, A.colVal), A.colVal)
indices(A::Adjoint) = reverse(indices(parent(A)))

# Entry (i, j) of X Yᴴ and of Xᴴ Y.
function outer(X, Y, i, j)
    s = zero(eltype(X))
    for k in axes(X, 2)
        s += @inbounds X[i, k] * conj(Y[j, k])
    end
    return s
end

function inner(X, Y, i, j)
    s = zero(eltype(X))
    for k in axes(X, 1)
        s += @inbounds conj(X[k, i]) * Y[k, j]
    end
    return s
end

function update_entries!(dA, entry, X, Y, α)
    rows, cols = indices(dA)
    f = dA isa Adjoint ? conj : identity
    nonzeros(parent(dA)) .+= f.(α .* entry.(Ref(X), Ref(Y), rows, cols))
    return dA
end

# Add conj(α) A B to the cotangent dX of the dense factor X, and return ⟨X, A B⟩, the cotangent of α.
function update_dense!(dX, X, A, B, α)
    AB = mul!(similar(dX), A, B)
    dX .+= conj(α) .* AB
    return dot(X, AB)
end

# A `Bool` has no cotangent.
function update_dense!(dX, X, A, B, α::Bool)
    mul!(dX, A, B, α, true)
    return zero(eltype(dX))
end

function MooncakeSparse.mul_pullback!(dA::MaybeAdjGPUSparse, dB::GPUVecOrMat, A::MaybeAdjGPUSparse, B::GPUVecOrMat, dC, α)
    update_entries!(dA, outer, dC, B, conj(α))
    return update_dense!(dB, B, A', dC, α)
end

function MooncakeSparse.mul_pullback!(dA::GPUMatrix, dB::MaybeAdjGPUSparse, A::GPUMatrix, B::MaybeAdjGPUSparse, dC, α)
    update_entries!(dB, inner, A, dC, conj(α))
    return update_dense!(dA, A, dC, B', α)
end

for (C, A, B) in (
        (:GPUVecOrMat, :MaybeAdjGPUSparse, :GPUVecOrMat),
        (:GPUMatrix, :GPUMatrix, :MaybeAdjGPUSparse),
    )
    @eval @is_primitive MinimalCtx Tuple{typeof(mul!), $C{T}, $A{T}, $B{T}, Coefficient{T}, Coefficient{T}} where {T <: MulFloat}
    @eval Mooncake.frule!!(::Dual{typeof(mul!)}, cdC::Dual{<:$C{T}}, cdA::Dual{<:$A{T}}, cdB::Dual{<:$B{T}}, cdα::Dual{<:Coefficient{T}}, cdβ::Dual{<:Coefficient{T}}) where {T <: MulFloat} = mul_fwd_impl!!(cdC, cdA, cdB, cdα, cdβ)
    @eval Mooncake.rrule!!(::CoDual{typeof(mul!)}, cdC::CoDual{<:$C{T}}, cdA::CoDual{<:$A{T}}, cdB::CoDual{<:$B{T}}, cdα::CoDual{<:Coefficient{T}}, cdβ::CoDual{<:Coefficient{T}}) where {T <: MulFloat} = mul_rev_impl!!(cdC, cdA, cdB, cdα, cdβ)
end

end
