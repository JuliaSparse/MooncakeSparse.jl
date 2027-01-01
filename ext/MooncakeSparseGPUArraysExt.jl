module MooncakeSparseGPUArraysExt

using GPUArrays: GPUArrays, AbstractGPUMatrix, AbstractGPUVecOrMat
using LinearAlgebra: Adjoint, dot, mul!
using Mooncake: Mooncake, @is_primitive, CoDual, Dual, MinimalCtx
using MooncakeSparse: MooncakeSparse, Coefficient, MulFloat, mul_fwd_impl!!, mul_rev_impl!!, tangentdata
using SparseArrays: nonzeros

# The formats are concrete types since GPUArrays 13.
@static if isdefined(GPUArrays, :GPUSparseMatrixCSC)
    using GPUArrays: GPUSparseMatrixCSC, GPUSparseMatrixCSR
else
    using GPUArrays: AbstractGPUSparseMatrixCSC as GPUSparseMatrixCSC, AbstractGPUSparseMatrixCSR as GPUSparseMatrixCSR
end

const GPUSparse{T} = Union{GPUSparseMatrixCSC{T}, GPUSparseMatrixCSR{T}}
const MaybeAdjGPUSparse{T} = Union{GPUSparse{T}, Adjoint{T, <:GPUSparse{T}}}

structure(X::GPUSparseMatrixCSC) = (X.colPtr, X.rowVal)
structure(X::GPUSparseMatrixCSR) = (X.rowPtr, X.colVal)

function MooncakeSparse.toarray(X::M, dX) where {M <: GPUSparse}
    return Base.typename(M).wrapper(structure(X)..., tangentdata(dX).nzVal, size(X))
end

# The stored entries as a row, and their rows and columns. The compressed ones are found inside the kernel.
entries(A) = reshape(nonzeros(A), 1, :)
expand(ptr, inds) = Broadcast.broadcasted(searchsortedlast, Ref(ptr), transpose(eachindex(inds)))
indices(A::GPUSparseMatrixCSC) = (transpose(A.rowVal), expand(A.colPtr, A.rowVal))
indices(A::GPUSparseMatrixCSR) = (expand(A.rowPtr, A.colVal), transpose(A.colVal))
indices(A::Adjoint) = reverse(indices(parent(A)))

# Terms of the entry (i, j) of X Yᴴ and of Xᴴ Y.
outer(k, X, Y, i, j) = @inbounds X[i, k] * conj(Y[j, k])
inner(k, X, Y, i, j) = @inbounds conj(X[k, i]) * Y[k, j]

function update_entries!(dA, term, ks, X, Y, α)
    f = dA isa Adjoint ? conj : identity
    dx = entries(parent(dA))
    terms = Broadcast.broadcasted(term, ks, Ref(X), Ref(Y), indices(dA)...)
    if length(ks) == 1
        dx .+= f.(α .* terms)
    else
        Base.mapreducedim!(t -> f(α * t), +, dx, Broadcast.instantiate(terms))
    end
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

function MooncakeSparse.mul_pullback!(dA::MaybeAdjGPUSparse, dB::AbstractGPUVecOrMat, A::MaybeAdjGPUSparse, B::AbstractGPUVecOrMat, dC, α)
    update_entries!(dA, outer, axes(B, 2), dC, B, conj(α))
    return update_dense!(dB, B, A', dC, α)
end

function MooncakeSparse.mul_pullback!(dA::AbstractGPUMatrix, dB::MaybeAdjGPUSparse, A::AbstractGPUMatrix, B::MaybeAdjGPUSparse, dC, α)
    update_entries!(dB, inner, axes(A, 1), A, dC, conj(α))
    return update_dense!(dA, A, dC, B', α)
end

for (C, A, B) in (
        (:AbstractGPUVecOrMat, :MaybeAdjGPUSparse, :AbstractGPUVecOrMat),
        (:AbstractGPUMatrix, :AbstractGPUMatrix, :MaybeAdjGPUSparse),
    )
    @eval @is_primitive MinimalCtx Tuple{typeof(mul!), $C{T}, $A{T}, $B{T}, Coefficient{T}, Coefficient{T}} where {T <: MulFloat}
    @eval Mooncake.frule!!(::Dual{typeof(mul!)}, cdC::Dual{<:$C{T}}, cdA::Dual{<:$A{T}}, cdB::Dual{<:$B{T}}, cdα::Dual{<:Coefficient{T}}, cdβ::Dual{<:Coefficient{T}}) where {T <: MulFloat} = mul_fwd_impl!!(cdC, cdA, cdB, cdα, cdβ)
    @eval Mooncake.rrule!!(::CoDual{typeof(mul!)}, cdC::CoDual{<:$C{T}}, cdA::CoDual{<:$A{T}}, cdB::CoDual{<:$B{T}}, cdα::CoDual{<:Coefficient{T}}, cdβ::CoDual{<:Coefficient{T}}) where {T <: MulFloat} = mul_rev_impl!!(cdC, cdA, cdB, cdα, cdβ)
end

end
