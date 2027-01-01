module MooncakeSparseGPUArraysExt

using GPUArrays: GPUArrays, AbstractGPUMatrix, AbstractGPUVecOrMat
using Base.Order: Forward
using LinearAlgebra: Adjoint, BlasFloat, dot, mul!
using Mooncake: Mooncake, @is_primitive, CoDual, Dual, MinimalCtx, NoRData, zero_dual, zero_fcodual
using MooncakeSparse: MooncakeSparse, Coefficient, MulFloat, Scalar, add_fwd_impl!!, add_pullback!, add_rev_impl!!, mul_fwd_impl!!,
    mul_rev_impl!!, primaltangent, scale_fwd_impl!!, scale_rev_impl!!, tangentdata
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

# A sum on the GPU already keeps all the entries stored in the arguments.
MooncakeSparse.add(op, A::GPUSparse, B::GPUSparse) = op(A, B)

compressed_first((rows, cols), ::GPUSparseMatrixCSC) = (cols, rows)
compressed_first((rows, cols), ::GPUSparseMatrixCSR) = (rows, cols)

# The entry with the compressed index i and the other index j, or zero if it is not stored.
function stored_entry(ptr, inds, x, i, j)
    @inbounds begin
        q = searchsortedfirst(inds, j, ptr[i], ptr[i + 1] - one(eltype(ptr)), Forward)
        return q < ptr[i + 1] && inds[q] == j ? x[q] : zero(eltype(x))
    end
end

function MooncakeSparse.add_pullback!(op, dA::GPUSparse, dC::GPUSparse)
    ptr, inds = structure(dC)
    i, j = compressed_first(indices(dA), dA)
    entries(dA) .+= op.(stored_entry.(Ref(ptr), Ref(inds), Ref(nonzeros(dC)), i, j))
    return
end

# Add A B to the cotangent dX of a sparse matrix.
add_product!(dX::GPUSparse, A, B) = add_pullback!(identity, dX, A * B)
add_product!(dX::Adjoint, A, B) = add_product!(parent(dX), B', A')

function sparse_mul_fwd_impl!!(cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_dual(A * B)
    nonzeros(last(primaltangent(cdC))) .= nonzeros(dA * B) .+ nonzeros(A * dB)
    return cdC
end

function sparse_mul_rev_impl!!(cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_fcodual(A * B)
    dC = last(primaltangent(cdC))

    function pullback!!(::NoRData)
        add_product!(dA, dC, B')
        add_product!(dB, A', dC)
        return NoRData(), NoRData(), NoRData()
    end

    return cdC, pullback!!
end

for M in (:GPUSparseMatrixCSC, :GPUSparseMatrixCSR)
    for (A, B) in ((:($M{T}), :($M{T})), (:(Adjoint{T, <:$M{T}}), :($M{T})), (:($M{T}), :(Adjoint{T, <:$M{T}})))
        @eval @is_primitive MinimalCtx Tuple{typeof(*), $A, $B} where {T <: BlasFloat}
        @eval Mooncake.frule!!(::Dual{typeof(*)}, cdA::Dual{<:$A}, cdB::Dual{<:$B}) where {T <: BlasFloat} = sparse_mul_fwd_impl!!(cdA, cdB)
        @eval Mooncake.rrule!!(::CoDual{typeof(*)}, cdA::CoDual{<:$A}, cdB::CoDual{<:$B}) where {T <: BlasFloat} = sparse_mul_rev_impl!!(cdA, cdB)
    end

    for op in (:+, :-)
        @eval @is_primitive MinimalCtx Tuple{typeof($op), $M{T}, $M{T}} where {T <: BlasFloat}
        @eval Mooncake.frule!!(::Dual{typeof($op)}, cdA::Dual{<:$M{T}}, cdB::Dual{<:$M{T}}) where {T <: BlasFloat} = add_fwd_impl!!($op, cdA, cdB)
        @eval Mooncake.rrule!!(::CoDual{typeof($op)}, cdA::CoDual{<:$M{T}}, cdB::CoDual{<:$M{T}}) where {T <: BlasFloat} = add_rev_impl!!($op, cdA, cdB)
    end

    for op in (:*, :/)
        @eval @is_primitive MinimalCtx Tuple{typeof($op), $M{<:BlasFloat}, Scalar}
        @eval Mooncake.frule!!(::Dual{typeof($op)}, cdA::Dual{<:$M{<:BlasFloat}}, cdx::Dual{<:Scalar}) = scale_fwd_impl!!($op, cdA, cdx)
        @eval Mooncake.rrule!!(::CoDual{typeof($op)}, cdA::CoDual{<:$M{<:BlasFloat}}, cdx::CoDual{<:Scalar}) = scale_rev_impl!!($op, cdA, cdx)
    end

    @eval @is_primitive MinimalCtx Tuple{typeof(*), Scalar, $M{<:BlasFloat}}
    @eval Mooncake.frule!!(::Dual{typeof(*)}, cdx::Dual{<:Scalar}, cdA::Dual{<:$M{<:BlasFloat}}) = scale_fwd_impl!!(*, cdA, cdx)
    @eval Mooncake.rrule!!(::CoDual{typeof(*)}, cdx::CoDual{<:Scalar}, cdA::CoDual{<:$M{<:BlasFloat}}) = scale_rev_impl!!(cdx, cdA)
end

end
