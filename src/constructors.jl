# Rules for the operations that build a sparse matrix from other ones: `A + B`, `A - B`,
# `x * A`, `A * x`, `A / x` and `kron(A, B)`.
#
# SparseArrays removes the entries of a result that are exactly zero, such as all the
# entries of `0.0 * A`. They would have no cotangent, so the gradient would silently be
# wrong. Hence, the results of these rules keep all the entries stored in the arguments.

const SparseFloat{T <: BlasFloat, I} = SparseMatrixCSC{T, I}
const ConstantScalar = Union{Integer, Complex{<:Integer}}
const Scalar = Union{ConstantScalar, IEEEFloat, Complex{<:IEEEFloat}}

# Call `f(p, q)` for every stored entry `p` of `A`, which is the stored entry `q` of `C`.
function foreach_entry(f, A::SparseMatrixCSC, C::SparseMatrixCSC)
    @inbounds for j in axes(A, 2)
        q = first(nzrange(C, j))
        for p in nzrange(A, j)
            while rowvals(C)[q] != rowvals(A)[p]
                q += 1
            end
            f(p, q)
        end
    end
    return
end

# Call `f(a, b, c)` for every stored entry `a` of `A` and `b` of `B`, whose product is the
# stored entry `c` of `kron(A, B)`.
function foreach_pair(f, A::SparseMatrixCSC, B::SparseMatrixCSC)
    c = 0
    @inbounds for j in axes(A, 2), k in axes(B, 2), a in nzrange(A, j), b in nzrange(B, k)
        f(a, b, c += 1)
    end
    return
end

function pattern(A::SparseMatrixCSC)
    P = similar(A, Bool)
    fill!(nonzeros(P), true)
    return P
end

# `op(A, B)`, where `op` is `+` or `-`.
function add(op, A::SparseMatrixCSC, B::SparseMatrixCSC)
    C = similar(map(|, pattern(A), pattern(B)), promote_type(eltype(A), eltype(B)))
    x, y, z = nonzeros(A), nonzeros(B), fill!(nonzeros(C), false)
    foreach_entry((p, q) -> z[q] = x[p], A, C)
    foreach_entry((p, q) -> z[q] = op(z[q], y[p]), B, C)
    return C
end

# Add `op(dC)` to the entries stored in `dA`.
function add_pullback!(op, dA::SparseMatrixCSC, dC::SparseMatrixCSC)
    dx, dz = nonzeros(dA), nonzeros(dC)
    foreach_entry((p, q) -> dx[p] += project(dx[p], op(dz[q])), dA, dC)
    return
end

function kron_pullback!(dA::SparseMatrixCSC, dB::SparseMatrixCSC, A::SparseMatrixCSC, B::SparseMatrixCSC, dC::SparseMatrixCSC)
    x, y, dx, dy, dz = map(nonzeros, (A, B, dA, dB, dC))
    foreach_pair(A, B) do a, b, c
        dx[a] += project(dx[a], dz[c] * conj(y[b]))
        dy[b] += project(dy[b], dz[c] * conj(x[a]))
    end
    return
end

# `op(A, x)` for a number `x`, where `op` is `*` or `/`, and the cotangent of `x`.
function scale(op, A, x)
    C = similar(A, typeof(op(oneunit(eltype(A)), oneunit(x))))
    nonzeros(C) .= op.(nonzeros(A), x)
    return C
end

scalar_cotangent(::typeof(*), A, x, C, dC) = dot(nonzeros(A), nonzeros(dC))
scalar_cotangent(::typeof(/), A, x, C, dC) = -dot(nonzeros(C), nonzeros(dC)) / conj(x)

# Forward rules

function add_fwd_impl!!(op, cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_dual(add(op, A, B))
    copyto!(nonzeros(last(primaltangent(cdC))), nonzeros(add(op, dA, dB)))
    return cdC
end

function scale_fwd_impl!!(op, cdA, cdx)
    A, dA = primaltangent(cdA)
    x = primal(cdx)
    cdC = zero_dual(scale(op, A, x))
    C, dC = primaltangent(cdC)
    nonzeros(dC) .= op.(nonzeros(dA), x)
    x isa ConstantScalar || add_scalar_tangent!(op, dC, A, x, C, tangent(cdx))
    return cdC
end

add_scalar_tangent!(::typeof(*), dC, A, x, C, dx) = nonzeros(dC) .+= nonzeros(A) .* dx
add_scalar_tangent!(::typeof(/), dC, A, x, C, dx) = nonzeros(dC) .-= nonzeros(C) .* dx ./ x

function kron_fwd_impl!!(cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_dual(kron(A, B))
    nonzeros(last(primaltangent(cdC))) .= nonzeros(kron(dA, B)) .+ nonzeros(kron(A, dB))
    return cdC
end

# Reverse rules

function add_rev_impl!!(op, cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_fcodual(add(op, A, B))
    dC = last(primaltangent(cdC))

    function pullback!!(::NoRData)
        add_pullback!(identity, dA, dC)
        add_pullback!(op, dB, dC)
        return NoRData(), NoRData(), NoRData()
    end

    return cdC, pullback!!
end

function scale_rev_impl!!(op, cdA, cdx)
    A, dA = primaltangent(cdA)
    x = primal(cdx)
    cdC = zero_fcodual(scale(op, A, x))
    C, dC = primaltangent(cdC)

    function pullback!!(::NoRData)
        nonzeros(dA) .+= project.(nonzeros(dA), op.(nonzeros(dC), conj(x)))
        dx = x isa ConstantScalar ? NoRData() : project(x, scalar_cotangent(op, A, x, C, dC))
        return NoRData(), NoRData(), dx
    end

    return cdC, pullback!!
end

function kron_rev_impl!!(cdA, cdB)
    A, dA = primaltangent(cdA)
    B, dB = primaltangent(cdB)
    cdC = zero_fcodual(kron(A, B))
    dC = last(primaltangent(cdC))

    function pullback!!(::NoRData)
        kron_pullback!(dA, dB, A, B, dC)
        return NoRData(), NoRData(), NoRData()
    end

    return cdC, pullback!!
end

# `x * A` has the rule of `A * x`, with the arguments exchanged.
function scale_rev_impl!!(cdx::CoDual{<:Scalar}, cdA)
    cdC, pullback!! = scale_rev_impl!!(*, cdA, cdx)
    return cdC, reverse_scale ∘ pullback!!
end

reverse_scale((df, dA, dx)) = (df, dx, dA)

for op in (:+, :-)
    @eval @is_primitive MinimalCtx Tuple{typeof($op), SparseFloat, SparseFloat}
    @eval Mooncake.frule!!(::Dual{typeof($op)}, cdA::Dual{<:SparseFloat}, cdB::Dual{<:SparseFloat}) = add_fwd_impl!!($op, cdA, cdB)
    @eval Mooncake.rrule!!(::CoDual{typeof($op)}, cdA::CoDual{<:SparseFloat}, cdB::CoDual{<:SparseFloat}) = add_rev_impl!!($op, cdA, cdB)
end

for op in (:*, :/)
    @eval @is_primitive MinimalCtx Tuple{typeof($op), SparseFloat, Scalar}
    @eval Mooncake.frule!!(::Dual{typeof($op)}, cdA::Dual{<:SparseFloat}, cdx::Dual{<:Scalar}) = scale_fwd_impl!!($op, cdA, cdx)
    @eval Mooncake.rrule!!(::CoDual{typeof($op)}, cdA::CoDual{<:SparseFloat}, cdx::CoDual{<:Scalar}) = scale_rev_impl!!($op, cdA, cdx)
end

@is_primitive MinimalCtx Tuple{typeof(*), Scalar, SparseFloat}
Mooncake.frule!!(::Dual{typeof(*)}, cdx::Dual{<:Scalar}, cdA::Dual{<:SparseFloat}) = scale_fwd_impl!!(*, cdA, cdx)
Mooncake.rrule!!(::CoDual{typeof(*)}, cdx::CoDual{<:Scalar}, cdA::CoDual{<:SparseFloat}) = scale_rev_impl!!(cdx, cdA)

@is_primitive MinimalCtx Tuple{typeof(kron), SparseFloat, SparseFloat}
Mooncake.frule!!(::Dual{typeof(kron)}, cdA::Dual{<:SparseFloat}, cdB::Dual{<:SparseFloat}) = kron_fwd_impl!!(cdA, cdB)
Mooncake.rrule!!(::CoDual{typeof(kron)}, cdA::CoDual{<:SparseFloat}, cdB::CoDual{<:SparseFloat}) = kron_rev_impl!!(cdA, cdB)
