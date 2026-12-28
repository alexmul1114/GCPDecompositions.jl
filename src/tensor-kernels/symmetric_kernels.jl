"""
    collect_multinomial_coefficients(S::NTuple{N,Int}, cell_sizes::NTuple{K,Int}, ::Val{N}) where {N,K}

Collect the multinomial coefficient (number of repeated entries) for each
unique value in the tensor with symmetry pattern given by S and mode sizes for each cell
given by cell_sizes.
"""
@generated function collect_multinomial_coefficients(
    S::NTuple{N,Int}, 
    cell_sizes::NTuple{K,Int}, 
    ::Val{N}
) where {N,K}
    quote
        coef_dtype = Float64
        sz = _packed_length(S, cell_sizes)
        num = 1.0
        for k in 1:$K
            num *= factorial(count(S .== k))
        end
        coefs = Vector{coef_dtype}(undef, sz)
        vec_idx = 1
        @nloops $N i k -> (k == $N ? 1 : S[k] == S[k+1] ? i_{k+1} : 1):cell_sizes[S[k]] begin
            if $K == 1 && $N == 2
                α = i_1 == i_2 ? 1.0 : 2.0
            elseif $K == 1 && $N == 3
                α = i_1 == i_2 ? (i_2 == i_3 ? 1.0 : 3.0) : (i_2 == i_3 ? 3.0 : 6.0)
            elseif $K == 1 && $N == 4
                n_equal = (i_1==i_2) + (i_1==i_3) + (i_1==i_4) + (i_2==i_3) + (i_2==i_4) + (i_3==i_4)
                α = n_equal == 0 ? 24.0 : n_equal == 1 ? 12.0 : n_equal == 2 ? 6.0 : n_equal == 3 ? 4.0 : 1.0
            else
                idx = @ntuple $N i
                denom = 1.0
                num_modes = 1
                for m in 2:$N
                    if S[m] == S[m-1] && idx[m] == idx[m-1]
                        num_modes += 1
                    else
                        denom *= factorial(num_modes)
                        num_modes = 1
                    end
                end
                denom *= factorial(num_modes)
                α = num / denom
            end
            coefs[vec_idx] = α
            vec_idx += 1
        end
        return coefs
    end
end

"""
    fill_reduced_Y_vec!(Y_vec::AbstractVector, X::SymArray{TX,N,K}, M::SymCPD, loss, ::Val{N}, ::Val{R}) where {TX,N,K,R}

Forms reduced vectorization of derivative tensor Y with only structually unique entries.
The data `X` is read in its packed order, which matches the order of `Y_vec`.
Computes and saves partial products at every loop level from 2 through N.
"""
@generated function fill_reduced_Y_vec!(Y_vec::AbstractVector, X::SymArray{TX,N,K}, M::SymCPD, loss, ::Val{N}, ::Val{R}) where {TX,N,K,R}
    # Define functions for different symbols in expressions
    Iv(d) = Symbol(:i_, d); Partial_Prod(d) = Symbol(:partial_prod_, d)

    pre_exprs = [Any[] for _ in 1:N]

    # Add pre-expression at each level for partial products. Include the weights
    # in partial_prod_N so partial_prod_2 contains λ .* U_2 .* ... .* U_N.
    for d in 2:N
        factor = :(M.U[M.S[$d]][$(Iv(d)), col])
        push!(pre_exprs[d], :(for col in 1:$R
            $(Partial_Prod(d))[col] = $(d == N ? :(M.λ[col] * $factor) :
                              :($factor * $(Partial_Prod(d+1))[col]))
        end))
    end

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre = chain(pre_exprs)

    alloc = Expr(:block, (:($(Partial_Prod(d)) = zeros(MVector{$R, T})) for d in 2:N)...)

    quote
        _check_sym_data(X, M)
        S = M.S
        T = eltype(M.U[1])
        mode1_factors = permutedims(M.U[S[1]])
        $alloc
        X_vals = X.vals
        vec_idx = 1
        @inbounds @nloops(
            $N,
            i,
            k -> (k == $N ? 1 : S[k] == S[k+1] ? i_{k+1} : 1):size(M.U[S[k]], 1),
            $pre,
            begin
                x = X_vals[vec_idx]
                m = zero(T)
                @simd for col in 1:$R
                    m = muladd(mode1_factors[col, i_1], partial_prod_2[col], m)
                end
                Y_vec[vec_idx] = ismissing(x) ? zero(nonmissingtype(eltype(X))) : GCPDecompositions.GCPLosses.deriv(loss, x, m)
                vec_idx += 1
            end
        )
    end
end

"""
    columnwise_ttv_all_modes!(
        result::Vector{TU},
        y::SymArray{TY,N,K},
        Us::NTuple{K,AbstractMatrix{TU}},
        multinomial_coefs::Vector{TC},
        ::Val{S}, ::Val{N}, ::Val{R}
    ) where {TY,N,K,TU,TC,S,R}

Compute the TTV in all modes (i.e., the weights gradient) given the symmetric
    derivative tensor y (read in its packed order) and factor matrices in Us, using the coefficients in
    multinomial_coefs, for general symmetry given by S, order N, and rank R.
"""
@generated function columnwise_ttv_all_modes!(
    result::AbstractVector{TU},
    y::SymArray{TY,N,K},
    Us::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    ::Val{S}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,R}

    # Define functions for different symbols in expressions
    Iv(d) = Symbol(:i_, d);  Partial_Prod(d) = Symbol(:partial_prod_, d)
    UM(d) = Symbol(:Ut_, S[d])        # transposed factor at loop position d

    pre_exprs  = [Any[] for _ in 1:N]
    post_exprs = [Any[] for _ in 1:N]

    # Add pre-expression at each level for partial products
    for d in 2:N
        push!(pre_exprs[d], :(for col in 1:$R
            $(Partial_Prod(d))[col] = $(d == N ? :($(UM(d))[col, $(Iv(d))]) :
                              :($(UM(d))[col, $(Iv(d))] * $(Partial_Prod(d+1))[col]))
        end))
    end
    
    # Add pre/post expressions for zeroing/flushing the accumulator
    push!(pre_exprs[2],  :(fill!(acc, zero($TU))))
    push!(post_exprs[2], :(for col in 1:$R
                               result[col] = muladd(acc[col], partial_prod_2[col], result[col])
                           end))

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre, post = chain(pre_exprs), chain(post_exprs)

    alloc = Expr(:block, (:($(Partial_Prod(d)) = zeros(MVector{$R, $TU})) for d in 2:N)...)
    
    quote
        _check_sym_factors(y, Us, $S)
        Sv = $(S)
        acc = zeros(MVector{$R, TU})
        @nexprs $K k -> (Ut_k = permutedims(Us[k]))
        Ufirst = $(UM(1))
        $alloc
        y_vals = y.vals
        vec_idx = 1
        @inbounds @nloops(
            $N,
            i,
            k -> (k == $N ? 1 : Sv[k] == Sv[k+1] ? i_{k+1} : 1):size(Us[Sv[k]], 1),
            $pre,
            $post,
            begin
                tensor_term = multinomial_coefs[vec_idx] * y_vals[vec_idx]
                @simd for col in 1:$R
                    acc[col] = muladd(tensor_term, Ufirst[col, i_1], acc[col])  # Note the product of terms from modes 2-N is factored out into post-expr for i_2
                end
                vec_idx += 1
            end
        )
        return result
    end
end

"""
    columnwise_ttv_all_modes_except_one!(
        result::AbstractMatrix,
        y::SymArray{TY,N,K},
        Us::NTuple{K,AbstractMatrix{TU}},
        multinomial_coefs::Vector{TC},
        ::Val{S}, ::Val{c}, ::Val{N}, ::Val{R}
    ) where {TY,N,K,TU,TC,S,c,R}

Compute the TTSV in all modes except the first one corresponding to cell c, i.e.,
    the gradient for the factors for cell c minus scaling by diag(λ),
    given the symmetric derivative tensor y (read in its packed order)
    and the factor matrices in Us, with pre-computed multinomial coefficients.
result should be dimensions R x n, where R is the rank and n is the mode size for cell c.
This function currently does a permutedims on the factor matrices in Us, but
    it would be better if there was an option to store the factor matrices transposed from the start.
Note this function adds to result, so calling function should zero it first.
"""
@generated function columnwise_ttv_all_modes_except_one!(
    result::AbstractMatrix,
    y::SymArray{TY,N,K},
    Us::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    ::Val{S}, ::Val{c}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,c,R}

    n_k = count(==(c), S)  # number of modes in cell
    p_k = findfirst(==(c), S)  # first mode in cell
    last_mode_cell = p_k + n_k - 1
    acc_modes = [j + p_k - 1 for j in 1:n_k if j + p_k - 1 >= 2]  # All modes in cell except mode 1, if it is included

    need_pref = last_mode_cell >= 3  # Flag whether we can save multiplies by computing prefix products
    x_needed  = sort!(unique!([collect(2:last_mode_cell-1); collect(p_k+1:N)]))  # Included U in prefix/suffix products, excluding mode 1
    
    # Define functions for different symbols in expressions
    Iv(d)=Symbol(:i_,d);  Pv(d)=Symbol(:p_,d); 
    Xv(d)=Symbol(:x_,d);  SUF(d)=Symbol(:suf_,d); SP(d)=Symbol(:sp_,d)
    UM(d)=Symbol(:U_, S[d])  # transposed factor matrix at loop position d, defined in quote
    IDiff(d)=Symbol(:idiff_,d) # tracks whether i_d == i_{d+1}, hoisted to level d to reduce branching in innermost loop
    col_assign_loop(lhs, rhs) = :(for col in 1:$R; $lhs = $rhs; end)

    pre_exprs  = [Any[] for _ in 1:N]
    post_exprs = [Any[] for _ in 1:N]
    
    for d in 1:N
        # Load row i_d of matrix U[S[d]] into x_d (pre)
        d in x_needed && push!(pre_exprs[d],
            col_assign_loop(:($(Xv(d))[col]), :($(UM(d))[col, $(Iv(d))])))

        # Compute suffix product x_d * ... * x_N (pre) if it will be used
        if d > p_k
            push!(pre_exprs[d], col_assign_loop(:($(SUF(d))[col]),
                d == N ? :($(Xv(d))[col]) : :($(Xv(d))[col] * $(SUF(d+1))[col])))
        end

        # Compute coefficient p_d, the multiplicity of i_d among i_j for j in d:last_mode_cell (pre).
        if d >= max(p_k, 2) && d <= last_mode_cell
            push!(pre_exprs[d], d == last_mode_cell ? :($(Pv(d)) = 1) :
                :($(Pv(d)) = ifelse($(Iv(d)) == $(Iv(d+1)), $(Pv(d+1)) + 1, 1)))
        end

        # For level d = 2, compute i_1 loop invariant product sp_D = p_D * prod_{k=2...N, k != D} x_k,
        # i.e., the leave-one-out-product excluding x_1, but including the coefficient p_D,
        # for D in {2,..,last_mode_cell} if D >= p_k (pre).
        # Also compute prefix product x_2 * ... * x_{last_mode_cell - 1} (pre).
        if d == 2
            need_pref && push!(pre_exprs[2], :(fill!(pref, one($TU))))
            for D in 2:last_mode_cell
                if D >= p_k
                    fac = Any[Pv(D)]
                    D > 2 && push!(fac, :(pref[col]))
                    D < N && push!(fac, :($(SUF(D+1))[col]))
                    prod_ex = length(fac) == 1 ? only(fac) : Expr(:call, :*, fac...)
                    push!(pre_exprs[2], col_assign_loop(:($(SP(D))[col]), prod_ex))
                end
                D < last_mode_cell && push!(pre_exprs[2],
                    col_assign_loop(:(pref[col]), :(pref[col] * $(Xv(D))[col])))
            end
        end

    end

    # Zero accumulator at beginning of i_2 loop, multiply in SP_D and add to result matrix
    # at end of i_2 loop for each mode in cell (except mode 1, if in cell)
    !isempty(acc_modes) && push!(pre_exprs[2], :(for col in 1:$R
        acc[col] = zero($TU)
    end))   
    for D in max(p_k, 2) : last_mode_cell
        if D == max(p_k, 2)
            # Don't need to check indices for this case since either p_k >= 2,
            # in which case D is first mode in cell, or p_k == 1,
            # in which case mode 1's contribution is already handled in p_k == 1 conditional in body
            push!(post_exprs[2], col_assign_loop(:(result[col, $(Iv(D))]),
                    :(muladd(acc[col], $(SP(D))[col], result[col, $(Iv(D))]))))
        else 
            push!(post_exprs[2], Expr(:if, :($(Iv(D)) != $(Iv(D-1))),
                    col_assign_loop(:(result[col, $(Iv(D))]),
                        :(muladd(acc[col], $(SP(D))[col], result[col, $(Iv(D))])))))
        end
    end

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre, post = chain(pre_exprs), chain(post_exprs)

    # Expressions for allocations
    alloc = Expr(:block)
    for d in x_needed;  push!(alloc.args, :($(Xv(d))  = zeros(MVector{$R, $TU}))) end
    for d in p_k+1:N;  push!(alloc.args, :($(SUF(d)) = zeros(MVector{$R, $TU}))) end
    for D in acc_modes; push!(alloc.args, :($(SP(D))  = zeros(MVector{$R, $TU}))) end
    need_pref           && push!(alloc.args, :(pref = zeros(MVector{$R, $TU})))
    !isempty(acc_modes) && push!(alloc.args, :(acc = zeros(MVector{$R, $TU})))

    quote
        _check_sym_factors(y, Us, $S)
        Sv = $(S)
        @nexprs $K k -> (U_k = permutedims(Us[k]))
        Ufirst = $(Symbol(:U_, S[1]))
        $alloc
        y_vals = y.vals
        vec_idx = 1
        @inbounds @nloops(
            $N, 
            i, 
            k -> (k == $N ? 1 : Sv[k] == Sv[k+1] ? i_{k+1} : 1):size(Us[Sv[k]], 1),
            $pre, 
            $post,
            begin   # Body expr
                yw = multinomial_coefs[vec_idx] * y_vals[vec_idx]
                if $p_k == 1
                    @simd for col in 1:$R
                        result[col, i_1] = muladd(yw, suf_2[col], result[col, i_1])
                    end
                end
                if $p_k > 1 || $n_k > 1
                    @simd for col in 1:$R
                        acc[col] = muladd(yw, Ufirst[col, i_1], acc[col])
                    end
                end
                vec_idx += 1
            end
        )
        return result
    end
end

# Find split points for outer loop such that load across threads is (close) to balanced,
# and starting vec_idxs for each thread
@generated function ttv_threading_plan(
    S::NTuple{N,Int}, 
    cell_sizes::NTuple{K,Int}, 
    num_threads::Int,
    ::Val{N}
) where {N,K}
    quote
        total_sz = _packed_length(S, cell_sizes)
        chunk_iters = div(total_sz, num_threads)
        iN_starts = [1]
        vec_idx_starts = [1]
        vec_idx = 1
        chunk_idx = 1
        @nloops(
            $N,
            i,
            k -> (k == $N ? 1 : S[k] == S[k+1] ? i_{k+1} : 1):cell_sizes[S[k]],
            k -> k == $N ? 
                begin
                    if chunk_idx > chunk_iters
                        push!(iN_starts, i_{$N})
                        push!(vec_idx_starts, vec_idx)
                        chunk_idx = chunk_idx - chunk_iters
                    end
                end
                : nothing,
            begin
                chunk_idx += 1
                vec_idx += 1
            end
        )
        return iN_starts, vec_idx_starts
    end
end

function fill_reduced_Y_vec_multithreaded!(
    Y_vec::AbstractVector, 
    X::SymArray{TX,N,K}, M::SymCPD,
    loss,
    iN_starts::Vector{Int}, vec_idx_starts::Vector{Int},
    num_threads::Int,
) where {TX,N,K}
    _check_sym_data(X, M)

    nchunks = min(num_threads, length(iN_starts))
    mode1_factors = permutedims(M.U[M.S[1]])  # Share transpose across threads

    Threads.@threads for t in 1:nchunks
        lo = iN_starts[t]
        hi = t == nchunks ? size(M.U[M.S[N]], 1) : iN_starts[t+1] - 1
        v0 = vec_idx_starts[t]
        _fill_reduced_Y_vec_multithreaded_chunk!(Y_vec, X, M, mode1_factors, loss, lo, hi, v0, Val(N), Val(ncomps(M)))
    end

    return Y_vec
end

# Fill the chunk of the reduced derivative tensor with outer loop indices iN_lo:iN_hi.
# mode1_factors should be transposed (R x n)
@generated function _fill_reduced_Y_vec_multithreaded_chunk!(
    partial_Y_vec::AbstractVector,
    X::SymArray{TX,N,K}, M::SymCPD,
    mode1_factors::AbstractMatrix,
    loss,
    iN_lo::Int, iN_hi::Int, vec_idx_start::Int,
    ::Val{N}, ::Val{R}
) where {TX,N,K,R}
    # Define functions for different symbols in expressions
    Iv(d) = Symbol(:i_, d); Partial_Prod(d) = Symbol(:partial_prod_, d)

    pre_exprs = [Any[] for _ in 1:N]

    # Add pre-expression at each level for partial products. Include the weights
    # in partial_prod_N so partial_prod_2 contains λ .* U_2 .* ... .* U_N.
    for d in 2:N
        factor = :(M.U[M.S[$d]][$(Iv(d)), col])
        push!(pre_exprs[d], :(for col in 1:$R
            $(Partial_Prod(d))[col] = $(d == N ? :(M.λ[col] * $factor) :
                              :($factor * $(Partial_Prod(d+1))[col]))
        end))
    end

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre = chain(pre_exprs)

    alloc = Expr(:block, (:($(Partial_Prod(d)) = zeros(MVector{$R, T})) for d in 2:N)...)

    quote
        S = M.S
        T = eltype(M.U[1])
        $alloc
        X_vals = X.vals
        vec_idx = vec_idx_start
        @inbounds @nloops(
            $N,
            i,
            k -> (k == $N ? iN_lo : S[k] == S[k+1] ? i_{k+1} : 1):(k == $N ? iN_hi : size(M.U[S[k]], 1)),
            $pre,
            begin
                x = X_vals[vec_idx]
                m = zero(T)
                @simd for col in 1:$R
                    m = muladd(mode1_factors[col, i_1], partial_prod_2[col], m)
                end
                partial_Y_vec[vec_idx] = ismissing(x) ? zero(nonmissingtype(eltype(X))) : GCPDecompositions.GCPLosses.deriv(loss, x, m)
                vec_idx += 1
            end
        )
    end
end

function columnwise_ttv_all_modes_multithread!(
    result::AbstractVector,
    y::SymArray{TY,N,K}, Us::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    iN_starts::Vector{Int}, vec_idx_starts::Vector{Int},
    num_threads::Int,
    ::Val{S}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,R}
    _check_sym_factors(y, Us, S)

    nchunks = min(num_threads, length(iN_starts)) 

    UsT  = ntuple(k -> permutedims(Us[k]), Val(K))
    partial_results = [t == 1 ? result : zeros(TU, R) for t in 1:nchunks]

    Threads.@threads for t in 1:nchunks
        lo = iN_starts[t]
        hi = t == nchunks ? size(UsT[K], 2) : iN_starts[t+1] - 1
        v0 = vec_idx_starts[t]
        _columnwise_ttv_all_modes_chunk!(partial_results[t], y, UsT, multinomial_coefs, lo, hi, v0,
                    Val(S), Val(N), Val(R))
    end
    for t in 2:nchunks
        @inbounds for I in eachindex(result)
            result[I] += partial_results[t][I]
        end
    end
    return result
end

@generated function _columnwise_ttv_all_modes_chunk!(
    result::AbstractVector{TU},
    y::SymArray{TY,N,K},
    Us_T::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    iN_lo::Int, iN_hi::Int, vec_idx_start::Int,
    ::Val{S}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,R}

    # Define functions for different symbols in expressions
    Iv(d) = Symbol(:i_, d);  Partial_Prod(d) = Symbol(:partial_prod_, d)
    UM(d) = Symbol(:Ut_, S[d])        # transposed factor at loop position d

    pre_exprs  = [Any[] for _ in 1:N]
    post_exprs = [Any[] for _ in 1:N]

    # Add pre-expression at each level for partial products
    for d in 2:N
        push!(pre_exprs[d], :(for col in 1:$R
            $(Partial_Prod(d))[col] = $(d == N ? :($(UM(d))[col, $(Iv(d))]) :
                              :($(UM(d))[col, $(Iv(d))] * $(Partial_Prod(d+1))[col]))
        end))
    end
    
    # Add pre/post expressions for zeroing/flushing the accumulator
    push!(pre_exprs[2],  :(fill!(acc, zero($TU))))
    push!(post_exprs[2], :(for col in 1:$R
                               result[col] = muladd(acc[col], partial_prod_2[col], result[col])
                           end))

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre, post = chain(pre_exprs), chain(post_exprs)

    alloc = Expr(:block, (:($(Partial_Prod(d)) = zeros(MVector{$R, $TU})) for d in 2:N)...)
    
    quote
        Sv = $(S)
        acc = zeros(MVector{$R, TU})
        @nexprs $K k -> (Ut_k = Us_T[k])
        Ufirst = $(UM(1))
        $alloc
        y_vals = y.vals
        vec_idx = vec_idx_start
        @inbounds @nloops(
            $N,
            i,
            k -> (k == $N ? iN_lo : Sv[k] == Sv[k+1] ? i_{k+1} : 1):(k == $N ? iN_hi : size(Us_T[Sv[k]], 2)),
            $pre,
            $post,
            begin
                tensor_term = multinomial_coefs[vec_idx] * y_vals[vec_idx]
                @simd for col in 1:$R
                    acc[col] = muladd(tensor_term, Ufirst[col, i_1], acc[col])  # Note the product of terms from modes 2-N is factored out into post-expr for i_2
                end
                vec_idx += 1
            end
        )
        return result
    end
end

function columnwise_ttv_all_modes_except_one_multithread!(
    result::AbstractMatrix,
    y::SymArray{TY,N,K}, Us::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    iN_starts::Vector{Int}, vec_idx_starts::Vector{Int},
    num_threads::Int,
    ::Val{S}, ::Val{c}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,c,R}
    _check_sym_factors(y, Us, S)

    nchunks = min(num_threads, length(iN_starts))

    UsT  = ntuple(k -> permutedims(Us[k]), Val(K))
    partial_results = [t == 1 ? result : zeros(TU, R, size(result,2)) for t in 1:nchunks]

    Threads.@threads for t in 1:nchunks
        lo = iN_starts[t]
        hi = t == nchunks ? size(UsT[K], 2) : iN_starts[t+1] - 1
        v0 = vec_idx_starts[t]
        _columnwise_ttv_all_modes_except_one_chunk!(partial_results[t], y, UsT, multinomial_coefs, lo, hi, v0,
                    Val(S), Val(c), Val(N), Val(R))
    end
    for t in 2:nchunks
        @inbounds for I in eachindex(result)
            result[I] += partial_results[t][I]
        end
    end
    return result
end


# TTV in all modes except one with outer loop chunk defined by iN_lo, iN_hi,
# for multithreading across outer loop.
@generated function _columnwise_ttv_all_modes_except_one_chunk!(
    result::AbstractMatrix,
    y::SymArray{TY,N,K},
    Us_T::NTuple{K,AbstractMatrix{TU}},
    multinomial_coefs::Vector{TC},
    iN_lo::Int, iN_hi::Int, vec_idx_start::Int,
    ::Val{S}, ::Val{c}, ::Val{N}, ::Val{R}
) where {TY,N,K,TU,TC,S,c,R}

    n_k = count(==(c), S)  # number of modes in cell
    p_k = findfirst(==(c), S)  # first mode in cell
    last_mode_cell = p_k + n_k - 1
    acc_modes = [j + p_k - 1 for j in 1:n_k if j + p_k - 1 >= 2]  # All modes in cell except mode 1, if it is included

    need_pref = last_mode_cell >= 3  # Flag whether we can save multiplies by computing prefix products
    x_needed  = sort!(unique!([collect(2:last_mode_cell-1); collect(p_k+1:N)]))  # Included U in prefix/suffix products, excluding mode 1

    # Define functions for different symbols in expressions
    Iv(d)=Symbol(:i_,d);  Pv(d)=Symbol(:p_,d)
    Xv(d)=Symbol(:x_,d);  SUF(d)=Symbol(:suf_,d); SP(d)=Symbol(:sp_,d)
    UM(d)=Symbol(:U_, S[d])  # transposed factor matrix at loop position d, defined in quote
    col_assign_loop(lhs, rhs) = :(for col in 1:$R; $lhs = $rhs; end)

    pre_exprs  = [Any[] for _ in 1:N]
    post_exprs = [Any[] for _ in 1:N]
    
    for d in 1:N
        # Load row i_d of matrix U[S[d]] into x_d (pre)
        d in x_needed && push!(pre_exprs[d],
            col_assign_loop(:($(Xv(d))[col]), :($(UM(d))[col, $(Iv(d))])))

        # Compute suffix product x_d * ... * x_N (pre) if it will be used
        if d > p_k
            push!(pre_exprs[d], col_assign_loop(:($(SUF(d))[col]),
                d == N ? :($(Xv(d))[col]) : :($(Xv(d))[col] * $(SUF(d+1))[col])))
        end

        # Compute coefficient p_d, the multiplicity of i_d among i_j for j in d:last_mode_cell (pre).
        if d >= max(p_k, 2) && d <= last_mode_cell
            push!(pre_exprs[d], d == last_mode_cell ? :($(Pv(d)) = 1) :
                :($(Pv(d)) = ifelse($(Iv(d)) == $(Iv(d+1)), $(Pv(d+1)) + 1, 1)))
        end

        # For level d = 2, compute i_1 loop invariant product sp_D = p_D * prod_{k=2...N, k != D} x_k,
        # i.e., the leave-one-out-product excluding x_1, but including the coefficient p_D,
        # for D in {2,..,last_mode_cell} if D >= p_k (pre).
        # Also compute prefix product x_2 * ... * x_{last_mode_cell - 1} (pre).
        if d == 2
            need_pref && push!(pre_exprs[2], :(fill!(pref, one($TU))))
            for D in 2:last_mode_cell
                if D >= p_k
                    fac = Any[Pv(D)]
                    D > 2 && push!(fac, :(pref[col]))
                    D < N && push!(fac, :($(SUF(D+1))[col]))
                    prod_ex = length(fac) == 1 ? only(fac) : Expr(:call, :*, fac...)
                    push!(pre_exprs[2], col_assign_loop(:($(SP(D))[col]), prod_ex))
                end
                D < last_mode_cell && push!(pre_exprs[2],
                    col_assign_loop(:(pref[col]), :(pref[col] * $(Xv(D))[col])))
            end
        end
    end

    # Zero accumulator at beginning of i_2 loop, multiply in SP_D and add to result matrix
    # at end of i_2 loop for each mode in cell (except mode 1, if in cell)
    !isempty(acc_modes) && push!(pre_exprs[2], :(for col in 1:$R
        acc[col] = zero($TU)
    end))
    for D in max(p_k, 2) : last_mode_cell
        if D == max(p_k, 2)
            # Don't need to check indices for this case since either p_k >= 2,
            # in which case D is first mode in cell, or p_k == 1,
            # in which case mode 1's contribution is already handled in p_k == 1 conditional in body
            push!(post_exprs[2], col_assign_loop(:(result[col, $(Iv(D))]),
                    :(muladd(acc[col], $(SP(D))[col], result[col, $(Iv(D))]))))
        else
            push!(post_exprs[2], Expr(:if, :($(Iv(D)) != $(Iv(D-1))),
                    col_assign_loop(:(result[col, $(Iv(D))]),
                        :(muladd(acc[col], $(SP(D))[col], result[col, $(Iv(D))])))))
        end
    end

    chain(exprs) = Expr(:->, :d, Expr(:block, foldr((k, rest) -> isempty(exprs[k]) ? rest :
                 Expr(:if, :(d == $k), Expr(:block, exprs[k]...), rest),
                 1:N; init = :nothing)))
    pre, post = chain(pre_exprs), chain(post_exprs)

    # Expressions for allocations
    alloc = Expr(:block)
    for d in x_needed;  push!(alloc.args, :($(Xv(d))  = zeros(MVector{$R, $TU}))) end
    for d in p_k+1:N;  push!(alloc.args, :($(SUF(d)) = zeros(MVector{$R, $TU}))) end
    for D in acc_modes; push!(alloc.args, :($(SP(D))  = zeros(MVector{$R, $TU}))) end
    need_pref           && push!(alloc.args, :(pref = zeros(MVector{$R, $TU})))
    !isempty(acc_modes) && push!(alloc.args, :(acc = zeros(MVector{$R, $TU})))

    quote
        Sv = $(S)
        @nexprs $K k -> (U_k = Us_T[k])
        Ufirst = $(Symbol(:U_, S[1]))
        $alloc
        y_vals = y.vals
        vec_idx = vec_idx_start
        @inbounds @nloops(
            $N,
            i,
            k -> (k == $N ? iN_lo : Sv[k] == Sv[k+1] ? i_{k+1} : 1):(k == $N ? iN_hi : size(Us_T[Sv[k]], 2)),
            $pre,
            $post,
            begin   # Body expr
                yw = multinomial_coefs[vec_idx] * y_vals[vec_idx]
                if $p_k == 1
                    @simd for col in 1:$R
                        result[col, i_1] = muladd(yw, suf_2[col], result[col, i_1])
                    end
                end
                if $p_k > 1 || $n_k > 1
                    @simd for col in 1:$R
                        acc[col] = muladd(yw, Ufirst[col, i_1], acc[col])
                    end
                end
                vec_idx += 1
            end
        )
        return result
    end
end