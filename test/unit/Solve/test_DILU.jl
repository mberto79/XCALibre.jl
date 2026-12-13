n = 20
Acsc = sprand(n,n,0.1) + 0.75I

i, j, v = findnz(Acsc)
Acsr_orig = sparsecsr(i, j, v, n, n)

Acsr = XCALibre.Multithread.SparseXCSR(Acsr_orig)

P = XCALibre.Solve.Preconditioner{DILU}(Acsr)

config = (; hardware = (backend=CPU(), workgroup=32))

XCALibre.Solve.update_preconditioner!(P,  nothing, config)

D_star = Diagonal(P.storage.D)
D_star_inv = Diagonal(1.0./P.storage.D)
L = UnitLowerTriangular(Acsc) - I
U = UnitUpperTriangular(Acsc) - I

PL = (D_star + L)*D_star_inv
PU = (D_star + U)

Pcsc = PL*PU
@test diag(Pcsc) ≈ diag(Acsc)
b = Pcsc*ones(n)

y = PL\b
x = PU\y

yDILU = zeros(n)
XCALibre.Solve.forward_substitution!(yDILU, P.storage, b)
@test yDILU ≈ y

xDILU = zeros(n)
XCALibre.Solve.backward_substitution!(xDILU, P.storage, yDILU)
@test xDILU ≈ x 

xLDIV = zeros(n)
XCALibre.Solve.ldiv!(xLDIV, P.storage, b)
@test xLDIV ≈ x

Acsr32 = sparsecsr([1, 2], [1, 2], Float32[2, 3], 2, 2)
P_jacobi = XCALibre.Solve.Preconditioner{Jacobi}(Acsr32)
P_norm_diagonal = XCALibre.Solve.Preconditioner{NormDiagonal}(Acsr32)

@test eltype(P_jacobi.storage.dinv) === Float32
@test eltype(P_norm_diagonal.storage) === Float32

# Jacobi finds each diagonal entry once, at construction; updates read it back
Aj = sparsecsr([1, 1, 2, 2, 3, 3], [1, 2, 1, 2, 2, 3], [4.0, -1.0, -1.0, -5.0, 2.0, 3.0], 3, 3)
Pj = XCALibre.Solve.Preconditioner{Jacobi}(Aj)
@test Pj.storage.diag_nz == [XCALibre.spindex(Aj.rowptr, Aj.colval, i, i) for i ∈ 1:3]
XCALibre.Solve.update_preconditioner!(Pj, nothing, (hardware=(backend=CPU(), workgroup=2),))
@test Pj.storage.dinv ≈ [1/4, 1/5, 1/3]
