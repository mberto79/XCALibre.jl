# NEW SECTION: kinematics of the velocity, read by the turbulence and energy models
@inline _S2(G) = 2*magsqr(symm(G)) # 2S:S, S = symm(∇U)
@inline _devS2(G) = 2*magsqr(dev(symm(G))) # 2 dev(S):dev(S), equal to 2∇U:dev(S)
@inline _kinetic(u) = magsqr(u)/2
