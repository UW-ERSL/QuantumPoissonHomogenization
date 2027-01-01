"""Periodic cell problem for k_eff, bilinear Q4 FEM on an N x N periodic grid
(same discretization as QuantumHomogenizationPoisson: 2x2 Gauss, element-wise k)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
Q=1/np.sqrt(3); XI=[(-1,-1),(1,-1),(1,1),(-1,1)]; GP=[(-Q,-Q),(Q,-Q),(Q,Q),(-Q,Q)]
CORN=[(0,0),(1,0),(1,1),(0,1)]
def Bmat(g):          # gradient wrt x on unit-size element (h scales out in 2D)
    r,s=GP[g]; B=np.zeros((2,4))
    for a,(xa,ya) in enumerate(XI):
        B[0,a]=xa*(1+ya*s)/2; B[1,a]=ya*(1+xa*r)/2
    return B
BS=[Bmat(g) for g in range(4)]; W=0.25           # Gauss weight in reference / 4 => unit-area element
KE=sum(W*B.T@B for B in BS)                       # 4x4 element stiffness (coef 1)
FE=sum(W*B.T for B in BS)                         # 4x2: int B^T dA
def conn(N):
    i,j=np.meshgrid(np.arange(N),np.arange(N),indexing='ij'); i=i.ravel(); j=j.ravel()
    return np.stack([((i+cx)%N)*N+(j+cy)%N for cx,cy in CORN],1)   # (N^2,4)
def keff(kcell, solver='lu'):
    """kcell: (N,N) element permeabilities (i along x). Returns 2x2 k_eff (area-averaged flux)."""
    N=kcell.shape[0]; k=kcell.ravel(); C=conn(N); n=N*N
    rows=np.repeat(C,4,1).ravel(); cols=np.tile(C,(1,4)).ravel()
    vals=(k[:,None,None]*KE[None]).ravel()
    K=sp.csc_matrix((vals,(rows,cols)),shape=(n,n))
    F=np.zeros((n,2))
    for d in range(2):
        np.add.at(F[:,d],C.ravel(),(-(k[:,None]*FE[None,:,d])).ravel())
    # pin node 0
    K=K[1:,1:]; F=F[1:]
    if solver=='lu':
        U=spla.splu(K.tocsc(),permc_spec='MMD_AT_PLUS_A',options=dict(SymmetricMode=True)).solve(F)
    else:
        import pyamg
        K=K.tocsr(); ml=pyamg.smoothed_aggregation_solver(K,symmetry='symmetric',max_coarse=500)
        U=np.zeros_like(F); its=[]
        for d in range(2):
            res=[]; U[:,d]=ml.solve(F[:,d],tol=1e-10,accel='cg',maxiter=500,residuals=res); its.append(len(res))
        keff.its=its
    U=np.vstack([np.zeros((1,2)),U])
    ke=np.zeros((2,2))
    for g,B in enumerate(BS):
        grad=np.einsum('ca,eak->eck',B,U[C])      # (n,2 comps,2 loads)
        flux=k[:,None,None]*(grad+np.eye(2)[None])
        ke+=W*flux.sum(0)
    return ke/n                                    # column d = mean flux for unit gradient e_d
