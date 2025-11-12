# -*- coding: utf-8 -*-
'Automatic extrapolation based on sign of bp-bm'
'Curvature calculation is automated and safety added for alpha computation'
import os 
import numpy as np 
import matplotlib.pyplot as plt 
os.chdir(r'C:\Users\anaik1\OneDrive - Delft University of Technology\PhD\Year 1\NS codes\heat_gen_AWE')
from IIMfns import irregfl,idxfn,proj,Sfn,Cij,sysmatIIM,extrapol2,edgeid,assemble_B,IIM_schur,qanjfn
from IIMfns import kapinterp,extrap_stencils_pos,extrap_stencils_neg,projdebug,IIM_schur2
from VPfns  import chi_smooth,sysmatVP,rhsVP_ND,sdfbump,cdcalc,bcval,bc_el,bc_T,qcalc,sdfbump2,sdfbump3,sdf_bump
from AWEfns import AWEvals,Tanal
from scipy.sparse.linalg import spsolve 
from scipy.sparse import bmat, eye, csc_matrix
import matplotlib.colors as colors
from sdf import sdfcomp1,sdfcomp2,sdarc,sdseg,sdarc2,sdseg2,sdfcomp4,larc1,larc4
from plotting import contours1,contours2
facarr    = np.array([0])#np.array([0.05,0.1,0.2,0.3,0.4]) #0.1,0.2,0.3,0.4,0.5,0.6 #1,0.5,0.25,
# fac       = 1
llim,ulim = 500,1000  
for fac in facarr:
    n    = 800 #total no of points including ghost cells
    bm   = 72   #thermal conductivity of phi<0
    bp   = 0.58 #thermal conductivity of phi>0
    # jump= 0
    L    = 10**(-4)
    dx   = L/(n-2)
    x    = np.linspace(-(L/2)-dx/2,(L/2)+dx/2,n)
    y    = x 
    bj   = bp-bm
    X,Y  = np.meshgrid(x,y,indexing = 'ij')
    offs = 5e-6 #0.01*10**(-4) #offset to prevent mesh alignment
    R    = round(0.08*L + offs, 6)
    Rf   = fac*R
    x0,y0= (0,-(0+offs)) #0
    toff = np.arcsin(Rf/(R+Rf)) #(np.pi/4)*fac
    ts   = np.pi+toff
    te   = 2*np.pi-toff
    # usdf,phi = sdfcomp4(X,Y,x0,y0,R,Rf) #np.minimum(df1,df2)
    # phi,usdf  = sdfcomp1(X,Y,x0,y0,R,ts,te)
    phi = Y-y0
    # phi = sdfcomp2(X,Y,x0,y0,R,ts,te)
    plt.figure()
    plt.contour(X[:,:],Y[:,:],phi[:,:].T,levels=60,cmap='coolwarm')
    plt.colorbar()
    plt.contour(X[1:-1,1: -1],Y[1:-1,1: -1],phi[1:-1,1: -1].T,levels=[0],colors='black') #,linestyles='dotted'
    plt.xlabel('z (m)')
    plt.ylabel('x (m)')
    plt.title(r'signed distance fn')
    plt.show()
    lelec = L #larc1(x0,y0,R,ts,te,L)  #perimeter of the electrode surface
    # lelec = larc4(x0,y0,Rf,R,ts,te,toff,X,L) #cross check once more!!!
    #%
    fmat    = irregfl(phi,n)
    matind  = idxfn(n) 
    #Volume Penalization params:
    gi         = -10*10**3               #BV current density, A/m^2
    kel,eta,ibv= AWEvals(gi)    #Overpotential, Electrical conductivity, BV current den.
    kel        = 27.1 #S/m, 1M KOH
    dv,nv      = bcval(kel,lelec,L,gi,fac*0)          #Boundary condition values 
    jump       = -(eta-0.249)*gi       #Overpotential heating
    etaN       = 1e-07  #Penalization parameter
    nsm        = 1      #Number of smear cells
    #Volume Penalization
    chi     = chi_smooth(phi,dx,nsm)
    keff    = kel*(1-chi)+etaN*(chi)
    f       = rhsVP_ND(n,gi,phi,chi,dx)
    A,rhs   = sysmatVP(n,dx,matind,keff,dv[0],nv[0],f)
    solnvec = spsolve(A,rhs)
    phel    = np.zeros_like(phi)
    for i in range(1, n-1):
        for j in range(1, n-1):
            phel[i, j] = solnvec[matind[i, j]]
    phel  = bc_el(phel,dv[0],nv[0],n,dx,kel)
    ix,iy = cdcalc(phel,phi,kel,n,dx)
    Q     = (ix**2 + iy**2)/kel
    ##Immersed Interface method
    nx,ny,xs,ys,alp,kapc= proj(n,dx,phi,X,Y) #projdebug(R,X,Y,phi,rad)
    kapint              = kapinterp(n,kapc,x,y,fmat,xs,ys)
    f                   = np.where(phi>0,-Q/bp,-Q/bm)
    S                   = Sfn(phi)
    fj                  = -(gi**2)/(kel*bp)
    ##IIM stuff
    E_id,N_id,npsi = edgeid(phi,n,fmat)
    if(bj<0):
        st_nodes,i_owner,j_owner = extrap_stencils_pos(n,phi,E_id,N_id,npsi)
    else:
        st_nodes,i_owner,j_owner = extrap_stencils_neg(n,phi,E_id,N_id,npsi)
    M_list    = extrapol2(x,y,st_nodes,i_owner,j_owner,npsi,xs,ys,nx,ny)
    
    B = assemble_B(n,npsi,matind,M_list,st_nodes)
    # A, rhs = IIM_schur2(n,matind,-Q,dx,S,kapint,fmat,fj,dv[1],nv[1]) #test bc
    # solnvec = spsolve(A,rhs) #test bc
    A,E,rhs = IIM_schur(n,matind,f,dx,S,alp,kapint,fmat,fj,E_id,N_id,npsi,dv[1],nv[1],bp)
    lam   = bm/(bp-bm) if bj < 0 else bp/(bp-bm)
    
    B_sparse = csc_matrix(B) 
    block_mat = bmat([
    [A,         E],
    [B_sparse, lam * eye(npsi, format='csc')]
        ], format='csc')
    
    rhs_total = np.concatenate([rhs, np.ones(npsi)*jump/(bj)])
    sol_total = spsolve(block_mat, rhs_total)
    
    solnvec = sol_total[:(n-2)**2]
    soln    = np.zeros_like(phi)
    for i in range(1, n-1):
        for j in range(1, n-1):
            soln[i, j] = solnvec[matind[i, j]]
    soln    = bc_T(soln,dv[1],nv[1],n,dx,bp)
    qx,qy   = qcalc(soln,phi,bm,bp,n,dx)
    cden       = np.hypot(ix,iy)
    gx,gy      = cdcalc(phel,abs(phi),1,n,dx) #gradient of potential
    if fac==facarr[0]: #fixing colorbar across plots
        maxcol1 = np.max(phel)
        # maxcol2 = np.max(phel[llim:ulim,llim:ulim])
        # mincol2 = np.min(phel[llim:ulim,llim:ulim])
        maxtemp = np.max(soln)-dv[1]
        maxcden = np.max(cden)
    levels2 = (np.linspace(0, 1, 60))** 2 #scale this with maxval of contour before plotting
    levels1     = np.linspace(0, 1, 60)
    
    # contours1(X,Y,phi,phel,cden,ix,iy,facarr,fac,maxcol1,phel_level)
    # contours2(X,Y,gx,gy,phel,phi,n,dx,facarr,fac,ulim,llim,maxcol2,mincol2)
    # np.savez('Group_Meeting/results/rounded_'+str(np.argmax(facarr/fac==1)+1)+'.npz',X=X,Y=Y,phi=phi,phel=phel,kel=kel,n=n,dx=dx,dv=dv,nv=nv,soln=soln,bp=bp,bm=bm)
    plt.figure()
    plt.contourf(X[1:-1,1: -1]+L/2,Y[1:-1,1:-1]+L/2,soln[1:-1,1:-1].T-dv[1],levels=levels1*maxtemp,cmap='coolwarm')
    plt.colorbar()
    plt.contour(X[1:-1,1: -1]+L/2, Y[1:-1,1: -1]+L/2, phi[1:-1,1: -1].T, levels=[0], colors='black',linestyles='dotted')  
    plt.xlabel('z (m)')
    plt.ylabel('x (m)')
    plt.title(r'$T$ - $T_a$  ( K )')
    # plt.savefig(r'Group_Meeting/rounded/Temp_dep_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    plt.show()
    plt.figure()
    plt.contourf(X[1:-1,1: -1]+L/2,Y[1:-1,1:-1]+L/2,phel[1:-1,1:-1].T,levels=levels1*maxcol1) # ,vmax=maxcol,vmin=0,levels=phel_level
    plt.colorbar()
    plt.contour(X[1:-1,1: -1]+L/2, Y[1:-1,1: -1]+L/2, phi[1:-1,1: -1].T, levels=[0], colors='black',linestyles='dotted')  
    plt.xlabel('z (m)')
    plt.ylabel('x (m)')
    plt.title(r'Electric potential contour (V)')
    # plt.savefig(r'Group_Meeting/rounded/phi_dep_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    plt.show()
    plt.figure()
    # plt.contourf(X[1:-1,1:-1]+L/2,Y[1:-1,1:-1]+L/2,cden[1:-1,1:-1].T,levels=200,vmax=maxcden/2,vmin=0) #levels1*maxcden
    plt.colorbar()
    plt.xlabel('z (m)')
    plt.ylabel('x (m)')
    plt.title(r'Current density magnitude $(\; A/m^2 \; )$')
    # plt.savefig(r'Group_Meeting/rounded/cden_dep_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    plt.show()
    # plt.figure()
    # plt.contourf(X[1:-1,1:-1]+L/2,Y[1:-1,1:-1]+L/2,ix[1:-1,1:-1].T,levels=60,cmap='coolwarm')
    # plt.colorbar()
    # plt.xlabel('z (m)')
    # plt.ylabel('x (m)')
    # plt.title(r'Current density x component $(\; A/m^2 \; )$')
    # # plt.savefig(r'rounded_plots/cdenx_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    # plt.figure()
    # plt.contourf(X[1:-1,1:-1]+L/2,Y[1:-1,1:-1]+L/2,iy[1:-1,1:-1].T,levels=60,cmap='coolwarm')
    # plt.colorbar()
    # plt.xlabel('z (m)')
    # plt.ylabel('x (m)')
    # plt.title(r'Current density z component $(\; A/m^2 \; )$')
    # plt.savefig(r'rounded_plots/cdenz_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    # plt.figure()
    # plt.contourf(X[1:-1,1:-1]+L/2,Y[1:-1,1:-1]+L/2,Q[1:-1,1:-1].T,levels=50)
    # plt.colorbar()
    # plt.xlabel('z (m)')
    # plt.ylabel('x (m)')
    # plt.title(r'Ohmic heating rate $(\; W/m^3 \; )$')
    ## plt.savefig(r'bump_diag_plot/Qohm_'+str(np.argmax(facarr/fac==1)+1)+'.png',dpi=300)
    # del phi,fmat,matind,chi,keff,A,rhs,solnvec,phel,ix,iy,Q
    # del nx,ny,xs,ys,alp,kapc,kapint,S,E_id,N_id,st_nodes,i_owner,j_owner,M_list,B,E,B_sparse,rhs_total,sol_total,soln,qx,qy,cden
    
    #remove after troubleshooting
    al       = round(y0+0.5*L,6)
    Tan,xarr = Tanal(n,al,L,Q,bm,bp,dv[1],-jump)
    plt.figure()
    plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
    plt.plot(xarr[1:-1]-0.5*L,Tan[1:-1],'b-',label='Analytical') #Tan,xarr = Tanal(100,al,L,Q,ks,kl,dv,C)
    plt.plot(x[1:-1],soln[n//2,1:-1],'r--',label='Numerical') 
    plt.title('Validation') 
    plt.ylabel('T')
    plt.xlabel('y')
    plt.legend()


#%% Validation wrt analytical solution
'Use this to validate the case for a flat plate, where the phi=Y-y0'

# n = 30
al       = round(y0+0.5*L,6)
Tan,xarr = Tanal(n,al,L,Q,bm,bp,dv[1],-jump)
plt.figure()
plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
plt.plot(xarr[1:-1]-0.5*L,Tan[1:-1],'b-',label='Analytical') #Tan,xarr = Tanal(100,al,L,Q,ks,kl,dv,C)
plt.plot(x[1:-1],soln[n//2,1:-1],'r--',label='Numerical') 
plt.title('Validation') 
plt.ylabel('T')
plt.xlabel('y')
plt.legend()
# plt.plot(xarr[1:-1],Tan[1:-1])
#%%
plt.figure()
plt.ticklabel_format(style='sci', axis='x', scilimits=(0, 0))
plt.ticklabel_format(style='sci', axis='y', scilimits=(0, 0))
# plt.plot(x[1:-1],soln[n//2,1:-1])
# cden = np.hypot(ix,iy)**2/kel#/1e12
# qden = np.hypot(qx,qy)
# cden= soln-dv[1]
# plt.contourf(X[1:-1,1: -1]+L/2,Y[1:-1,1:-1]+L/2,soln[1:-1,1:-1].T-dv[1],levels=50,cmap='coolwarm')
# plt.colorbar()
# plt.contourf(X,Y,phi.T,levels=40)#,cmap='coolwarm'
# plt.colorbar()
# plt.contour(X[1:-1,1: -1]+L/2, Y[1:-1,1: -1]+L/2, phi[1:-1,1: -1].T, levels=[0], colors='black',linestyles='dotted')  
# plt.contourf(X[1:-1,1:-1],Y[1:-1,1:-1],phel[1:-1,1:-1].T,levels=20)
# plt.contourf(X[1:-1,1:-1],Y[1:-1,1:-1],qden[1:-1,1:-1].T,levels=50)
# plt.streamplot(x,y,ix,iy,density=1)
# plt.title(r'$T$ - $T_a$  ( K )')

# plt.contourf(X[1:-1,1:-1], Y[1:-1,1:-1],
#               (Q[1:-1,1:-1] + 1e-20).T,  # avoid log(0)
#               levels=50,
#                 norm=colors.LogNorm(vmin=1e-16, vmax=np.max(cden)))

plt.xlabel('z (m)')
plt.ylabel('x (m)')
# plt.title(r'Current density magnitude $(\; A/m^2 \; )$')
# plt.title(r'Ohmic heating rate $(\; W/m^3 \; )$')
plt.colorbar()
# plt.savefig('Presentation/bumps.png',dpi=300)
#%% Alternate ways of plotting
qui = 9
gx,gy = cdcalc(phel,abs(phi),1,n,dx)
plt.contourf(X, Y, phel, levels=60, cmap='coolwarm')
plt.colorbar(label='Electric potential (V)')
plt.quiver(X[::qui, ::qui], Y[::qui, ::qui], gx[::qui, ::qui], gy[::qui, ::qui],scale=4e4, color='black', width=0.002) #
# plt.savefig('field.png',dpi=300)
#%% Params optimized for n=1500
llim = 500
ulim = 1000
qui  = 20
gx,gy = cdcalc(phel,abs(phi),1,n,dx)
xpl = X[llim:ulim,llim:ulim]
ypl = Y[llim:ulim,llim:ulim]
fld = phel[llim:ulim,llim:ulim]
fldx= gx[llim:ulim,llim:ulim]
fldy= gy[llim:ulim,llim:ulim]
fldp= phi[llim:ulim,llim:ulim]
g = 6
plt.figure()
plt.gca().set_aspect('equal', adjustable='box')
plt.contourf(xpl, ypl, fld, levels=100, cmap='PuOr') #BrBG
plt.colorbar()
plt.contour(xpl, ypl, fldp,levels=[0],colors='white',linestyles='dotted',linewidths=1) #BrBG
plt.quiver(xpl[::g,::g],ypl[::g,::g], fldx[::g,::g], fldy[::g,::g],scale=2.5e4, color='black', width=0.002)
# plt.title('') #
plt.savefig('field2.png',dpi=300)