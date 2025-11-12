# -*- coding: utf-8 -*-
import numpy as np
import os 
os.chdir(r'C:\Users\anaik1\OneDrive - Delft University of Technology\PhD\Year 1\NS codes\heat_gen_AWE')
from AWEfns import AWEvals,Tanal
import matplotlib.pyplot as plt
from itertools import cycle
colors = cycle(['r', 'g', 'b']) #'k', 'm','r', 'g', 'b',
"""
To estimate the operating parameters of AWE for heat generation
"""
# x = np.linspace(1e-5,5e-3,100)
Larr   = np.linspace(100*10**-6,5*10**-3,100)
Tintarr= np.zeros_like(Larr)
iarr =-1*np.array([6,8,10])*10**3
# iarr = np.array([-1.5e3])
plt.figure()

for i in iarr:
    ind = 0
    for L in Larr:    
        # i          =-4*1e3 #A/m^2
        kel,eta,ibv= AWEvals(i)
        kel        = 27.1 #S/m
        Q          = i**2/kel
        # L          = 0.1*10**(-3)
        al         = L/2 #5*10**(-3)#L/2 #175*10**-6
        # L          = al + 0.5*10**-3 
        ks         = 72
        kl         = 0.58
        PI         = -0.249
        As         = 1 #active surface area in m^2
        C          = i*(eta+PI)
        Qt         = (eta+PI)*i*As + (L-al)*As*(i**2)/kel
        Qc         = (eta+PI)*i*As/(Qt)
        Qo         = (L-al)*As*(i**2)/kel/Qt
        # plt.plot(-i,Qo,'k.')
        # plt.plot(-i,Qc,'b.')
        # print('i,Qc,Qo=',i,Qc,Qo)
        dTmax    = -Q*(L**2 - al**2)/(2*kl) + Q*L*(L-al)/kl + (C-Q*al+Q*L)*al/ks
        dTint    = (C-Q*al+Q*L)*al/ks
        dv       = 298.15
        Tintarr[ind] = dTint
        ind +=  1

    plt.plot(Larr,Tintarr,'--',label='j= '+str(i)+r' $A/m^2$',color=next(colors))
    print('i,eta,pi,eta+Pi=',i,eta,PI,eta+PI)

plt.ylabel(r'$T(\alpha)- T_a$ (K)')
plt.xlabel('L (m)')
plt.legend()
# plt.savefig('Presentation/Talpha2.png',dpi=300)

#Plot analytical solution 
# Tan,xarr = Tanal(100,al,L,Q,ks,kl,dv,C)
# plt.plot(xarr[1:-1 ],Tan[1:-1]-dv,'r',label=r'L='+str(np.round(L*10**3,2))+' mm')
# print('dTmax,dTint=',dTmax,dTint)
# plt.xlabel(r'$z $ (m)')
# plt.ylabel(r'$T-T_a $ (K)')
# plt.legend()
# plt.tight_layout()
# plt.savefig('Presentation/profile5.png',dpi=300)
# plt.title('Temperatu')
# plt.plot(L,dTmax,'k.')

# print('dTmax, dTint=',dTmax,dTint)



