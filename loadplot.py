# -*- coding: utf-8 -*-
"""
Load presaved results
"""
import numpy as np
import os 
os.chdir(r'C:\Users\anaik1\OneDrive - Delft University of Technology\PhD\Year 1\NS codes\heat_gen_AWE\Group_Meeting')
import matplotlib.pyplot as plt

data = np.load('results/rounded_5.npz')
X    = data['X']
Y    = data['Y']
phi  = data['phi']
phel = data['phel']
kel  = data['kel']
n    = data['n']
dx   = data['dx']
dv   = data['dv']
nv   = data['nv']
soln = data['soln']
bp   = data['bp']
bm   = data['bm']
phel[phi<0] = 0  #to prevent weird plotting artefacts
#%% 
##Temperature
plt.figure()
plt.contour(X[1:-1,1: -1]*1e6,Y[1:-1,1:-1]*1e6,soln[1:-1,1:-1]-dv[1],levels=80,cmap='coolwarm') #levels=levels1*maxtemp
plt.colorbar()
plt.contour(X[1:-1,1: -1]*1e6, Y[1:-1,1: -1]*1e6, phi[1:-1,1: -1], levels=[0], colors='black',linestyles='dotted')  
plt.ylabel(r'z $( \mu m)$')
plt.xlabel(r'x $( \mu m)$')
plt.title(r'$T$ - $T_a$  ( K )')
plt.savefig('meeting_oct/Temp_round1.png',dpi=300)
plt.show()
##electric potential
plt.figure()
plt.contour(X[1:-1,1: -1]*1e6,Y[1:-1,1:-1]*1e6,phel[1:-1,1:-1],levels=50) # levels=levels2*maxcol1
plt.colorbar()
plt.contour(X[1:-1,1: -1]*1e6, Y[1:-1,1: -1]*1e6, phi[1:-1,1: -1], levels=[0], colors='black',linestyles='dotted') 
# plt.quiver(X[1:-1,1: -1]*1e6, Y[1:-1,1: -1]*1e6, ) 
plt.ylabel(r'z $( \mu m)$')
plt.xlabel(r'x $( \mu m)$')
plt.title(r'Electric potential (V)')
plt.savefig('meeting_oct/phi_round1.png',dpi=300)
# plt.show()
