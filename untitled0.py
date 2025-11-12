# -*- coding: utf-8 -*-
"""
Created on Tue Jul 29 16:04:22 2025

@author: anaik1
"""
import numpy as np 
import matplotlib.pyplot as plt 
import os 
os.chdir(r'C:\Users\anaik1\OneDrive - Delft University of Technology\PhD\Year 1\NS codes\heat_gen_AWE')
from sdf import sdarc2,sdfcomp4

n    = 100 #total no of points including ghost cells
L    = 1
dx   = L/(n-2)
x    = np.linspace(-(L/2)-dx/2,(L/2)+dx/2,n)
y    = x 
X,Y  = np.meshgrid(x,y,indexing = 'ij')

xc,yc= 0,0.01*L
R    = 0.1*L
Rf   = 0.5*R
toff = np.arcsin(Rf/(R+Rf))

ts   = np.pi+toff 
te   = 2*np.pi-toff
xl,yl= xc+R*np.cos(ts),yc+R*np.sin(ts)
xr,yr= xc+R*np.cos(te),yc+R*np.sin(te)

theta = np.mod(np.arctan2(Y-yc,X-xc),2*np.pi)
dl,dr = np.hypot(X-xl,Y-yl),np.hypot(X-xr,Y-yr)
dedge = np.minimum(dl,dr)
df1    = np.where(((theta<=te)&(theta>=ts)),abs(np.hypot(X-xc,Y-yc)-R),dedge)

xc2,yc2 = xc-(R+Rf)*np.cos(toff),yc-Rf
ts2     = toff
te2     = np.pi/2
xl2,yl2 = xc2+Rf*np.cos(ts2) , yc2+Rf*np.sin(ts2)
xr2,yr2 = xc2+Rf*np.cos(te2) , yc2+Rf*np.sin(te2)
 
theta2  = np.mod(np.arctan2(Y-yc2,X-xc2),2*np.pi)
dl2,dr2 = np.hypot(X-xl2,Y-yl2) , np.hypot(X-xr2,Y-yr2)
dedge2  = np.minimum(dl2,dr2)
df2     = np.where(((theta2>=ts2)&(theta2<=te2)),abs(np.hypot(X-xc2,Y-yc2)-Rf),dedge2)

usdf,sgn = sdfcomp4(X,Y,xc,yc,R,Rf) #np.minimum(df1,df2)
# plt.contourf(X,Y,sgn[3,:,:],levels=100)
plt.contourf(X,Y,usdf*sgn,levels=100)
plt.colorbar()


