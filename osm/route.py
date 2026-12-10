import json,sys,numpy as np
sys.path.insert(0,'C:/3D')
import make_beaufort_stl as m
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import dijkstra
dem=m.load_dem('C:/3D/dem/N33E035.hgt.gz')
pr,pc=m.trace_river(dem)
rlat=m.LAT_S+pr/3600; rlon=m.LON_W+pc/3600
R=json.load(open('roads.json'))
nodes={int(k):v for k,v in R['nodes'].items()}
ids={}
def nid(n): return ids.setdefault(n,len(ids))
kx=111320*np.cos(np.radians(33.31)); ky=110950
r=[];c=[];w=[]
for wy in R['ways']:
    if wy['highway'] in('footway','steps'): continue
    ns=[n for n in wy['nodes'] if n in nodes]
    for a,b in zip(ns,ns[1:]):
        d=np.hypot((nodes[a][0]-nodes[b][0])*ky,(nodes[a][1]-nodes[b][1])*kx)
        r+=[nid(a),nid(b)];c+=[nid(b),nid(a)];w+=[d,d]
G=coo_matrix((w,(r,c)),shape=(len(ids),)*2).tocsr()
inv={v:k for k,v in ids.items()}
P=np.array([nodes[inv[i]] for i in range(len(ids))])
def near(lat,lon): return int(np.argmin(np.hypot((P[:,0]-lat)*ky,(P[:,1]-lon)*kx)))
src=near(33.3124,35.5177)
dist,pred=dijkstra(G,indices=src,return_predecessors=True)
# distance of each road node to river
dr=np.min(np.hypot((P[:,0,None]-rlat[None])*ky,(P[:,1,None]-rlon[None])*kx),axis=1)
cand=np.where((dr<120)&np.isfinite(dist))[0]
print('candidates',len(cand))
for i in cand[np.argsort(dist[cand])][:40]: print(round(P[i,0],4),round(P[i,1],4),int(dist[i]),int(dr[i]))
best=cand[np.argmin(dist[cand])]
path=[best]
while path[-1]!=src: path.append(pred[path[-1]])
np.save('route.npy',P[path]); print(len(path),'pts; river end',P[best])
print('--- east of 35.505')
e=np.where((P[:,1]>35.505)&np.isfinite(dist)&(P[:,0]>33.297))[0]
for i in e[np.argsort(dr[e])][:12]: print(round(P[i,0],4),round(P[i,1],4),'route',int(dist[i]),'to river',int(dr[i]))
print('--- unreachable near river')
u=np.where((dr<150)&~np.isfinite(dist))[0]
for i in u[:30]: print(round(P[i,0],4),round(P[i,1],4),int(dr[i]))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(12,10))
ax.contourf(np.linspace(m.LON_W,m.LON_E,dem.shape[1]),np.linspace(m.LAT_S,m.LAT_N,dem.shape[0]),dem,20,cmap='gist_earth')
for wy in R['ways']:
    p=np.array([nodes[n] for n in wy['nodes'] if n in nodes]); ax.plot(p[:,1],p[:,0],'w-',lw=.6)
ax.plot(rlon,rlat,'c-',lw=2); rt=np.load('route.npy'); ax.plot(rt[:,1],rt[:,0],'r-',lw=2)
ax.set_xlim(m.LON_W,m.LON_E);ax.set_ylim(m.LAT_S,m.LAT_N);ax.set_aspect(1/np.cos(np.radians(33.3)))
fig.savefig('route.png',dpi=80,bbox_inches='tight')
