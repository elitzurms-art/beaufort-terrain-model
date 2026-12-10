import json,glob,gzip,numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
nodes={};ways={}
for f in glob.glob('tile_*.json'):
    for e in json.load(open(f,encoding='utf-8'))['elements']:
        if e['type']=='node': nodes[e['id']]=(e['lat'],e['lon'])
        elif e['type']=='way': ways[e['id']]=e
S,N,W,E=33.285,33.342,35.485,35.552
d=np.frombuffer(gzip.open('../dem/N33E035.hgt.gz','rb').read(),dtype='>i2').reshape(3601,3601).astype(float)
z=d[int(round((34-N)*3600)):int(round((34-S)*3600))+1,int(round((W-35)*3600)):int(round((E-35)*3600))+1]
fig,ax=plt.subplots(figsize=(13,12))
ax.imshow(LightSource(315,45).shade(z,cmap=plt.cm.gist_earth,vert_exag=0.05,blend_mode='soft'),extent=[W,E,S,N],aspect=1/np.cos(np.radians(33.3)))
col={'primary':'red','secondary':'orange','tertiary':'yellow','unclassified':'white','residential':'white','track':'gray','service':'gray','path':'gray'}
out=[]
for w in ways.values():
    t=w.get('tags',{})
    if 'highway' in t:
        p=np.array([nodes[n] for n in w['nodes'] if n in nodes])
        if len(p)<2 or p[:,0].max()<S or p[:,0].min()>N or p[:,1].max()<W or p[:,1].min()>E: continue
        h=t['highway']; ax.plot(p[:,1],p[:,0],color=col.get(h,'magenta'),lw=2.2 if h in('primary','secondary','tertiary') else .7)
        out.append(dict(id=w['id'],highway=h,name=t.get('name:en') or t.get('name'),nodes=w['nodes']))
        if h in('primary','secondary','tertiary'): ax.text(p[len(p)//2,1],p[len(p)//2,0],str(w['id'])[-4:],fontsize=7,color='k')
b=np.load('buildings.npy'); ax.plot(b[:,1],b[:,0],'k.',ms=1.5)
ax.plot(35.5177,33.3124,'m*',ms=14); ax.plot(35.5321,33.3246,'r^',ms=10)
ax.set_xlim(W,E);ax.set_ylim(S,N);ax.grid(alpha=.4)
fig.savefig('roads.png',dpi=80,bbox_inches='tight')
json.dump(dict(nodes={str(k):v for k,v in nodes.items()},ways=out),open('roads.json','w'))
import collections; print(collections.Counter(o['highway'] for o in out))
