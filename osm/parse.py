import json,glob,numpy as np
nodes={};ways={}
for f in glob.glob('tile_*.json'):
    for e in json.load(open(f,encoding='utf-8'))['elements']:
        if e['type']=='node': nodes[e['id']]=e
        elif e['type']=='way': ways[e['id']]=e
b=[]
for w in ways.values():
    t=w.get('tags',{})
    pts=[(nodes[n]['lat'],nodes[n]['lon']) for n in w['nodes'] if n in nodes]
    if not pts: continue
    if 'building' in t:
        p=np.array(pts); b.append([p[:,0].mean(),p[:,1].mean()])
    if 'historic' in t or 'castle' in str(t).lower() or 'beaufort' in str(t).lower():
        print('historic way',w['id'],{k:ascii(v) for k,v in t.items()},len(pts)); print(' ',[(round(a,5),round(c,5)) for a,c in pts])
for n in nodes.values():
    t=n.get('tags',{})
    if 'place' in t: print('place',t['place'],t.get('name:en') or ascii(t.get('name')),n['lat'],n['lon'])
    if 'historic' in t: print('historic node',{k:ascii(v) for k,v in t.items()},n['lat'],n['lon'])
b=np.array(b); np.save('buildings.npy',b); print(len(b),'buildings')
H,_,_=np.histogram2d(b[:,0],b[:,1],bins=[19,16],range=[[33.255,33.35],[35.485,35.565]])
for r in H[::-1]: print(' '.join(f'{int(v):4d}' for v in r))
