import json,numpy as np
d=json.load(open('buildings.json',encoding='utf-8'))['elements']
b=[e for e in d if e['type']!='node' and 'building' in e.get('tags',{})]
print(len(b),'buildings')
for e in d:
    t=e.get('tags',{})
    if e['type']=='node' and 'place' in t: print('place',t.get('place'),t.get('name:en') or t.get('int_name') or ascii(t.get('name')),e['lat'],e['lon'])
    if 'historic' in t: print('historic',t.get('historic'),t.get('name:en'),e.get('center'))
la=np.array([e['center']['lat'] for e in b]);lo=np.array([e['center']['lon'] for e in b])
H,_,_=np.histogram2d(la,lo,bins=[19,16],range=[[33.255,33.35],[35.485,35.565]])
for r in H[::-1]: print(' '.join(f'{int(v):4d}' for v in r))
