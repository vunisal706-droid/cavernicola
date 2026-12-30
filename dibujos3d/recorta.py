import cv2,numpy as np
from PIL import Image
I=Image.open('/mnt/user-data/uploads/981b4329-image.jpg').convert('RGB');print(I.size);k=I.width/2576
B={'idle':(60,215,755,1265),'run':(730,60,1330,655),'jump':(1350,55,1870,645),'atk':(730,770,1400,1330),'win':(1860,215,2500,1290)}
C=[]
for n,b in B.items():
    a=np.asarray(I.crop([int(v*k) for v in b]),np.float32)/255;mx=a.max(-1);mn=a.min(-1);s=mx-mn
    g=cv2.GaussianBlur(a,(0,0),1.0);gs=g.max(-1)-g.min(-1);bg=((gs<.055)&(g.min(-1)>.60)).astype(np.uint8)
    # conectado con el borde
    h,w=bg.shape;q,lb=cv2.connectedComponents(bg,connectivity=4);bor=np.unique(np.r_[lb[0],lb[-1],lb[:,0],lb[:,-1]]);out=np.isin(lb,bor[bor>0])
    fg=(~out).astype(np.uint8);q,lb,st,_=cv2.connectedComponentsWithStats(fg);big=np.isin(lb,[i for i in range(1,q) if st[i,4]>(6000 if n!='win' else 1500)]);fg=big.astype(np.uint8)
    # huecos cerrados con color de fondo
    q,lb,st,_=cv2.connectedComponentsWithStats((bg&fg).astype(np.uint8));
    H=[(i,st[i].tolist()) for i in range(1,q) if st[i,4]>250];print(n,a.shape,H)
    np.save(f'img/{n}.npy',np.dstack([a,fg]))
    vis=a*fg[...,None]+np.array([1,0,1])*(1-fg[...,None]);C.append(Image.fromarray((vis*255).astype(np.uint8)).resize((int(w*600/h),600)))
W=sum(c.width+6 for c in C);S=Image.new('RGB',(W,600));x=0
for c in C:S.paste(c,(x,0));x+=c.width+6
S.save('/tmp/a/rec.png')
