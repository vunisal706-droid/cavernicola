import cv2,numpy as np,math
from PIL import Image
def pol(sh,P):
    m=np.zeros(sh[:2],np.uint8);cv2.fillPoly(m,[np.array(P,np.int32)],1);return m
def carga(n):a=np.load(f'img/{n}.npy').astype(np.float32);return a[...,:3].copy(),a[...,3].astype(np.uint8)
def sat(c):return c.max(-1)-c.min(-1)
def limpia(c,m,e=2):
    # quita el borde blanco: se encoge la máscara y el color del borde se toma de dentro
    k=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*e+1,)*2);d=cv2.erode(cv2.copyMakeBorder(m,4,4,4,4,cv2.BORDER_CONSTANT),k)[4:-4,4:-4]
    w=cv2.GaussianBlur(d.astype(np.float32),(0,0),2.5);b=np.dstack([cv2.GaussianBlur(c[...,i]*d,(0,0),2.5) for i in range(3)])/np.maximum(w,1e-3)[...,None]
    c2=np.where(d[...,None]>0,c,np.where(w[...,None]>.003,b,c));al=cv2.GaussianBlur(d.astype(np.float32),(0,0),.8);return np.dstack([c2*al[...,None],al])  # premultiplicado
def leopardo(c,P,no=[]):
    m=pol(c.shape,P)
    for q in no:m&=1-pol(c.shape,q)
    s=sat(c);v=c.max(-1);w=np.clip((.17-s)/.06,0,1)*cv2.GaussianBlur(m.astype(np.float32),(0,0),1.5)
    t=np.clip((v-.12)/.68,0,1)[...,None];osc=np.array([.24,.13,.07]);med=np.array([.80,.50,.14]);cl=np.array([.97,.76,.32])
    n=np.where(t<.45,osc+(med-osc)*(t/.45)**1.2,med+(cl-med)*np.clip((t-.45)/.55,0,1));return c*(1-w[...,None])+n*w[...,None]
S={}
# quieto
c,m=carga('idle');q,lb,st,_=cv2.connectedComponentsWithStats(((sat(c)<.06)&(c.min(-1)>.74)&(m>0)).astype(np.uint8))
for i in range(1,q):
    if st[i,4]>9000:m[cv2.dilate((lb==i).astype(np.uint8),np.ones((3,3)))>0]=0
pt=[(63,11),(108,75),(137,148),(157,228),(140,272),(40,300),(16,246),(26,190),(21,168),(30,100)]
z=np.zeros_like(m);z[:300,:178]=1;m=np.where(z>0,pol(c.shape,pt)|(m&pol(c.shape,[(45,285),(140,270),(140,300),(40,300)])),m).astype(np.uint8)
y=np.arange(m.shape[0])[:,None];m[(y>965)&(sat(c)<.07)&(c.min(-1)>.45)]=0
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));q,lb,st,_=cv2.connectedComponentsWithStats(m);m=(lb==1+st[1:,4].argmax()).astype(np.uint8)
c=leopardo(c,[(285,425),(330,440),(445,430),(480,520),(505,560),(520,770),(460,790),(400,815),(360,815),(240,770),(262,600)],[[(300,440),(330,430),(350,500),(395,485),(395,440),(300,425)],[(235,590),(300,585),(300,660),(350,715),(340,745),(300,740)],[(365,595),(395,595),(395,635),(362,635)]])
S['idle']=limpia(c,m)
# victoria
c,m=carga('win');pt=[(490,10),(480,68),(462,120),(430,171),(394,186),(330,215),(330,150),(342,146),(344,107),(388,68),(428,38)]
z=np.zeros_like(m);z[:200,330:]=1;m=np.where(z>0,(m&pol(c.shape,[(330,0),(330,200),(394,190),(390,150),(342,120),(330,118)]))*0|pol(c.shape,pt)|(m&pol(c.shape,[(330,146),(400,120),(394,192),(330,200)])),m).astype(np.uint8)
y=np.arange(m.shape[0])[:,None];x=np.arange(m.shape[1])[None];m[(y>985)&(x>345)&(sat(c)<.07)&(c.min(-1)>.45)]=0
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
c=leopardo(c,[(290,580),(320,590),(400,580),(440,650),(450,700),(470,850),(400,880),(330,880),(200,790),(270,740),(275,680)],[[(300,560),(340,650),(385,620),(385,560)],[(245,695),(300,695),(340,790),(330,820),(290,810)],[(350,718),(372,718),(372,746),(350,746)],[(398,700),(480,690),(510,820),(400,790)]])
S['win']=limpia(c,m)
# ataque
c,m=carga('atk');pt=[(498,190),(520,167),(545,164),(580,156),(615,155),(658,158),(633,185),(600,214),(582,221),(550,242),(520,235),(498,236)]
z=np.zeros_like(m);z[125:182,440:]=1;z[182:,505:]=1;m=np.where(z>0,pol(c.shape,pt),m).astype(np.uint8)
m=cv2.morphologyEx(m,cv2.MORPH_OPEN,np.ones((3,3),np.uint8));S['atk']=limpia(c,m)
# salto
c,m=carga('jump');S['jump']=limpia(c,m)
# carrera
c,m=carga('run');m|=pol(c.shape,[(455,390),(486,380),(533,401),(552,416),(586,446),(537,455),(505,455),(464,449),(446,428)])
g=((c.min(-1)>.86)&(sat(c)<.06)).astype(np.uint8);h=np.zeros_like(m);h[290:330,185:260]=1;h[410:435,205:240]=1;m[cv2.dilate(g&h,np.ones((3,3),np.uint8))>0]=0
hem=[(181,382),(205,394),(199,417),(236,418),(222,434),(252,442),(281,421),(298,403),(304,413),(315,396),(332,403),(347,413),(341,396)]
low=pol(c.shape,[(0,378),(181,378)]+hem+[(362,398),(384,425),(384,455),(470,480),(470,594),(0,594)])
cuerpo=limpia(c,m&(1-low));FULL=limpia(c,m)
musl=limpia(c,m&pol(c.shape,[(282,421),(298,403),(304,413),(315,396),(332,403),(350,414),(358,440),(362,470),(316,482),(312,452)]),1)
esp=limpia(c,m&pol(c.shape,[(318,474),(345,462),(384,448),(392,500),(412,508),(460,485),(460,525),(430,560),(385,585),(350,580),(338,545),(305,508),(308,480)]))
def over(d,s):d[:]=s+d*(1-s[...,3:])
def gira(im,piv,ang,dst,W,H,k=1):
    M=cv2.getRotationMatrix2D(piv,ang,k);M[0,2]+=dst[0]-piv[0];M[1,2]+=dst[1]-piv[1];return cv2.warpAffine(im,M,(W,H),flags=cv2.INTER_AREA)
OX,OY=60,40;W,H=720,720;HIP=np.array([292,398.]);KN=np.array([340,452.]);Lm=62
def pierna(fr,phi,dx,osc):
    A=10+40*math.sin(phi);fl=14+78*max(0,math.cos(phi))**1.1;B=A-fl
    hip=HIP+[OX+dx,OY];a=math.radians(A);kn=hip+[Lm*math.sin(a),Lm*math.cos(a)]
    L=np.zeros((H,W,4),np.float32)
    t=np.zeros((H,W,3),np.float32);mm=np.zeros((H,W),np.float32);
    cv2.line(mm,tuple(int(v) for v in hip),tuple(int(v) for v in kn),1,54,cv2.LINE_AA);t[:]=(.36,.18,.12);over(L,np.dstack([t*mm[...,None],mm]))
    mm[:]=0;cv2.line(mm,tuple(int(v) for v in hip),tuple(int(v) for v in kn),1,48,cv2.LINE_AA);t[:]=(.86,.55,.40);over(L,np.dstack([t*mm[...,None],mm]))
    mm=cv2.GaussianBlur(np.roll(mm,(-10,12),(0,1)),(0,0),7)*L[...,3];L[...,:3]+= (np.array([.95,.67,.51])-np.array([.86,.55,.40]))*np.clip(mm,0,1)[...,None]
    over(L,gira(musl,tuple(KN),(A-41),kn,W,H))
    over(L,gira(esp,(343.,460.),(B-11),kn,W,H));
    if osc!=1:L[...,:3]*=np.array([osc,osc*.97,osc*.98])
    over(fr,L);return kn,B
def carrera(i,n=8):
    ph=2*math.pi*i/n;fr=np.zeros((H,W,4),np.float32);pierna(fr,ph+math.pi,-8,.74);pierna(fr,ph,6,1)
    # capa ondeando
    yy,xx=np.mgrid[0:cuerpo.shape[0],0:cuerpo.shape[1]].astype(np.float32);k=np.clip((215-xx)/170,0,1)*np.clip((262-yy)/25,0,1);dy=k*11*np.sin(ph*2+xx/38);cu=cv2.remap(cuerpo,xx,yy+dy,cv2.INTER_LINEAR)
    over(fr,gira(cu,tuple(HIP),1.6*math.sin(ph*2),HIP+[OX,OY],W,H));return fr
def sal(im,n):Image.fromarray((np.dstack([np.clip(im[...,:3]/np.maximum(im[...,3:],1e-4),0,1),im[...,3]])*255+.5).astype(np.uint8)).save(n)
if __name__=='__main__':
    for k,v in S.items():sal(v,f'img/h_{k}.png');print(k,v.shape)
    R=[carrera(i) for i in range(8)]
    # apoyo: el pie más bajo de cada fotograma marca el suelo, con un poco de vuelo
    for i,r in enumerate(R):sal(r,f'img/h_run{i}.png');ys=np.where(r[...,3].max(1)>.5)[0];print(i,ys.max(),end=' ')
    T=[(S['idle'],.42),(S['atk'],.7),(S['jump'],.7),(S['win'],.42)]+[(r,.5) for r in R];C=[cv2.resize(a,None,fx=k,fy=k,interpolation=cv2.INTER_AREA) for a,k in T]
    out=np.zeros((2*470,1990,3),np.float32)+np.array([.35,.6,.4]);x=yb=0
    for j,q in enumerate(C):
        if j==4:x=0;yb=470
        if j>=4:q=q[:,30:330];
        h,w=q.shape[:2];h=min(h,470);out[yb:yb+h,x:x+w]=q[:h,:,:3]+out[yb:yb+h,x:x+w]*(1-q[:h,:,3:]);x+=(w+10) if j<4 else 235
        if j>=4 and x>1600:pass
    Image.fromarray((np.clip(out,0,1)*255).astype(np.uint8)).save('/tmp/a/h.png')
