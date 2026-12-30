import cv2,numpy as np,os
from PIL import Image
I='/home/claude/cavg/img/';O='/home/claude/cavernicola/img/';os.makedirs(O,exist_ok=True)
hx=lambda c:np.array([int(c[i:i+2],16) for i in(1,3,5)],np.float32)/255
L=lambda k,m='RGBA':np.asarray(Image.open(I+k+'.png').convert(m),np.float32)/255
def oc(d,a,S,k):
    o=np.zeros_like(d)
    for s,w in S:
        b=cv2.GaussianBlur(d*a,(0,0),s)/np.maximum(cv2.GaussianBlur(a,(0,0),s),1e-3);o+=w*np.clip((b-d)*k-.03,0,1)
    return cv2.GaussianBlur(np.clip(o,0,1),(0,0),1)
def color(c,sat=1.18,con=.35,g=1.0):
    c=np.clip(c,0,1)**g;l=c.mean(-1,keepdims=True);c=np.clip(l+(c-l)*sat,0,1);return c*(1-con)+c*c*(3-2*c)*con
def guarda(n,k,q=86):
    n=np.clip(n,0,1).astype(np.float32)
    if n.shape[2]==4: # el color se extiende un poco bajo el borde transparente
        a=n[...,3];w=cv2.GaussianBlur(a,(0,0),2);b=np.dstack([cv2.GaussianBlur(n[...,i]*a,(0,0),2) for i in range(3)])/np.maximum(w,1e-3)[...,None];n[...,:3]=np.where(a[...,None]>.02,n[...,:3],b)
    Image.fromarray((n*255+.5).astype(np.uint8)).save(O+k+'.webp',quality=q,method=6)
def luzde(n,k,c,a=1.,s=6):
    q=L('+'+k);q=q[...,0]*q[...,3];h=np.clip(q*.35+cv2.GaussianBlur(q,(0,0),s)*.9+cv2.GaussianBlur(q,(0,0),s*3)*.5,0,1)[...,None]*a
    n[...,:3]=1-(1-n[...,:3])*(1-h*hx(c));return n
def ao(k,sat=1.25,con=.4,g=1.2,f=.6,t=(1,1,1),fr=1):
    n=L(k).copy();d=L('_'+k)[...,0];o=oc(d,(n[...,3]>.5).astype(np.float32),[(2.2,.6),(7,.8)],9);n[...,:3]*=1-f*o[...,None]*np.array([.85,1,1.05]);n[...,:3]=np.clip(color(n[...,:3],sat,con,g)*np.array(t),0,1);return n
# personajes
for k,g in(('rap',1.15),('rex',1.1),('tri',1.2),('mam',1.35),('sie',1.15),('pte',1.15),('mur',1.0)):guarda(ao(k,1.2,.45,g),k,88)
for k in('palm','hele','arbj','arbu','esta','crad','hues','cost','acac','hier','term','arbs','toco','huev','cofc','lanz','garr'):guarda(ao(k,1.3,.4,{'crad':1.5,'hues':1.5,'cost':1.5,'hier':1.4}.get(k,1.3)),k,84)
for k,c in(('seta','#b06aff'),('cris','#58b8ff'),('laro','#ff6a20'),('obro','#ff6a20'),('pl','#ff8a40')):
    n=ao(k,1.5 if k=='cris' else 1.3,.4,1.9 if k=='cris' else 1.35);guarda(luzde(n,k,c,.5 if k in('pl','cris') else .7),k,86)
guarda(luzde(ao('volc',1.2,.4,1.2),'volc','#ff6a20',.8,8),'volc',82)
for k in('arma','bolf'):
    n=L(k).copy();n[...,:3]=color(n[...,:3],1.35,.35,1.35 if k=='arma' else 1.5);guarda(n,k,88)
# suelos sin costura
for i in range(4):
    n=ao(f'g{i}',[.92,.85,.95,1.1][i],.35,1.2)
    if i in(1,3):n=luzde(n,f'g{i}',['','#58b8ff','','#ff6a20'][i],.6)
    w=1440;b=240;t=np.linspace(0,1,b)[None,:,None];o=n[:,:w].copy();o[:,:b]=n[:,w:w+b]*(1-t)+n[:,:b]*t;y=np.arange(o.shape[0])/o.shape[0];o[...,:3]*=(1-.42*np.clip((y-.22)/.78,0,1))[:,None,None];guarda(o,f'g{i}',84)
# fondos
def ruido(w,h,s,seed,e=1):
    r=np.random.default_rng(seed);o=np.zeros((h,w),np.float32);a=1
    for i in range(6):
        g=r.random((max(2,int(h/s*e*2**i)),max(2,int(w/s*2**i)))).astype(np.float32);o+=a*cv2.resize(g,(w,h),interpolation=cv2.INTER_CUBIC);a*=.5
    return (o-o.min())/(o.max()-o.min())
W,H=1600,900;yy,xx=np.mgrid[0:H,0:W].astype(np.float32);Y0=[165,150,150,120];H2=697;t=yy/H
SOL=[(.70,.20),(.5,.05),(.27,.46),(.553,.23)];CS=['#fff6cf','#cfc2ff','#ffe9a8','#ff9a4a'];NI=['#dff3cf','#9a90ea','#ffdf9c','#c0584a'];R0=[260,300,300,230]
for i in range(4):
    im=L(f'L{i}','RGB');ma=cv2.GaussianBlur(L(f'=L{i}','L'),(0,0),.7);dp=L(f'_L{i}','L')
    if i==1:ma=ma*0
    G=lambda q:color(q,[1.3,1.25,1.25,1.25][i],.35,[1.15,.85,1.12,1.1][i])
    c0=G(im);c=G(im*(1-.5*(oc(dp,1-ma,[(3,.7),(7,.5)],7)*np.clip(1.4-dp*0,0,1))[...,None]))
    sx,sy=SOL[i][0]*W,SOL[i][1]*H;d=np.hypot(xx-sx,yy-sy);cs=hx(CS[i])
    nb=ruido(W,H,360,i+5,2.6);nb=np.clip((nb-[.52,1,.55,.45][i])*[3.4,0,3.2,2.6][i],0,1)*np.clip((.60-t)*4,0,1)*[.85,0,.6,.75][i];bo=np.clip((cv2.GaussianBlur(nb,(0,0),16)-cv2.GaussianBlur(nb,(0,0),4))*3+.15,0,1)[...,None]
    cn=hx(['#ffffff','#ffffff','#ffd9a0','#5a3044'][i])*(.86+.2*ruido(W,H,140,31))[...,None]+bo*cs*[.2,0,.35,.75][i]
    sky=c0*(1-nb[...,None])+np.clip(cn,0,1)*nb[...,None]
    if i==2:
        m=1/(1+np.exp((d-52)/1.8));sky=sky*(1-m[...,None])+m[...,None]*hx('#fffbe0')
    sky=1-(1-np.clip(sky,0,1))*(1-(np.exp(-(d/R0[i])**1.1)*[.55,0,.75,.6][i])[...,None]*cs);c=c*(1-ma[...,None])+sky*ma[...,None]
    if i in(1,3):
        q=L(f'+L{i}','L');h=np.clip(cv2.GaussianBlur(q,(0,0),6)*.45+cv2.GaussianBlur(q,(0,0),26)*.8,0,1)[...,None];c=1-(1-np.clip(c,0,1))*(1-h*hx(['','#6aa0ff','','#ff6a24'][i])*.7)
    # humo del volcán
    if i==3:
        hu=ruido(W,H,150,77);cxh=sx+(sy-yy)*.45+np.sin(yy/60)*18;an=26+np.clip(sy-yy,0,900)*.42;k=np.clip(1.25-np.abs(xx-cxh)/an+(hu-.5)*1.5,0,1)*(yy<sy+6)*np.clip((sy+10-yy)/22,0,1);cal=np.exp(-np.clip(sy-yy,0,900)/70)[...,None];c=c*(1-k[...,None]*.85)+k[...,None]*.85*((hx('#4a2c3a')*(.7+.7*hu)[...,None])*(1-cal)+cal*hx('#ff8a3a'))
    # profundidad suavizada y bruma
    c=cv2.GaussianBlur(np.clip(c,0,1).astype(np.float32),(0,0),1.1);w=np.clip((yy/H-.60)/.14,0,1)[...,None];c=c*(1-w)+cv2.GaussianBlur(c,(0,0),3.0)*w
    ban=.5+.9*ruido(W,H,420,20+i);nv=np.clip((np.exp(-((t-.66)/.07)**2)*[.42,.30,.34,.30][i]+np.clip((t-.72)*3,0,1)*[.30,.25,.22,.25][i])*ban,0,.75)[...,None];c=c*(1-nv)+nv*hx(NI[i])
    # rayos
    ray=((np.ones_like(d) if i==1 else ma*(1-nb*.8))*np.exp(-(d/[420,520,420,10][i])**1.3)).astype(np.float32)
    for k in range(7):
        z=1+.62/2**k;ray=(ray+cv2.warpAffine(ray,np.float32([[z,0,sx*(1-z)],[0,z,sy*(1-z)]]),(W,H)))/2
    q=np.random.default_rng(i).random(720).astype(np.float32);n=cv2.GaussianBlur(np.tile(q,3)[None],(0,0),5)[0][720:1440];n=(n-n.min())/(n.max()-n.min());an=((np.arctan2(yy-sy,xx-sx)+np.pi)/(2*np.pi)*719).astype(int);ray=cv2.GaussianBlur(ray*(.3+1.0*n[an]),(0,0),2.2);c=1-(1-c)*(1-np.clip(ray*[.34,.40,.30,0][i],0,.7)[...,None]*cs)
    l=c.mean(-1,keepdims=True);c=l+(c-l)*1.06;c=c*.9+.05*hx(NI[i])+.02;c+=(np.random.default_rng(1).random((H,W,1))-.5)/255;guarda(c[Y0[i]:Y0[i]+H2],f'fondo{i}',82)
    f=ao(f'M{i}',1.2,.3,1.2)
    if i in(1,3):f=luzde(f,f'M{i}',['','#58a8ff','','#ff6a20'][i],.6)
    hz=[.30,.30,.30,.26][i];f[...,:3]=f[...,:3]*(1-hz)+hz*hx(NI[i]);p=f.copy();p[...,:3]*=p[...,3:];p=cv2.GaussianBlur(p,(0,0),1.6);p[...,:3]/=np.maximum(p[...,3:],1e-3);guarda(p,f'cerca{i}',78)
# héroe
def her(k):return np.asarray(Image.open(I+k+'.png'),np.float32)/255
def pone(fr,im,e,ax,ay,X,Y,rot=0):
    M=cv2.getRotationMatrix2D((ax,ay),rot,e);M[0,2]+=X-ax;M[1,2]+=Y-ay;q=im.copy();q[...,:3]*=q[...,3:];b=cv2.GaussianBlur(q,(0,0),.42/e)
    r=cv2.warpAffine(b,M,(fr.shape[1],fr.shape[0]),flags=cv2.INTER_LINEAR);fr[:]=r+fr*(1-r[...,3:]);return fr
CW,CH,CX,CY=272,208,120,202
def cel(f):
    z=np.zeros((CH,CW,4),np.float32);f(z);z[...,:3]/=np.maximum(z[...,3:],1e-3);z[...,:3]=color(z[...,:3],1.1,.15,.95);return z
F=[cel(lambda z:pone(z,her('h_idle'),.172,350,1022,CX+6,CY)),*[cel(lambda z,i=i:pone(z,her(f'h_run{i}'),.268,60+275,40+572+2,CX,CY)) for i in range(8)],
   cel(lambda z:pone(z,her('h_jump'),.268,250,560,CX,CY)),cel(lambda z:pone(z,her('h_jump'),.268,250,560,CX,CY,-9)),
   cel(lambda z:pone(z,her('h_atk'),.262,300,548,CX-16,CY,7)),cel(lambda z:pone(z,her('h_atk'),.262,300,548,CX,CY,-2))]
guarda(np.concatenate(F,1),'heroe',90)
def gran(k,e,b):
    im=her(k)[b[1]:b[3],b[0]:b[2]];z=np.zeros((int(im.shape[0]*e),int(im.shape[1]*e),4),np.float32);pone(z,im,e,0,0,0,0);z[...,:3]/=np.maximum(z[...,3:],1e-3);z[...,:3]=color(z[...,:3],1.1,.15,.95);return z
guarda(gran('h_idle',.5,(0,0,695,1034)),'h_idle',88);guarda(gran('h_win',.5,(0,0,640,1062)),'h_win',88)
os.system(f'du -ch {O}*.webp | sort -h | tail -16');import json
json.dump({f[:-5]:Image.open(O+f).size for f in sorted(os.listdir(O))},open('/tmp/a/tam.json','w'));print(open('/tmp/a/tam.json').read())
