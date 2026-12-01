import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Serif'})
im=Image.open('/mnt/project-files/tcc/figuras/quadro41-exemplo1-fotos.jpg').convert('RGB')
W,H=im.size; cap=im.crop((30,25,int(W*0.31),H-25)); cw,ch=cap.size
FH=5.0; pw=FH*cw/ch; gap=0.25; bw=5.6; FW=pw+gap+bw
fig=plt.figure(figsize=(FW,FH)); DPI=fig.dpi
r=fig.canvas.get_renderer()
fs=float(__import__('sys').argv[1]); lh=fs*1.4/72; pad=0.16; lw=1.3; inner=lw/72
tw=bw-2*inner-2*(pad+0.05)
def width(s,**kw):
    t=fig.text(0,0,s,fontsize=fs,**kw); w=t.get_window_extent(r).width/DPI; t.remove(); return w
sp=width('a a')-width('aa')
def wrap(text,**kw):
    words=text.split(); lines=[]; cur=[]
    for w in words:
        if cur and width(' '.join(cur+[w]),**kw)>tw: lines.append(cur); cur=[w]
        else: cur.append(w)
    lines.append(cur); return lines
blocks=[('Legenda genérica, no estilo do Flickr30K e do COCO','“Uma mão segura um livro azul sobre modelagem com UML diante de uma parede clara.”','#eaf1fb','#2a6fd6'),
('Descrição do estado de conservação, escrita pelo vendedor','“Brochura. Muito bem conservado, com mínimos sinais de uso. Apresenta apenas um pequeno rabisco na capa, feito à caneta e bordas levemente amareladas, tanto na parte de cima como embaixo. Páginas claras e limpas. Sem anotações, sem carimbos, sem grifos. Foto original.”','#fdf0e9','#e8692e')]
ax=fig.add_axes([0,0,pw/FW,1]); ax.imshow(cap); ax.axis('off')
tx=fig.add_axes([(pw+gap)/FW,0,bw/FW,1]); tx.axis('off'); tx.set_xlim(0,bw); tx.set_ylim(0,FH)
tl=[wrap(t,fontweight='bold') for t,_,_,_ in blocks]
bl=[wrap(b) for _,b,_,_ in blocks]
cont=[len(a)*lh+0.10+len(b)*lh for a,b in zip(tl,bl)]
vgap=0.24
extra=(FH-2*inner-vgap-sum(cont)-4*pad)/2
print('extra',extra)
y=FH-inner; x0=pad+0.05
for (t,b,fc,ec),a,bb,c in zip(blocks,tl,bl,cont):
    h=c+2*pad+extra; y0=y-h
    tx.add_patch(FancyBboxPatch((inner,y0),bw-2*inner,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=lw))
    yy=y-pad-extra/2
    for L in a:
        tx.text(x0,yy,' '.join(L),fontweight='bold',va='top',fontsize=fs); yy-=lh
    yy-=0.10
    for i,L in enumerate(bb):
        if i==len(bb)-1 or len(L)==1:
            tx.text(x0,yy,' '.join(L),va='top',fontsize=fs)
        else:
            ws=[width(w) for w in L]; g=(tw-sum(ws))/(len(L)-1); xx=x0
            for w,wd in zip(L,ws):
                tx.text(xx,yy,w,va='top',fontsize=fs); xx+=wd+g
        yy-=lh
    y=y0-vgap
fig.savefig('figura-2.1-legenda-generica-x-conservacao.png',dpi=250)
print(FW,FH, 453/FW/72*fs)
