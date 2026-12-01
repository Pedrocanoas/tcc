import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, textwrap
from matplotlib.patches import FancyBboxPatch
from PIL import Image
plt.rcParams.update({'font.family':'Liberation Serif'})
im=Image.open('/mnt/project-files/tcc/figuras/quadro41-exemplo1-fotos.jpg').convert('RGB')
W,H=im.size; cap=im.crop((30,25,int(W*0.31),H-25)); cw,ch=cap.size
FH=4.2                      # altura da figura (pol.)
pw=FH*cw/ch                 # largura da foto para ocupar toda a altura
gap=0.25; bw=5.6            # espaço e largura das caixas (pol.)
FW=pw+gap+bw
fig=plt.figure(figsize=(FW,FH))
ax=fig.add_axes([0,0,pw/FW,1]); ax.imshow(cap); ax.axis('off')
tx=fig.add_axes([(pw+gap)/FW,0,bw/FW,1]); tx.axis('off'); tx.set_xlim(0,bw); tx.set_ylim(0,FH)
fs=12; lh=fs*1.38/72        # altura de linha em pol.
pad=0.16; lw=1.3
blocks=[('Legenda genérica, no estilo do Flickr30K e do COCO','“Uma mão segura um livro azul sobre modelagem com UML diante de uma parede clara.”','#eaf1fb','#2a6fd6'),
('Descrição do estado de conservação, escrita pelo vendedor','“Brochura. Muito bem conservado, com mínimos sinais de uso. Apresenta apenas um pequeno rabisco na capa, feito à caneta e bordas levemente amareladas, tanto na parte de cima como embaixo. Páginas claras e limpas. Sem anotações, sem carimbos, sem grifos. Foto original.”','#fdf0e9','#e8692e')]
wrapped=[textwrap.wrap(b,60) for _,b,_,_ in blocks]
heights=[2*pad+lh*1.1+0.12+len(w)*lh for w in wrapped]
inner=lw/72
vgap=0.28
extra=(FH-2*inner-vgap-sum(heights))/2
heights=[h+extra for h in heights]
y=FH-inner
for (t,b,fc,ec),w,h in zip(blocks,wrapped,heights):
    y0=y-h
    tx.add_patch(FancyBboxPatch((inner,y0),bw-2*inner,h,boxstyle='round,pad=0,rounding_size=0.08',fc=fc,ec=ec,lw=lw))
    off=(h-(2*pad+lh*1.1+0.12+len(w)*lh))/2
    tx.text(pad+0.05,y-pad-off,t,fontweight='bold',va='top',fontsize=fs+0.5)
    tx.text(pad+0.05,y-pad-off-lh*1.1-0.12,'\n'.join(w),va='top',fontsize=fs,linespacing=1.38)
    y=y0-vgap
fig.savefig('figura-2.1-legenda-generica-x-conservacao.png',dpi=250)
print(FW,FH)
