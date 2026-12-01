import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg, textwrap
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({'font.family':'Liberation Serif','font.size':12})
from PIL import Image
im=Image.open('/mnt/project-files/tcc/figuras/quadro41-exemplo1-fotos.jpg').convert('RGB')
W,H=im.size; cap=im.crop((30,25,int(W*0.31),H-25))
fig=plt.figure(figsize=(9,4.6))
ax=fig.add_axes([0.0,0.03,0.30,0.94]); ax.imshow(cap); ax.axis('off')
tx=fig.add_axes([0.32,0,0.68,1]); tx.axis('off'); tx.set_xlim(0,1); tx.set_ylim(0,1)
def box(y0,h,title,body,fc,ec):
    tx.add_patch(FancyBboxPatch((0.02,y0),0.96,h,boxstyle='round,pad=0.01,rounding_size=0.02',fc=fc,ec=ec,lw=1.2))
    tx.text(0.05,y0+h-0.05,title,fontweight='bold',va='top',fontsize=12.5)
    tx.text(0.05,y0+h-0.15,'\n'.join(textwrap.wrap(body,68)),va='top',fontsize=12,linespacing=1.35)
box(0.66,0.26,'Legenda genérica, no estilo do Flickr30K e do COCO','“Uma mão segura um livro azul sobre modelagem com UML diante de uma parede clara.”','#eaf1fb','#2a6fd6')
box(0.16,0.44,'Descrição do estado de conservação, escrita pelo vendedor','“Brochura. Muito bem conservado, com mínimos sinais de uso. Apresenta apenas um pequeno rabisco na capa, feito à caneta e bordas levemente amareladas, tanto na parte de cima como embaixo. Páginas claras e limpas. Sem anotações, sem carimbos, sem grifos. Foto original.”','#fdf0e9','#e8692e')
fig.savefig('figura-2.1-legenda-generica-x-conservacao.png',dpi=250)
