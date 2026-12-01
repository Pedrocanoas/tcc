import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.image as mpimg
plt.rcParams.update({'font.family':'Liberation Serif','font.size':12})
P='/mnt/project-files/tcc/figuras/quadro41-exemplo%d-fotos.jpg'
fig,axs=plt.subplots(3,1,figsize=(7.2,9.6))
for i,a in enumerate(axs):
    a.imshow(mpimg.imread(P%(i+1))); a.axis('off')
    a.set_title('Exemplo %d'%(i+1),loc='left',fontsize=13,fontweight='bold')
fig.tight_layout(h_pad=0.6)
fig.savefig('figura-3.5-exemplos-conjunto-de-dados.jpg',dpi=220,pil_kwargs={'quality':88})
