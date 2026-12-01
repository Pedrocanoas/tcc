import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'Liberation Serif','font.size':12,'axes.formatter.use_locale':False})
import matplotlib.ticker as tk
B='#2a6fd6'; O='#e8692e'
e=np.arange(1,21)
fig,axs=plt.subplots(1,3,figsize=(9.2,3.3),sharey=True)
# subajuste: ambas altas, proximas, quase planas
tr=1.75+0.35*np.exp(-e/6); va=1.85+0.3*np.exp(-e/6)
axs[0].plot(e,tr,'--',color=B,lw=2); axs[0].plot(e,va,'-',color=O,lw=2)
axs[0].set_title('Subajuste (underfitting)',style='normal')
# ajuste adequado
tr=0.55+1.5*np.exp(-e/3.5); va=0.75+1.35*np.exp(-e/3.5)
axs[1].plot(e,tr,'--',color=B,lw=2); axs[1].plot(e,va,'-',color=O,lw=2)
axs[1].set_title('Ajuste adequado')
# sobreajuste
tr=0.05+2.0*np.exp(-e/2.6); va=1.25+0.85*np.exp(-e/1.3)+0.012*np.clip(e-3,0,None)**1.5
axs[2].plot(e,tr,'--',color=B,lw=2); axs[2].plot(e,va,'-',color=O,lw=2)
m=np.argmin(va); axs[2].plot(e[m],va[m],'o',color=O,ms=7)
axs[2].annotate('melhor ponto:\nparada antecipada\nguarda estes pesos',xy=(e[m],va[m]),xytext=(9,0.75),fontsize=10.5,arrowprops=dict(arrowstyle='->',color='0.3'))
axs[2].set_title('Sobreajuste (overfitting)')
for a in axs:
    a.set_xlabel('Época'); a.set_ylim(0,2.3); a.set_xticks([1,5,10,15,20])
    a.spines[['top','right']].set_visible(False); a.grid(axis='y',color='0.9')
axs[0].set_ylabel('Perda')
axs[0].yaxis.set_major_formatter(tk.FuncFormatter(lambda v,p: ('%.1f'%v).replace('.',',')))
from matplotlib.lines import Line2D
fig.legend([Line2D([],[],ls='--',color=B,lw=2),Line2D([],[],color=O,lw=2)],['treino','validação'],loc='lower center',ncol=2,frameon=False,bbox_to_anchor=(0.5,-0.02))
fig.tight_layout(rect=(0,0.08,1,1))
fig.savefig('figura-2.3-ajuste-subajuste-sobreajuste.png',dpi=250)
