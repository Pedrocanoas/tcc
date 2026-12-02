"""Figuras 4.2 (teste) e 4.3 (validação): diferença pareada contra o BLIP 384 congelado,
no estilo dos slides da defesa. Valores de historico_3conjuntos/tabela_final.md (branch qf72kd)."""
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({'font.family': 'Liberation Serif', 'font.size': 10})
cfg = ['BLIP 384 congelado\n(referência)', 'BLIP 384,\n2 camadas destravadas', 'BLIP 576,\ncongelado',
       'BLIP 576,\n2 camadas destravadas', 'BLIP-2,\nQ-Former e LoRA']
metr = ['Similaridade', 'F1 de palavras', 'Atributos', 'CIDEr-D']
D = {
 'teste': dict(ref=[0.48, 0.43, 0.25, 0.73], d=[
   [(0.001, -0.011, 0.014), (0.006, -0.006, 0.018), (-0.005, -0.019, 0.007), (0.028, -0.096, 0.171)],
   [(0.002, -0.015, 0.020), (0.002, -0.016, 0.021), (0.019, -0.025, 0.067), (0.006, -0.212, 0.226)],
   [(-0.002, -0.021, 0.018), (0.002, -0.018, 0.022), (0.021, -0.012, 0.052), (-0.105, -0.342, 0.124)],
   [(0.034, 0.015, 0.056), (0.039, 0.017, 0.062), (-0.011, -0.043, 0.023), (0.248, 0.024, 0.494)]]),
 'validacao': dict(ref=[0.47, 0.43, 0.24, 0.64], d=[
   [(0.003, -0.010, 0.016), (-0.007, -0.020, 0.006), (0.011, -0.005, 0.028), (-0.025, -0.105, 0.070)],
   [(0.018, -0.001, 0.036), (0.011, -0.010, 0.033), (0.026, -0.002, 0.055), (0.176, -0.001, 0.390)],
   [(0.018, 0.001, 0.035), (0.025, 0.005, 0.044), (0.020, -0.004, 0.045), (0.167, 0.012, 0.349)],
   [(0.042, 0.023, 0.061), (0.045, 0.021, 0.068), (0.056, 0.021, 0.091), (0.252, 0.085, 0.439)]]),
}
lims = [(-0.04, 0.08), (-0.04, 0.08), (-0.05, 0.10), (-0.4, 0.55)]
ticks = [[-0.04, 0, 0.04, 0.08], [-0.04, 0, 0.04, 0.08], [-0.05, 0, 0.05, 0.1], [-0.4, 0, 0.4]]
G, O, DG = '#32A041', '#E07B12', '#1C6928'; ink, ink2 = '#111111', '#555555'
def num(v, nd):
    s = f'{v:+.{nd}f}'.replace('.', ',').replace('-', '−')
    return s
def tick(t):
    s = f'{t:g}'.replace('.', ',').replace('-', '−'); return s
for key, dd in D.items():
    fig, axes = plt.subplots(1, 4, figsize=(6.3, 3.05), sharey=True, dpi=300)
    ys = list(range(5))[::-1]
    for k, ax in enumerate(axes):
        ax.axvline(0, color=ink, lw=0.9, zorder=1)
        ax.grid(axis='x', color='#e2e2e2', lw=0.6, zorder=0)
        nd = 2 if k == 3 else 3
        r = dd['ref'][k]
        ax.plot([0], [ys[0]], marker='D', ms=6, color=DG, zorder=4)
        ax.text(0, ys[0] + 0.3, f'{r:.2f}'.replace('.', ','), ha='center', va='bottom', fontsize=7.5, color=DG, fontweight='bold', bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'), zorder=5)
        for i in range(4):
            m, lo, hi = dd['d'][i][k]; y = ys[i + 1]
            sig = lo > 0 or hi < 0
            lw = 2.6 if sig else 1.5
            if lo < 0: ax.plot([lo, min(hi, 0)], [y, y], color=O, lw=lw, solid_capstyle='round', zorder=2)
            if hi > 0: ax.plot([max(lo, 0), hi], [y, y], color=G, lw=lw, solid_capstyle='round', zorder=2)
            c = G if m >= 0 else O
            ax.plot([m], [y], marker='o', ms=8.5 if sig else 6, color=c, mec='white', mew=0.8, zorder=3)
            v = round(m, nd)
            ax.text(m, y + 0.3, num(v, nd), ha='center', va='bottom', fontsize=7.5,
                    color=ink if sig else ink2, fontweight='bold' if sig else 'normal',
                    bbox=dict(boxstyle='square,pad=0.08', fc='white', ec='none'), zorder=5)
        ax.set_title(metr[k], fontsize=10.5, color=DG, fontweight='bold', pad=4, loc='left')
        ax.set_xlim(*lims[k]); ax.set_xticks(ticks[k]); ax.set_xticklabels([tick(t) for t in ticks[k]], fontsize=7.5, color=ink2)
        for s in ('top', 'right', 'left'): ax.spines[s].set_visible(False)
        ax.spines['bottom'].set_color('#bbbbbb')
        ax.tick_params(length=0); ax.set_ylim(-0.6, 4.75)
    axes[0].set_yticks(ys); axes[0].set_yticklabels(cfg, fontsize=8.3, color=ink)
    axes[0].get_yticklabels()[0].set_fontweight('bold')
    h = [Line2D([0], [0], marker='D', color=DG, lw=0, ms=5.5, label='Referência (valor absoluto)'),
         Line2D([0], [0], color=G, lw=2.6, marker='o', ms=7, mec='white', label='Acima da referência'),
         Line2D([0], [0], color=O, lw=2.6, marker='o', ms=7, mec='white', label='Abaixo da referência'),
         Line2D([0], [0], color='#888888', lw=1.5, marker='o', ms=5, mec='white', label='Traço fino: intervalo cruza o zero (empate)')]
    fig.legend(handles=h, loc='lower center', ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.01),
               handlelength=1.6, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.07, 1, 1), w_pad=0.9)
    fig.savefig(f'docs/monografia/banca/figura-diferencas-{key}.png', facecolor='white')
