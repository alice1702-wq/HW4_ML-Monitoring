import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

def plot_all(windows,quality,groups,folder):
    folder.mkdir(parents=True,exist_ok=True)
    colors=["#4267ac","#607d8b","#da9b41","#9d5998","#cf5762"]
    names=list(windows)
    fig,ax=plt.subplots(1,2,figsize=(11,4))
    bins=np.arange(0,91,5)
    for name,color in zip(names,colors):
        ax[0].hist(windows[name].age.dropna(),bins=bins,density=True,histtype="step",linewidth=2,label=name,color=color)
    ax[0].set(xlabel="Age, years",ylabel="Density",title="Age distribution"); ax[0].legend(fontsize=8)
    ax[1].bar(names,quality.positive_rate,color=colors)
    ax[1].set(ylim=(0,1),ylabel="Share",title="Observed survival rate"); ax[1].tick_params(axis="x",rotation=25)
    fig.tight_layout(); fig.savefig(folder/"drift.png",dpi=160); plt.close(fig)
    ax=quality[["accuracy","precision","recall","f1","roc_auc"]].plot.bar(figsize=(11,4),rot=20,ylim=(0,1),ylabel="Metric")
    ax.axhline(quality.loc["baseline","f1"]-.05,color="black",linestyle="--",label="F1 alert threshold")
    ax.legend(ncol=3,fontsize=8); ax.figure.tight_layout(); ax.figure.savefig(folder/"quality.png",dpi=160); plt.close(ax.figure)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for metric,ax in zip(["selection_rate","TPR","FPR"],axes):
        groups[metric].unstack("sex").plot.bar(ax=ax,rot=25,ylim=(0,1),title=metric,color=["#ae607e","#4678ad"])
        ax.set_xlabel("")
    fig.tight_layout(); fig.savefig(folder/"fairness.png",dpi=160); plt.close(fig)
