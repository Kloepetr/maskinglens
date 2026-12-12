import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('summary');p.add_argument('scores');p.add_argument('--output',default='evaluation/figures');args=p.parse_args()
a=pd.read_csv(args.summary);s=pd.read_csv(args.scores);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
order=['baseline','agentic']; labels=['Baseline','Agentic']; g=a.groupby('architecture').mean(numeric_only=True).reindex(order); h=s.groupby('architecture').total_score.mean().reindex(order)*10
assert len(a)==len(s)==40 and not s.total_score.isna().any()
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150,'figure.facecolor':'#F8F7F3','axes.facecolor':'#F8F7F3','text.color':'#293B32','axes.labelcolor':'#293B32','xtick.color':'#293B32','ytick.color':'#293B32','axes.edgecolor':'#A4B0A2','grid.color':'#A4B0A2'})
def plot(name,title,groups,b,v,unit,limit=None,fmt='.1f'):
 from matplotlib.path import Path as MPath
 from matplotlib.patches import PathPatch
 fig,ax=plt.subplots(figsize=(11 if len(groups)>3 else 8,5.2)); x=list(range(len(groups))); w=.23; offset=.32
 ceiling=limit or max(max(b),max(v))*1.2
 ax.set_ylim(0,ceiling); ax.set_xlim(-.55,len(groups)-.45)
 for vals,shift,label in [(b,-offset,labels[0]),(v,offset,labels[1])]:
  bars=ax.bar([i+shift for i in x],vals,w,label=label,color={'Baseline':'#B5C5B0','Agentic':'#536B59'}[label]);ax.bar_label(bars,labels=[format(z,fmt) for z in vals],padding=4,fontsize=10)
 for i,(lo,hi) in enumerate(zip(b,v)):
  if abs(hi-lo)<1e-8: continue
  bottom,top=sorted((lo,hi)); mid=(bottom+top)/2; d=(top-bottom)/4; cx=i-.035; r=.045
  ax.hlines([lo,hi],[i-offset+w/2,cx],[cx,i+offset-w/2],color='#829481',linestyle=':',linewidth=.8)
  verts=[(cx,top),(cx+r,top),(cx+r,mid+d),(cx+2*r,mid),(cx+r,mid-d),(cx+r,bottom),(cx,bottom)]
  ax.add_patch(PathPatch(MPath(verts,[MPath.MOVETO]+[MPath.CURVE3]*6),fill=False,color='#536B59',lw=1.2))
  if '%' in unit: label=f'{hi-lo:+.2f}'.rstrip('0').rstrip('.')+'%'
  elif name=='04_retrieval_coverage': label=f'{(hi/lo-1)*100:+.0f}%'
  else: label=f'{hi/lo:.2f}×'
  ax.text(i+.055,mid,label,ha='left',va='center',fontsize=9,color='#293B32',bbox=dict(facecolor='#F8F7F3',edgecolor='none',pad=.5))
 ax.set_xticks(x,groups);ax.set_ylabel(unit);ax.set_title(title,loc='left',weight='bold',pad=16);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True)
 if '%' in unit: fig.text(.5,.015,'Difference labels show percentage-point changes, not relative percentages.',ha='center',fontsize=8,color='#536B59')
 fig.tight_layout(rect=(0,.045,1,1));fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
plot('01_answer_quality','Human-evaluated answer quality',['Overall'],[h.iloc[0]],[h.iloc[1]],'Rubric score (%)',110)
cats=['factual_retrieval','research_synthesis','cross_study_comparison','population_reasoning','insufficient_evidence']; t=s.pivot_table(index='category',columns='architecture',values='total_score').reindex(cats)*10
plot('02_category_quality','Answer quality by question category',['Factual\nretrieval','Research\nsynthesis','Cross-study\ncomparison','Population\nreasoning','Insufficient\nevidence'],t.baseline,t.agentic,'Rubric score (%)',115)
plot('03_grounding_vs_quality','Automated grounding and human answer quality',['Claim support','Human rubric score'],[g.claim_support_rate.iloc[0]*100,h.iloc[0]],[g.claim_support_rate.iloc[1]*100,h.iloc[1]],'Score (%)',115)
plot('04_retrieval_coverage','Retrieved evidence coverage',['Unique chunks','Unique sources'],[g.unique_chunks.iloc[0],g.unique_sources.iloc[0]],[g.unique_chunks.iloc[1],g.unique_sources.iloc[1]],'Mean count per question')
plot('05a_tokens','LLM token consumption',['Total tokens'],[g.total_tokens.iloc[0]],[g.total_tokens.iloc[1]],'Mean tokens per question',fmt=',.0f')
plot('05b_latency','Response latency',['Total response time'],[g.total_time.iloc[0]],[g.total_time.iloc[1]],'Mean seconds per question',fmt='.2f')
