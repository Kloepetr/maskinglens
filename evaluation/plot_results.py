import argparse
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
p=argparse.ArgumentParser();p.add_argument('summary');p.add_argument('scores');p.add_argument('--output',default='evaluation/figures');args=p.parse_args()
a=pd.read_csv(args.summary);s=pd.read_csv(args.scores);out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
order=['baseline','agentic']; labels=['Baseline','Agentic']; g=a.groupby('architecture').mean(numeric_only=True).reindex(order); h=s.groupby('architecture').total_score.mean().reindex(order)*10
assert len(a)==len(s)==40 and not s.total_score.isna().any()
plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
def plot(name,title,groups,b,v,unit,limit=None,fmt='.1f'):
 fig,ax=plt.subplots(figsize=(8,4.8)); x=list(range(len(groups))); w=.34
 for vals,offset,label in [(b,-w/2,labels[0]),(v,w/2,labels[1])]:
  bars=ax.bar([i+offset for i in x],vals,w,label=label);ax.bar_label(bars,labels=[format(z,fmt) for z in vals],padding=4,fontsize=10)
 ax.set_xticks(x,groups);ax.set_ylabel(unit);ax.set_title(title,loc='left',weight='bold',pad=16);ax.legend(frameon=False,loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2);ax.set_ylim(0,limit or max(max(b),max(v))*1.2);ax.grid(axis='y',alpha=.15);ax.set_axisbelow(True);fig.tight_layout();fig.savefig(out/(name+'.png'),dpi=300,bbox_inches='tight');fig.savefig(out/(name+'.svg'),bbox_inches='tight');plt.close(fig)
plot('01_answer_quality','Human-evaluated answer quality',['Overall'],[h.iloc[0]],[h.iloc[1]],'Rubric score (%)',110)
cats=['factual_retrieval','research_synthesis','cross_study_comparison','population_reasoning','insufficient_evidence']; t=s.pivot_table(index='category',columns='architecture',values='total_score').reindex(cats)*10
plot('02_category_quality','Answer quality by question category',['Factual\nretrieval','Research\nsynthesis','Cross-study\ncomparison','Population\nreasoning','Insufficient\nevidence'],t.baseline,t.agentic,'Rubric score (%)',115)
plot('03_grounding_vs_quality','Automated grounding and human answer quality',['Claim support','Human rubric score'],[g.claim_support_rate.iloc[0]*100,h.iloc[0]],[g.claim_support_rate.iloc[1]*100,h.iloc[1]],'Score (%)',115)
plot('04_retrieval_coverage','Retrieved evidence coverage',['Unique chunks','Unique sources'],[g.unique_chunks.iloc[0],g.unique_sources.iloc[0]],[g.unique_chunks.iloc[1],g.unique_sources.iloc[1]],'Mean count per question')
plot('05a_tokens','LLM token consumption',['Total tokens'],[g.total_tokens.iloc[0]],[g.total_tokens.iloc[1]],'Mean tokens per question',fmt=',.0f')
plot('05b_latency','Response latency',['Total response time'],[g.total_time.iloc[0]],[g.total_time.iloc[1]],'Mean seconds per question',fmt='.2f')
