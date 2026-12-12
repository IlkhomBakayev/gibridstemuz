import json, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
plt.rcParams['font.family']='DejaVu Serif'
NAVY='#2b3a4e'; LB='#e8eef7'; MB='#b8cce4'; YEL='#f5d76e'; GRN='#d9f0e3'; ORG='#fde3cf'
def box(ax,x,y,w,h,txt,fc='white',fs=10,bold=False,ls='-'):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.002,rounding_size=0.08',fc=fc,ec=NAVY,lw=1.6,ls=ls))
    ax.text(x+w/2,y+h/2,txt,ha='center',va='center',fontsize=fs,fontweight='bold' if bold else 'normal',color='#1a1a1a',linespacing=1.25)
def arr(ax,x1,y1,x2,y2,cs='arc3'):
    ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=13,color=NAVY,lw=1.4,connectionstyle=cs))
# ---------- Figure 2: architecture ----------
fig,ax=plt.subplots(figsize=(10,10.6)); ax.set_xlim(0,10); ax.set_ylim(0.7,11.2); ax.axis('off')
x0=0.75; W=5.8; cx=x0+W/2; FS=9
box(ax,x0,10.45,W,0.5,'Input sentence  w$_1$ … w$_n$','white',FS)
box(ax,x0,9.7,W,0.5,'Pre-normalisation (NFC, lower case, apostrophe variants)',LB,FS)
box(ax,x0,8.95,W,0.5,'Tokenisation + structural type  τ(w) ∈ {w$_s$, w$_c$, w$_p$, w$_r$}',LB,FS)
arr(ax,cx,10.45,cx,10.2); arr(ax,cx,9.7,cx,9.45)
pw=1.25; gap=(W-4*pw)/3
for i,n in enumerate(['StemWS','StemWC','StemWP','StemWR']):
    px=x0+i*(pw+gap); box(ax,px,7.75,pw,0.5,n,YEL,9.5,True)
    arr(ax,cx,8.95,px+pw/2,8.25); arr(ax,px+pw/2,7.75,cx,7.15)
box(ax,x0,6.65,W,0.5,'Candidate lattice  L(w) = {(s, p, α)}: stem, POS, affix chain',MB,FS,True)
box(ax,x0,5.65,W,0.6,'Morphophonological restoration Φ⁻¹\n(R1 g→k, gʻ→q;  R2 elided vowel;  R5 pronominal n)',GRN,FS)
box(ax,x0,4.75,W,0.5,'Morphotactic check (slot template, allomorph conditions)',GRN,FS)
hw=W/2-0.08
box(ax,x0,3.65,hw,0.7,'Lexicon validation\ncheck(s, D)',GRN,FS)
box(ax,x0+W/2+0.08,3.65,hw,0.7,'PAV: paradigm-attested\nvalidation of OOV (new)',ORG,FS,True)
box(ax,x0,2.65,W,0.6,'Sentence-level disambiguation\n(averaged perceptron + Viterbi over lattices)',GRN,FS)
arr(ax,cx,6.65,cx,6.25); arr(ax,cx,5.65,cx,5.25)
for xx in (x0+W/4,x0+3*W/4): arr(ax,xx,4.75,xx,4.35); arr(ax,xx,3.65,xx,3.25)
ow=(W-0.45)/4
for i,t in enumerate(['Normal stem\n(IR)','Lemma + POS','UD lemma\nμ$_{UD}$','Derivational\nhistory h(w)']):
    px=x0+i*(ow+0.15); box(ax,px,1.55,ow,0.65,t,'white' if i<3 else ORG,8.6,True); arr(ax,cx,2.65,px+ow/2,2.2)
ax.text(cx,1.05,'o‘qituvchilarimiz → o‘qituvchi / o‘qituvchi (N) / o‘qi(V)+t(V)+uvchi(N)\nshahrida → shahar / shahar (N)       o‘qiyapti → o‘qi / o‘qimoq (V)',ha='center',va='center',fontsize=8.3,style='italic',color='#333')
# stage brackets on the left
for (y1,y2,lab) in [(7.7,8.3,'A'),(2.6,6.3,'B'),(1.5,2.25,'C')]:
    ax.plot([0.42,0.42],[y1,y2],color=NAVY,lw=2); ax.text(0.2,(y1+y2)/2,lab,fontsize=12,fontweight='bold',color=NAVY,va='center',ha='center')
# knowledge base
kx=7.0; kw=2.85
ax.add_patch(FancyBboxPatch((kx-0.15,1.35),kw+0.3,8.1,boxstyle='round,pad=0.002,rounding_size=0.1',fc='#f7f9fc',ec=NAVY,lw=1.4,ls='--'))
ax.text(kx+kw/2,9.1,'Knowledge base',ha='center',fontsize=10.5,fontweight='bold')
kb=[(7.6,'Affix inventory: 132 forms,\n21 classes, slots, conditions','white',8.0),
    (5.55,'Alternation rule table Φ⁻¹',GRN,5.95),
    (4.55,'Lexicon D (MorphoDb)\n82,015 entries + POS','white',4.0),
    (3.55,'Paradigm statistics from\nLeipzig corpora (11.5 M tok.)',ORG,4.0),
    (2.6,'Learned weights (UzUDT-train)','#d9f0e3',2.95),
    (1.5,'UzDeriChains: 7,819\nderivational histories',ORG,None)]
for y,t,fc,ty in kb:
    h=0.8 if '\n' in t else 0.55
    box(ax,kx,y,kw,h,t,fc,8.6)
    if ty is not None: arr(ax,kx,y+h/2,x0+W+0.03,ty)
    else: arr(ax,kx,y+h/2,x0+W+0.03,1.88)
plt.savefig('fig2_architecture.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close()

# ---------- Figure 4: main UD-UT results ----------
import numpy as np
R=json.load(open(__import__('os').path.join(ROOT, 'results', 'results.json')))['datasets']['UD-UT test']
M=json.load(open(__import__('os').path.join(ROOT, 'results', 'results_more.json')))['edit_script']['UD-UT test']
R['Edit-script']=M
names=['Identity','UzbekStemmer','Bakaev-2021 (dbstemshow)','UzMorphAnalyser lemma+goldPOS','Edit-script','GibridStemUz-S','GibridStemUz']
labels=['Identity','UzbekStemmer','Bakaev-2021\n(dbstemshow)','UzMorphAnalyser\nlemma + gold POS','Edit-script\nclassifier','GibridStemUz-S','GibridStemUz']
n=R['Identity']
subs=[('all','All words (n = %d)'%n['n_all'],'#2a6fb0'),('changed','Form ≠ lemma (n = %d)'%n['n_changed'],'#e07b39'),('alt','Stem alternation (n = %d)'%n['n_alt'],'#2a9d6f')]
fig,ax=plt.subplots(figsize=(10.6,3.9))
x=np.arange(len(names)); bw=0.26
for j,(k,lab,c) in enumerate(subs):
    vals=[R[nm][k] for nm in names]
    bars=ax.bar(x+(j-1)*(bw+0.02),vals,bw,color=c,label=lab,zorder=3)
    if k=='alt':
        for b,v in zip(bars,vals): ax.text(b.get_x()+b.get_width()/2,v+1.5,f'{v:.1f}',ha='center',fontsize=7.8,color='#333')
ax.set_xticks(x); ax.set_xticklabels(labels,fontsize=8.2)
ax.set_ylabel('UD lemma accuracy (%)',fontsize=9.5); ax.set_ylim(0,100)
ax.grid(axis='y',color='#e3e3e3',lw=0.8,zorder=0); [ax.spines[s].set_visible(False) for s in ('top','right')]
ax.spines['left'].set_color('#999'); ax.spines['bottom'].set_color('#999'); ax.tick_params(colors='#444',labelsize=8.2)
ax.legend(frameon=False,fontsize=8.6,ncol=3,loc='upper center',bbox_to_anchor=(0.5,1.13))
plt.savefig('fig4_ud_results.png',dpi=220,bbox_inches='tight',facecolor='white'); plt.close()
print('ok')
