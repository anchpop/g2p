from common import *
import pickle,random,unicodedata
ref=consensus(load_ref('deu'));cand=pickle.load(open('deu_cand.pkl','rb'))
lab=g2p_labels('deu',sorted(ref))
base=lambda v:unicodedata.normalize('NFD',v)[0] if v else v
ok=[];fail=[];cmp=agree=0
for w,(n,s,vs) in ref.items():
    if w not in lab: continue
    y=groups_yap(lab[w])
    if y[1] is None or y[0]!=n: continue
    cmp+=1;agree+= y[1]==s
for w,N in cand.items():
    y=groups_yap(lab[w]);n,s,vs=ref[w]
    (ok if (y[0]==n and y[1]==s and base(y[2]) in {base(v) for v in vs}) else fail).append(w)
print('comparable',cmp,'stress agree %.2f%%'%(100*agree/cmp));print('cands ok',len(ok),'fail',len(fail))
random.seed(2);print([(w,lab[w],ref[w]) for w in random.sample(fail,min(30,len(fail)))])
pickle.dump((ok,fail),open('deu_okfail.pkl','wb'))
