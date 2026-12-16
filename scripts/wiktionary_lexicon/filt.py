"""Final filter: keep a generated entry only if it fixes the stress and brings the word no further from Wiktionary's transcription.
usage: filt.py dump <tag>   |  filt.py filter  |  filt.py report <tagA> <tagB>"""
from common import *
import json,unicodedata,sys
from collections import Counter
CFG={'deu':('de_list','// BEGIN wiktionary stress','// END wiktionary stress\n'),'ita':('it_listx','// BEGIN wiktionary lexicon','// END wiktionary lexicon\n')}
M=str.maketrans({'ɑ':'a','ɜ':'ɐ','ɾ':'r','ʁ':'r','ʀ':'r','ɹ':'r','ɡ':'g','ʏ':'y','ɪ':'i','ʊ':'u'})
def norm(s):
    s=unicodedata.normalize('NFD',s)
    s=''.join(c for c in s if c not in "ˈˌː.ʔ‿ /[]()| " and not unicodedata.combining(c)).translate(M)
    return s.replace('ər','ɐ').replace('ɛr','ɐ') if False else s
def ed(a,b):
    p=list(range(len(b)+1))
    for i,x in enumerate(a,1):
        c=[i]
        for j,y in enumerate(b,1): c.append(min(p[j]+1,c[-1]+1,p[j-1]+(x!=y)))
        p=c
    return p[-1]
def rawref(lang):
    r={}
    for line in open(f'{ROOT}/wx_{lang}.jsonl'):
        o=json.loads(line);w=o['w']
        if not w: continue
        for s in o['s']:
            t=s.get('tags',[])
            if lang=='deu' and any(x in t for x in ('Austria','Switzerland','Bavaria')): continue
            r.setdefault(w.lower(),[]).append(norm(s['ipa']))
    return r
def dist(lab,refs): return min(ed(norm(lab),x) for x in refs)
cmd=sys.argv[1]
if cmd=='dump':
    for lang in CFG:
        ws=sorted(consensus(load_ref(lang)))
        json.dump(g2p_labels(lang,ws),open(f'lab_{lang}_{sys.argv[2]}.json','w'),ensure_ascii=False)
elif cmd=='filter':
    for lang,(f,B,E) in CFG.items():
        ref=consensus(load_ref(lang));rr=rawref(lang)
        b=json.load(open(f'lab_{lang}_before.json'));a=json.load(open(f'lab_{lang}_after.json'))
        p=f'{ROOT}/g2p/espeak-ng/dictsource/{f}';s=open(p,encoding='utf-8').read()
        i=s.index(B);j=s.index(E);head=s[:i];blk=s[i:j].split('\n');tail=s[j:]
        keep=[blk[0]];st=Counter()
        for l in blk[1:]:
            if not l.strip(): continue
            w=l.split('\t')[0]
            if w not in a or w not in b or w not in rr: st['drop: no data']+=1;continue
            y=groups_yap(a[w]);n,sidx,vs=ref[w]
            if y[0]!=n or y[1]!=sidx: st['drop: stress still off']+=1;continue
            da,db=dist(a[w],rr[w]),dist(b[w],rr[w])
            if da>db: st['drop: further from reference']+=1;continue
            st['keep (closer)' if da<db else 'keep (same distance)']+=1;keep.append(l)
        open(p,'w',encoding='utf-8').write(head+'\n'.join(keep)+'\n'+tail)
        print(lang,dict(st))
else:
    A,Bt=sys.argv[2:4]
    for lang in CFG:
        ref=consensus(load_ref(lang));rr=rawref(lang)
        a=json.load(open(f'lab_{lang}_{A}.json'));b=json.load(open(f'lab_{lang}_{Bt}.json'))
        ws=[w for w in a if w in b and w in rr]
        def stats(L):
            cmp=ok=0;d=0
            for w in ws:
                y=groups_yap(L[w]);n,s,vs=ref[w];d+=dist(L[w],rr[w])
                if y[1] is not None and y[0]==n: cmp+=1;ok+=y[1]==s
            return 'stress agree %.2f%% of %d, mean distance to Wiktionary %.3f'%(100*ok/cmp,cmp,d/len(ws))
        ch=[w for w in ws if a[w]!=b[w]]
        worse=[w for w in ch if dist(b[w],rr[w])>dist(a[w],rr[w])]
        print(lang,A,stats(a));print(lang,Bt,stats(b));print('  changed words',len(ch),'of',len(ws),'| further from reference:',len(worse),[(w,a[w],b[w]) for w in worse[:8]])
