import gzip,json
L={'Russian':'rus','Italian':'ita','Portuguese':'por','Spanish':'spa','German':'deu','French':'fra','English':'eng'}
out={v:open(f'wx_{v}.jsonl','w') for v in L.values()}
for line in gzip.open('/data/coding/yap/.cache/morphology/raw-wiktextract-data.jsonl.gz','rt'):
    if not any(f'"lang": "{k}"' in line for k in L): continue
    r=json.loads(line);lang=r.get('lang')
    if lang not in L: continue
    s=[{k:x[k] for k in ('ipa','tags','raw_tags','note') if k in x} for x in r.get('sounds',[]) if 'ipa' in x]
    rec={'w':r.get('word'),'pos':r.get('pos'),'s':s}
    if lang=='Russian':
        rec['f']=[[f.get('form'),f.get('tags',[])] for f in r.get('forms',[]) if f.get('form') and ('\u0301' in f['form'] or 'ё' in f['form'])]
        if not s and not rec['f']: continue
    elif not s: continue
    out[L[lang]].write(json.dumps(rec,ensure_ascii=False)+'\n')
