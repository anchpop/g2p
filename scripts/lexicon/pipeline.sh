#!/usr/bin/env bash
set -e
cd /data/hermes/yap-phon-audit/gen
rm -f deu_ipa.pkl deu_cand.pkl deu_kind.pkl deu_okfail.pkl ita_state.pkl ita_drop.pkl
python3 strip.py; ./rebuild.sh
echo "== pass 1"; python3 deu1.py; python3 ita1.py; ./rebuild.sh
echo "== pass 2"; python3 deu3.py; python3 ita1.py; ./rebuild.sh
echo "== pass 3"; python3 deu2.py | cut -c1-1500; python3 ita1.py; ./rebuild.sh
echo "== verify"; python3 ita1.py
echo DONE
