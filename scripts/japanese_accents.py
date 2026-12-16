#!/usr/bin/env python3
"""Generate src/japanese/accents.tsv from Kanjium's accent list.

usage: japanese_accents.py accents.txt     (https://github.com/mifunetoshiro/kanjium, data/source_files/raw/accents.txt)
Needs `cargo build --release --features japanese --example ja`. Run it twice with a rebuild between to check
that the entries took (the second run reports what is still off and adds nothing).

An entry is written for every word that g2p, saying the word alone, gives a nucleus the reference does not
list for that reading. The reference's first-listed accent is used. Words whose accent depends on the part of
speech, words written only in kana, and words g2p reads differently from the reference, are left alone.
"""
import re, subprocess, sys, unicodedata, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
kata = lambda s: ''.join(chr(ord(c) + 0x60) if 'ぁ' <= c <= 'ゖ' else c for c in s)
def run(lines):
    out = subprocess.run([ROOT + '/target/release/examples/ja'], input='\n'.join(lines), capture_output=True, text=True).stdout.splitlines()
    return [o.split('\t') for o in out]
ref = {}
for line in open(sys.argv[1], encoding='utf-8'):
    p = line.rstrip('\n').split('\t')
    if len(p) < 3 or '(' in p[2] or '（' in p[2]: continue
    word = p[0]; reading = p[1] or p[0]
    if re.fullmatch(r'[ぁ-ゖァ-ヺー・]+', word): continue   # kana only: often several words, the list does not say which
    if re.search(r'[0-9０-９A-Za-zＡ-Ｚａ-ｚ]', word) or not re.fullmatch(r'[ぁ-ゖァ-ヺー]+', reading): continue
    nums = [int(x) for x in re.findall(r'\d+', p[2])]
    if nums: ref.setdefault((word, reading), [])[:] = ref.get((word, reading), []) + [n for n in nums if n not in ref.get((word, reading), [])]
words = sorted(ref)
said = run([w for w, _ in words]); as_read = run([r for _, r in words])
norm = lambda s: s.replace('̥', '')
entries = {}; stats = dict(agree=0, differ=0, other_reading=0, several_phrases=0)
for (word, reading), a, b in zip(words, said, as_read):
    if len(a) < 4 or len(b) < 4 or a[1] == 'ERR' or a[2] or len(a[1].split()) != 1: stats['several_phrases'] += 1; continue
    if norm(a[3]) != norm(b[3]): stats['other_reading'] += 1; continue
    moras, nucleus = map(int, a[1].split(':'))
    want = ref[(word, reading)]
    if nucleus in want or max(want) > moras: stats['agree'] += 1; continue
    stats['differ'] += 1; entries[(word, kata(reading))] = want[0]
print(stats, file=sys.stderr)
path = ROOT + '/src/japanese/accents.tsv'
old = dict(((l.split('\t')[0], l.split('\t')[1]), l.rstrip('\n')) for l in open(path, encoding='utf-8') if l.strip())
for (word, reading), n in entries.items(): old.setdefault((word, reading), f'{word}\t{reading}\t{n}')
open(path, 'w', encoding='utf-8').write(''.join(v + '\n' for _, v in sorted(old.items())))
print('entries', len(old), 'new this run', len(entries), file=sys.stderr)
