"""
Verify Table 2 of Settles & Meeder (2016) against results/*.seed42.preds.
Run from the project root after training each model with src/hlr.py (seed 42).
"""
import gzip, csv, math, sys
sys.path.insert(0, 'src')
from hlr import pclip
rows = []
with gzip.open('data/settles.acl16.learning_traces.13m.csv.gz', 'rt', newline='') as f:
    for r in csv.DictReader(f):
        rows.append((pclip(float(r['p_recall'])), r['user_id'], int(r['timestamp']),
                     int(r['session_correct']), int(r['session_seen'])))
sp = int(.9 * len(rows)); train, test = rows[:sp], rows[sp:]
pbar = sum(r[0] for r in train) / len(train)
print('constant p̄=%.4f  MAE=%.4f' % (pbar, sum(abs(r[0]-pbar) for r in test)/len(test)))

def ranks(v):
    idx = sorted(range(len(v)), key=v.__getitem__); rk = [0.]*len(v); i = 0
    while i < len(idx):
        j = i
        while j+1 < len(idx) and v[idx[j+1]] == v[idx[i]]: j += 1
        for k in range(i, j+1): rk[idx[k]] = (i+j)/2+1
        i = j+1
    return rk
def pearson(a, b):
    ma, mb = sum(a)/len(a), sum(b)/len(b)
    n = sum((x-ma)*(y-mb) for x, y in zip(a, b))
    return n/math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b))
def auc(score, pos, neg):
    d = {}
    for s, p, n in zip(score, pos, neg):
        e = d.setdefault(s, [0, 0]); e[0] += p; e[1] += n
    P = sum(v[0] for v in d.values()); N = sum(v[1] for v in d.values()); below = 0; tot = 0.
    for s in sorted(d):
        p, n = d[s]; tot += p*(below + n/2); below += n
    return tot/(P*N)
pos = [r[3] for r in test]; neg = [r[4]-r[3] for r in test]
names = [('HLR','hlr'),('HLR -lex','hlr.l'),('HLR -h','hlr.t'),('HLR -lex-h','hlr.l.t'),
         ('Leitner','leitner'),('Pimsleur','pimsleur'),('LR','lr'),('LR -lex','lr.l')]
print('%-11s %7s %7s %8s' % ('model','MAE','AUC','CORh'))
for label, k in names:
    p=[];pp=[];h=[];hh=[]
    for i, l in enumerate(open('results/%s.settles.acl16.learning_traces.13m.seed42.preds' % k)):
        if i == 0: continue
        c = l.split('\t'); p.append(float(c[0])); pp.append(float(c[1])); h.append(float(c[2])); hh.append(float(c[3]))
        assert abs(float(c[0]) - test[i-1][0]) < 5e-5 and int(c[6]) == test[i-1][2], 'row misalignment'
    mae = sum(abs(a-b) for a, b in zip(p, pp))/len(p)
    cor = 'n/a' if k.startswith('lr') else '%.3f' % pearson(ranks(h), ranks(hh))
    print('%-11s %7.4f %7.4f %8s' % (label, mae, auc(pp, pos, neg), cor))
