"""Deterministic prompt builder. The pod consumes the packed design without retokenizing."""

import gzip
import hashlib
import json
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "design.json.gz"
TOKEN = "30d71356c5ba154006df5bbb4a0583fc434525ceeb2f27a7d8a237ce5db26dc6"
REVS = {
    "300M_no_code": "9e3fe32a5d9d28bd67ee8cc5883f501b12520238",
    "1B_no_code": "8c379d282bcac3de22c785522fe8ff38dece5f1b",
    "300M_code": "4b1b42ff7c5224a077c4f5624824dd7c8bbe98d7",
    "1B_code": "c880c1565f57c13eab7e41d53fe3351be2ef38a9",
}


def repo(key):
    return (
        "allenai/DataDecide-dolma1_7-"
        + ("no-code-" if key.endswith("_no_code") else "")
        + key.split("_")[0]
    )


def check(ok, why):
    if not ok:
        raise ValueError(why)


def sha(path):
    with open(path, "rb") as f:
        return (
            hashlib.file_digest(f, "sha256").hexdigest()
            if hasattr(hashlib, "file_digest")
            else stream_hash(f)
        )


def stream_hash(f):
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1048576), b""):
        h.update(chunk)
    return h.hexdigest()


TASKS=['count','change','double','metres','words','roman','clock','mod7','sort','lookup']
FORMS=['whole','suffix','semicolon','spaced','comma']
SMALL='zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen'.split()

def words(x):
 if x<20:return SMALL[x]
 if x<100:return ('_ _ twenty thirty forty fifty sixty seventy eighty ninety'.split()[x//10]+(' '+words(x%10) if x%10 else ''))
 k=1000 if x>=1000 else 100
 return words(x//k)+(' thousand' if k==1000 else ' hundred')+(' '+words(x%k) if x%k else '')

def roman(x):
 s=''
 for v,r in zip([1000,900,500,400,100,90,50,40,10,9,5,4,1], 'M CM D CD C XC L XL X IX V IV I'.split()):
  n,x=divmod(x,v);s+=n*r
 return s

def answer(task,x,meta):
 if task=='lookup':return meta['table'][str(x)]
 if task=='sort':return str(1+sum((x>v) != meta['reverse'] for v in meta['cuts']))
 return {'count':str(x+1),'change':str(4000-x),'double':str(2*x),'metres':f'{x/1000:.3f}','words':words(x),'roman':roman(x),'clock':f'{x//60}:{x%60:02d}','mod7':str(x%7)}[task]

def question(t,x,m):
 if t=='lookup':return ' | '.join(k+' = '+v for k,v in m['table'].items())+'\nKey '+x+' maps to'
 if t=='sort':
  direction='descending' if m['reverse'] else 'ascending'
  return 'Insert '+x+' into ['+', '.join(map(str,m['cuts']))+'] in '+direction+' order. Position (1 to 7) ='
 return dict(count=f'Counting up: {x},',change=f'4000 - {x} =',double=f'{x} × 2 =',metres=f'{x} m in km =',words=f'{x} in English is',roman=f'{x} in Roman numerals is',clock=f'{x} minutes in h:mm =',mod7=f'{x} mod 7 =')[t]

def metadata(rng,values):
 names=['red','blue','green','gold'];rng.shuffle(names)
 order=list(map(str,values));rng.shuffle(order)
 cuts=[rng.randrange(a+1,b) for a,b in zip(sorted(values),sorted(values)[1:])]
 extra=random.Random('sort'+str(values))
 k=extra.randrange(4)
 reverse=bool(extra.randrange(2))
 cuts=sorted(cuts+extra.sample(range(1,40),k)+extra.sample(range(4100,4200),3-k),reverse=reverse)
 return dict(table=dict(zip(order,names)),cuts=cuts,reverse=reverse)

def blocks():
 rng=random.Random(270611)
 used=set()
 for i in range(120):
  p=1+i%3
  while True:
   q=rng.choice([v for v in (1,2,3) if v!=p])
   n,b=rng.sample(range(100,900),2)
   values=[1000*p+n,n,1000*q+n,1000*p+b]
   if n not in used and b not in used and abs(n-b)>50 and len({v%7 for v in values})==4:break
  used.update([n,b])
  yield dict(index=i,values=values,meta=metadata(rng,values))

def prompts(t,block):
 i=block['index'];vals=block['values'];m=block['meta'];w,n=vals[:2];p=w//1000
 demos=[]
 for x in ([941,2059] if i%2==0 else [2059,941]):
  dm=metadata(random.Random(x+i*10000),[x,42,1071,3120])
  demos.append(question(t,str(x),dm)+' '+answer(t,x,dm)+'\n')
 answers=[' '+answer(t,v,m)+'\n' for v in vals]
 check(len(set(answers))==4,'colliding answers')
 return [''.join(demos)+question(t,f,m) for f in [str(w),str(n),f'{p};{n}',f'{p}, {n}',f'{p},{n}']],answers

def build(tokenizer):
 from tokenizers import Tokenizer
 check(sha(tokenizer)==TOKEN,'Tokenizer mismatch')
 tok=Tokenizer.from_file(str(tokenizer))
 def ids(text):return tok.encode(text,add_special_tokens=False).ids
 result=[]
 for b in blocks():
  for t in TASKS:
   prompts_,answers=prompts(t,b)
   for prompt in prompts_:
    head=ids(prompt)
    for a in answers:
     seq=ids(prompt+a)
     check(seq==head+ids(a),'Boundary '+repr((prompt,a)))
     check(len(seq)<256,'length')
     result.append(dict(ids=seq,start=len(head)))
 return result

def load():
 with gzip.open(INPUT) as f:rows=json.load(f)
 check(len(rows)==120*10*5*4,'Incomplete')
 return rows

if __name__=='__main__':
 import sys
 rows=build(Path(sys.argv[1]))
 INPUT.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
 print(len(rows),max(len(r['ids']) for r in rows))
