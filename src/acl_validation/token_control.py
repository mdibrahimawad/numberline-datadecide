"""CPU control for the E18 training edit. Only exports aggregate counts."""
import argparse
import csv
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

from src.acl_validation.parsing import TOKEN_SHA, fingerprint
from src.e18_stage_b import comma_join, semi_join, COMMA_BEFORE_NUM

REV = '3863abada567243a9923b644dc7e435c16809461'
OUT = Path('results/acl_validation/reviewer/token_control.csv')


def digit_tokens(encoding):
    result = {}
    for index, ((start, end), token) in enumerate(zip(encoding.offsets, encoding.ids, strict=True)):
        for i in range(start, end):
            result[i] = index, token
    return result


def audit(tok, texts):
    stats = Counter(documents=0, changed_length=0, sites=0, changed_digit_ids=0,
                    changed_digit_positions=0, signed_sites=0, changed_signed_span_ids=0)
    for text in texts:
        x, y = comma_join(text), semi_join(text)
        if COMMA_BEFORE_NUM.sub(";", x) != y:
            raise ValueError("Expected one-for-one separator edits")
        a,b = [tok.encode(z,add_special_tokens=False) for z in (x,y)]
        stats["documents"] += 1
        stats["changed_length"] += len(a.ids)!=len(b.ids)
        left,right = digit_tokens(a),digit_tokens(b)
        for m in re.finditer(r",(-?)([0-9]+)",x):
            stats["sites"] += 1
            digits=range(m.start(2),m.end())
            stats["changed_digit_ids"] += any(left[i][1]!=right[i][1] for i in digits)
            stats["changed_digit_positions"] += any(left[i][0]!=right[i][0] for i in digits)
            if m[1]:
                stats["signed_sites"] += 1
                stats["changed_signed_span_ids"] += any(left[i][1]!=right[i][1]
                                                         for i in range(m.start(1),m.end()))
    return stats


def source_files():
    def git(*args):
        return subprocess.check_output(["git",*args]).decode()
    paths=git("ls-tree","-r","--name-only",REV,"src").splitlines()
    for path in paths:
        if path.endswith(".py"):
            yield git("show",REV+":"+path)


def run(path):
    from tokenizers import Tokenizer
    if fingerprint(path.read_bytes())!=TOKEN_SHA:
        raise ValueError("Unexpected tokenizer")
    tok=Tokenizer.from_file(str(path))
    examples=[]
    for i in range(5):
        a,b=[json.loads(Path(f"results/e18/b/data_code_{arm}_s{i}.json").read_text())["example_arm_text"]
             for arm in ("commajoin","semijoin")]
        if semi_join(a)!=b:
            raise ValueError("Example mismatch")
        examples.append(a)
    panels={"positive_arguments": (f"f(2,{n})" for n in range(1,10001)),
            "negative_arguments": (f"f(2,-{n})" for n in range(1,10001)),
            "repository_python":source_files(), "archived_prefixes":examples}
    rows=[dict(panel=k,**audit(tok,v)) for k,v in panels.items()]
    OUT.parent.mkdir(parents=True,exist_ok=True)
    with OUT.open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=rows[0],lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("tokenizer", type=Path)
    run(parser.parse_args().tokenizer)
