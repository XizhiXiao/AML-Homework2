"""Verify a prefix of single-operation reductions against the original expression."""
import ast
import sys
from functools import lru_cache
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from audit import valid_transition
from part1.arithmetic_verifier import verify

@lru_cache(maxsize=8192)
def parse(expr):
    if len(expr)>2048: raise ValueError("oversized expression")
    tree=ast.parse(expr,mode='eval').body
    for node in ast.walk(tree):
        if type(node) not in (ast.BinOp,ast.Add,ast.Sub,ast.Mult,ast.Constant):
            raise ValueError("unexpected syntax")
        if isinstance(node,ast.Constant) and (type(node.value) is not int or not 0<=node.value<=200):
            raise ValueError("unexpected operand")
    return tree

def grade(text,row):
    result=verify(text,row['answer'])
    n=row['metadata']['num_operations']
    result.update(prefix=0,complete=False,process_reward=0.)
    if not (result['format_valid'] and result['answer_parseable']):return result
    lines=text.split('<think>',1)[1].split('</think>',1)[0].strip().splitlines()
    k=0
    try:
        cur=parse(lines[0].strip())
        if ast.dump(cur)==ast.dump(parse(row['expression'])):
            for line in lines[1:]:
                nxt=parse(line.strip().removeprefix('=').strip())
                if not valid_transition(cur,nxt):break
                k+=1
                cur=nxt
    except (ValueError,SyntaxError,IndexError,RecursionError,AssertionError):
        pass
    complete=bool(k==n and len(lines)==n+1 and result['correct'])
    result.update(prefix=k/n,complete=complete,process_reward=1. if complete else .5*result['correct']+.4*k/n)
    return result
