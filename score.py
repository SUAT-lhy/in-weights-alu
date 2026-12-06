"""Offline scoring, run after eval.py has exited. Does not import a model runtime."""
import json
import os
import re
from pathlib import Path

root=Path(__file__).resolve().parent
run=Path(os.environ['RUN_DIR'])
truth=json.loads((root/'data/ground_truth.json').read_text(encoding='utf-8'))
records=json.loads((run/'predictions.json').read_text(encoding='utf-8'))
oracle={c['id']:c for c in truth}
symbols=['&','|','^','~','+','!']
pattern=r'CALC: '+r' '.join(name+r':([01])' for name in 'ABCDEFGH')+' '+r' '.join(name+r': ([&|^~+!])' for name in 'IJKL')+r' ='

def answer(dsl):
    g=re.fullmatch(pattern,dsl).groups()
    x=sum(int(g[i])<<i for i in range(4))
    y=sum(int(g[i+4])<<i for i in range(4))
    for op in g[8:]: x=[x&y,x|y,x^y,15^(x&y),(x+y)%16,x][symbols.index(op)]
    return format(x,'X')

valid=[r for r in records if re.fullmatch(pattern,r['dsl'])]
compiled=sum(r['dsl']==oracle[r['id']]['isa'] for r in records)
correct=sum(r['readout'] is not None and r['readout']['pred_text']==oracle[r['id']]['answer_hex'] for r in records)
strict=sum(r['dsl']==oracle[r['id']]['isa'] and r['readout'] is not None and r['readout']['pred_text']==oracle[r['id']]['answer_hex'] for r in records)
hardware=sum(r['readout']['pred_text']==answer(r['dsl']) for r in valid)
summary={'cases':len(records),'compilation_exact':compiled,'valid_dsl':len(valid),'hardware_correct':hardware,'end_to_end_correct':correct,'strict_pipeline_correct':strict,'mean_generated_tokens':sum(r['stage1_tokens']+int(r['readout'] is not None) for r in records)/len(records),'mean_wall_ms':sum(r['end_to_end_wall_ms_amortized'] for r in records)/len(records)}
control={}
for name in ['gold_context','counterfactual_context','same_generated','perturbed_generated']:
    rows=json.loads((run/(name+'.json')).read_text(encoding='utf-8'))
    margins=[]
    correct=0
    for r in rows:
        dsl=oracle[r['id']]['isa'] if name=='gold_context' else oracle[r['id']]['counterfactual_isa'] if name=='counterfactual_context' else r['dsl']
        gold=answer(dsl)
        correct+=r['pred_text']==gold
        target=int(gold,16)
        margins.append(r['hex_logits'][target]-max(v for i,v in enumerate(r['hex_logits']) if i!=target))
    control[name]={'correct':correct,'cases':len(rows),'mean_hex_margin':sum(margins)/len(margins),'minimum_hex_margin':min(margins)}
same={r['id']:r for r in json.loads((run/'same_generated.json').read_text())}
changed=[r for r in json.loads((run/'perturbed_generated.json').read_text()) if answer(r['dsl'])!=answer(same[r['id']]['dsl'])]
summary['semantic_flip_pairs']=len(changed)
summary['semantic_flip_both_correct']=sum(r['pred_text']==answer(r['dsl']) and same[r['id']]['pred_text']==answer(same[r['id']]['dsl']) for r in changed)
report={'pipeline':summary,'controls':control}
(run/'metrics.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
