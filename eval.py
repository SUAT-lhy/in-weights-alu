"""Native-model inference only. Ground truth and program semantics are not read."""
import json
import os
import re
import time
from pathlib import Path
import torch
from transformers import AutoTokenizer,Qwen3_5ForCausalLM

root=Path(__file__).resolve().parent
out=Path(os.environ.get('RUN_DIR',str(root/('run_'+str(time.time_ns())))))
out.mkdir(parents=True)
model_id=os.environ['MODEL_ID']
cases=json.loads((root/'data/problems.json').read_text(encoding='utf-8'))
controls=json.loads((root/'data/controls.json').read_text(encoding='utf-8'))
tok=AutoTokenizer.from_pretrained(model_id)
tok.padding_side='left'
tok.pad_token=tok.eos_token
hex_ids=[tok.encode(h,add_special_tokens=False)[0] for h in '0123456789ABCDEF']
records=[]

def readouts(inputs):
    rows=[]
    for start in range(0,len(inputs),4):
        chunk=inputs[start:start+4]
        t=time.perf_counter()
        batch=tok.pad({'input_ids':[r['input_ids'] for r in chunk]},padding=True,return_tensors='pt').to('cuda')
        torch.cuda.synchronize()
        logits=model(**batch,use_cache=False,logits_to_keep=1).logits[:,-1].float()
        torch.cuda.synchronize()
        pred=logits.argmax(-1).tolist()
        hex_logits=logits[:,hex_ids].cpu().tolist()
        ms=(time.perf_counter()-t)*1000/len(chunk)
        rows.extend({'id':r['id'],'pred_id':p,'pred_text':tok.decode([p]),'hex_logits':h,'forward_wall_ms_amortized':ms} for r,p,h in zip(chunk,pred,hex_logits))
    return rows

with torch.inference_mode():
    model=Qwen3_5ForCausalLM.from_pretrained(model_id,dtype=torch.bfloat16,device_map='cuda',use_kernels=False).eval()
    for start in range(0,len(cases),4):
        t=time.perf_counter()
        chunk=cases[start:start+4]
        batch=tok([c['prompt'] for c in chunk],return_tensors='pt',padding=True).to('cuda')
        generated=model.generate(**batch,max_new_tokens=96,do_sample=False,eos_token_id=[283,tok.eos_token_id],pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize()
        pending=[]
        current=[]
        for c,row in zip(chunk,generated):
            new=row[batch.input_ids.shape[1]:].tolist()
            stop=next((i+1 for i,v in enumerate(new) if v in [283,tok.eos_token_id]),len(new))
            new=new[:stop]
            r={'id':c['id'],'dsl':'CALC:'+tok.decode(new,skip_special_tokens=False),'new_ids':new,'stage1_tokens':len(new),'trigger_emitted':new[-1]==283}
            current.append(r)
            if r['trigger_emitted']: pending.append({'id':c['id'],'input_ids':tok.encode(c['prompt'],add_special_tokens=False)+new})
        output={r['id']:r for r in readouts(pending)}
        wall=(time.perf_counter()-t)*1000/len(chunk)
        for r in current:
            r['readout']=output.get(r['id'])
            r['end_to_end_wall_ms_amortized']=wall
        records.extend(current)
        print('PROGRAMS',start+len(chunk),'/',len(cases),flush=True)
    (out/'predictions.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
    for name in ['gold_context','counterfactual_context']:
        inputs=[{'id':c['id'],'input_ids':tok.encode(c[name],add_special_tokens=False)} for c in controls]
        (out/(name+'.json')).write_text(json.dumps(readouts(inputs),indent=2),encoding='utf-8')
    by_id={c['id']:c for c in cases}
    pattern=r'CALC: A:[01] B:[01] C:[01] D:[01] E:[01] F:[01] G:[01] H:[01] I: [&|^~+!] J: [&|^~+!] K: [&|^~+!] L: [&|^~+!] ='
    substitutions={'&':'~','~':'&','|':'!','!':'|','^':'+','+':'^'}
    for altered,name in [(False,'same_generated'),(True,'perturbed_generated')]:
        inputs=[]
        dsls={}
        for r in records:
            if re.fullmatch(pattern,r['dsl']):
                dsl=r['dsl']
                if altered: dsl=dsl[:-3]+substitutions[dsl[-3]]+dsl[-2:]
                dsls[r['id']]=dsl
                inputs.append({'id':r['id'],'input_ids':tok.encode(by_id[r['id']]['prompt']+dsl[5:],add_special_tokens=False)})
        rows=readouts(inputs)
        for r in rows: r['dsl']=dsls[r['id']]
        (out/(name+'.json')).write_text(json.dumps(rows,indent=2),encoding='utf-8')
    metadata={'model_id':model_id,'batch_size':4,'dtype':'bfloat16','torch':torch.__version__,'transformers':__import__('transformers').__version__,'gpu':torch.cuda.get_device_name(0),'weight_edits_during_inference':0,'external_program_evaluation_during_inference':False,'runtime_hooks':False,'generation_cap':96,'stop_token':283,'stage2_full_context_rescan':True}
    (out/'environment.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
print('SAVED',out,flush=True)
