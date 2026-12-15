import json,sys
from pathlib import Path
from safetensors import safe_open
import torch
p=Path(sys.argv[1])
index=p/'model.safetensors.index.json'
files=set(json.loads(index.read_text())['weight_map'].values()) if index.is_file() else {'model.safetensors'}
counts={}
for f in files:
    with safe_open(p/f,framework='pt',device='cpu') as src:
        for name in src.keys():
            if name.endswith(('embed_tokens.weight','lm_head.weight')):
                z=src.get_tensor(name).reshape(-1,8,512);kind='embedding'
            elif name.endswith(('o_proj.weight','down_proj.weight')):
                x=src.get_tensor(name);z=x.reshape(8,512,-1).permute(2,0,1);kind='residual_writes'
            elif name.endswith(('input_layernorm.weight','post_attention_layernorm.weight')) or name=='model.norm.weight':
                z=src.get_tensor(name).view(1,8,512);kind='norm'
            elif name.endswith(('q_proj.weight','k_proj.weight','v_proj.weight','gate_proj.weight','up_proj.weight','mlp.gate.weight')):
                z=src.get_tensor(name).reshape(-1,8,512);kind='residual_reads'
            else:continue
            for a,b in ((2,3),(4,5)):
                x,y=z[:,a],z[:,b]
                c=counts.setdefault(kind+f'_{a}_{b}',dict(values=0,different=0,nonidentical_tensors=0,tensors=0,largest=0.))
                n=int(torch.count_nonzero(x!=y));c['different']+=n;c['values']+=x.numel();c['tensors']+=1
                if n:c['nonidentical_tensors']+=1;c['largest']=max(c['largest'],(x.float()-y.float()).abs().max().item())
print(json.dumps(counts),flush=True)
