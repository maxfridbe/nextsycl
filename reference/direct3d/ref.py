"""CPU check of the reviewed publisher blocks with PyTorch SDPA in place of CUDA FlashAttention."""
import hashlib
import sys
from pathlib import Path
from types import ModuleType
import torch
from safetensors.torch import load_file

def attention(q,k,v):
    return torch.nn.functional.scaled_dot_product_attention(
        *(t.transpose(0,1).float() for t in (q,k,v))).transpose(0,1).to(q.dtype)

def packed(q,kv,cq,ck,*_):
    return torch.cat([attention(q[i:j],*kv[k:l].unbind(1))
                      for i,j,k,l in zip(cq,cq[1:],ck,ck[1:])])

def load(root):
    flash = sys.modules['flash_attn'] = ModuleType('flash_attn')
    flash.flash_attn_varlen_kvpacked_func = packed
    flash.flash_attn_varlen_qkvpacked_func = lambda qkv,c,m: packed(qkv[:,0],qkv[:,1:],c,c)
    flash.flash_attn_qkvpacked_func = lambda b: torch.stack([attention(*t.unbind(1)) for t in b])
    sys.modules['reviewed'] = ModuleType('reviewed')
    for mod,digest in [
        ('sparse_atten','5b50fe4701aa0232fb9e7ffd0f614daa987f7a845231e8d0db834b85ea91e4ce'),
        ('decoder','33d30642f680a3db7284b6210902c8b2922306fa5cdf4da9ae9b036ba757fc3e'),
        ('sparse_dit','ff4fb6fe11d2949938aace7d2e7d7da99347b100b673e471efebc6d9601ea829')]:
        p=root/'direct3d/models'/f'{mod}.py'
        data=p.read_bytes()
        if hashlib.sha256(data).hexdigest()!=digest:
            raise ValueError(f'expected reviewed Direct3D-V3 9e5dbb76 source at {p}')
        name=f'reviewed.{mod}'
        module=sys.modules[name]=ModuleType(name)
        module.__package__='reviewed'
        exec(compile(data,str(p),'exec'),vars(module))
    return module.SparseDiT

@torch.inference_mode()
def main(root,checkpoint,out):
    torch.set_num_threads(4)
    cls=load(root)
    weights=load_file(checkpoint,device='cpu')
    channels,hidden=weights['decoder.final_layer.linear.weight'].shape
    depth=22 if 'blocks.21.norm1.weight' in weights else 17
    dt=torch.bfloat16 if depth==22 else torch.float16
    res=int(checkpoint.parent.name.split('_')[-1])
    with torch.device('meta'):
        model=cls(in_channels=channels,hidden_size=1536,context_dim=5120,depth=depth,num_heads=16,
                  patch_size=8,decoder_hidden_size=hidden,num_decoder_blocks=2,window_size=res//16,
                  shift_window=res//32,time_factor=1000.,qk_norm=True,qkv_bias=False)
    model.load_state_dict({k:v.to(dt) for k,v in weights.items()},strict=True,assign=True)
    out.mkdir(exist_ok=True,parents=True)
    def dump(name,x):
        x.detach().float().contiguous().numpy().tofile(out/(name+'.f32'))
    for i in [0,depth//2,depth-1]:
        model.blocks[i].register_forward_hook(lambda m,args,y,i=i:dump(f'block{i}',y))
    torch.manual_seed(2026)
    index=torch.tensor([[0,1,1,2],[0,2,9,11],[0,15,16,1],[0,17,17,1],[0,31,30,4],[0,32,31,4],[0,61,40,35]],dtype=torch.int32)
    x=torch.randn(len(index),512*channels)
    context=torch.randn(1,11,5120)
    dump('input',x)
    dump('context',context)
    y=model.eval()(x,index,[slice(0,len(index))],torch.tensor([.375]),context.to(dt))
    dump('out',y)
    print('finite',bool(y.isfinite().all()),y.shape,y.float().mean().item(),y.float().std().item())
if __name__=='__main__':
    main(*(Path(a) for a in sys.argv[1:]))
