"""Offline, synthetic reference for Direct3D four-depth image conditioning."""
import sys
from pathlib import Path
import torch
from transformers import DINOv3ViTModel

@torch.inference_mode()
def main(weights, folder):
    torch.set_num_threads(2)
    model = DINOv3ViTModel.from_pretrained(weights, local_files_only=True, use_safetensors=True,
                                          trust_remote_code=False, dtype=torch.float32).eval()
    n = 64
    x = ((torch.arange(3*n*n).reshape(1,3,n,n)*17 % 251)/250.).float()
    normalized = (x-torch.tensor([.485,.456,.406])[None,:,None,None])/torch.tensor([.229,.224,.225])[None,:,None,None]
    h = model.embeddings(normalized)
    pos = model.rope_embeddings(normalized)
    folder.mkdir(exist_ok=True,parents=True)
    for depth, block in enumerate(getattr(model,'model',model).layer,1):
        h = block(h, position_embeddings=pos)
        if depth in (4,8,16,32):
            f = model.norm(h).contiguous()
            assert f.shape == (1,21,1280) and f.isfinite().all()
            f.numpy().tofile(folder/f'dino{depth}.f32')
if __name__=='__main__':
    main(sys.argv[1],Path(sys.argv[2]))
