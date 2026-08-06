import json,torch,numpy as np
from PIL import Image
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

m=build_sam3_image_model(checkpoint_path='sam3.pt',load_from_HF=False,device='cpu')
c=torch.load('checkpoints_5.pt',map_location='cpu',weights_only=True,mmap=True); m.load_state_dict(c['model'],strict=True); m=m.cuda().eval()
p=Sam3Processor(m,confidence_threshold=.5); image=Image.open('test_imgs/1_2d.jpg').convert('RGB')
def run():
    with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
        o=p.set_text_prompt('gold wire',p.set_image(image))
    return o['masks'].cpu().numpy().any(0)[0],o['scores'].float().cpu().numpy()
a,sa=run()
for b in m.backbone.vision_backbone.trunk.blocks:
    x=b.attn
    if x.use_rope and not x.use_ve_rope:
        x.use_rope_real=True
        if not hasattr(x,'freqs_cis_real'):
            x.register_buffer('freqs_cis_real',x.freqs_cis.real); x.register_buffer('freqs_cis_imag',x.freqs_cis.imag)
b,sb=run(); inter=np.logical_and(a,b).sum(); union=np.logical_or(a,b).sum()
print(json.dumps({'complex_pixels':int(a.sum()),'real_pixels':int(b.sum()),'iou':float(inter/union),'complex_scores':sa.tolist(),'real_scores':sb.tolist()},indent=2))
