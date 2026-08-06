import torch
from PIL import Image
from torchvision.transforms import v2
from sam3.model_builder import build_sam3_image_model

m = build_sam3_image_model(checkpoint_path="sam3.pt", load_from_HF=False, device="cpu")
c = torch.load("checkpoints_5.pt", map_location="cpu", weights_only=True, mmap=True)
m.load_state_dict(c["model"], strict=True)
m = m.cuda().eval()
im = Image.open("test_imgs/1_2d.jpg").convert("RGB")
t = v2.Compose([v2.ToDtype(torch.uint8, scale=True), v2.Resize((1008,1008)), v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])(v2.functional.to_image(im).cuda()).unsqueeze(0)
with torch.inference_mode(), torch.autocast("cuda",dtype=torch.bfloat16):
    b=m.backbone.forward_image(t)
    tx=m.backbone.forward_text(["gold wire"],device="cuda")
print('vision_features',b['vision_features'].shape,b['vision_features'].dtype)
print('fpn',[(x.shape,x.dtype) for x in b['backbone_fpn']])
print('pos',[(x.shape,x.dtype) for x in b['vision_pos_enc']])
print('text',[(k,v.shape,v.dtype) for k,v in tx.items()])
