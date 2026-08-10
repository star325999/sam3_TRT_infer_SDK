import json,time
import cv2
from PIL import Image
from torchvision.transforms import v2
import numpy as np, onnxruntime as ort, torch
from export_onnx import OUT,Vision,Text,Decoder,load_model
from project_paths import PYTORCH_DIR, TEST_DATA_DIR

def metrics(a,b):
    a=a.astype(np.float32); b=b.astype(np.float32); d=np.abs(a-b)
    return {'max_abs':float(d.max()),'mean_abs':float(d.mean()),'finite':bool(np.isfinite(b).all()),'shape':list(b.shape)}

def main():
    m=load_model(); providers=['CUDAExecutionProvider','CPUExecutionProvider']; result={}
    image=torch.zeros(1,3,1008,1008,device='cuda',dtype=torch.float32)
    with torch.inference_mode(): pt=[x.float().cpu().numpy() for x in Vision(m)(image)]
    del m,image; torch.cuda.empty_cache()
    t=time.time(); s=ort.InferenceSession(str(OUT/'vision-encoder.onnx'),providers=providers)
    oo=s.run(None,{'images':np.zeros((1,3,1008,1008),np.float32)}); result['vision']={'seconds':time.time()-t,'provider':s.get_providers()[0],'outputs':[metrics(a,b) for a,b in zip(pt,oo)]}
    del s,oo,pt
    m=load_model(); ids=m.backbone.language_backbone.tokenizer(['gold wire'],context_length=32).cuda()
    with torch.inference_mode(): pt=[x.float().cpu().numpy() if x.dtype!=torch.bool else x.cpu().numpy() for x in Text(m)(ids)]
    del m; torch.cuda.empty_cache(); t=time.time(); s=ort.InferenceSession(str(OUT/'text-encoder.onnx'),providers=providers)
    oo=s.run(None,{'input_ids':ids.cpu().numpy()}); result['text']={'seconds':time.time()-t,'provider':s.get_providers()[0],'outputs':[metrics(a,b) for a,b in zip(pt,oo)]}
    del s,oo,pt
    # Real-image end-to-end ONNX pipeline and final-mask comparison.
    pil=Image.open(TEST_DATA_DIR/'3_2d.jpg').convert('RGB'); w,h=pil.size
    transform=v2.Compose([v2.ToDtype(torch.uint8,scale=True),v2.Resize((1008,1008)),
        v2.ToDtype(torch.float32,scale=True),v2.Normalize([.5]*3,[.5]*3)])
    pixels=transform(v2.functional.to_image(pil)).unsqueeze(0).numpy().astype(np.float32)
    started=time.time()
    vs=ort.InferenceSession(str(OUT/'vision-encoder.onnx'),providers=providers)
    ts=ort.InferenceSession(str(OUT/'text-encoder.onnx'),providers=providers)
    ds=ort.InferenceSession(str(OUT/'decoder.onnx'),providers=providers)
    vo=vs.run(None,{'images':pixels}); to=ts.run(None,{'input_ids':ids.cpu().numpy()})
    feed={name:value.astype(np.float32) for name,value in zip(
        ['fpn_feat_0','fpn_feat_1','fpn_feat_2','fpn_pos_0','fpn_pos_1','fpn_pos_2'],vo)}
    feed['language_features']=to[0].astype(np.float32); feed['language_mask']=to[1]
    feed={x.name:feed[x.name] for x in ds.get_inputs()}
    boxes,logits,presence,mask_logits=ds.run(None,feed)
    scores=(1/(1+np.exp(-logits[0,:,0])))*(1/(1+np.exp(-presence[0,0])))
    keep=scores>0.5
    if keep.any():
        max_probability=np.zeros((h,w),np.float32)
        for low_resolution in mask_logits[0,keep]:
            resized=torch.nn.functional.interpolate(
                torch.from_numpy(low_resolution)[None,None],(h,w),mode='bilinear',align_corners=False)
            probability=resized.sigmoid()[0,0].numpy()
            np.maximum(max_probability,probability,out=max_probability)
        union=(max_probability>0.5).astype(np.uint8)*255
    else:
        max_probability=np.zeros((h,w),np.float32)
        union=np.zeros((h,w),np.uint8)
    baseline=cv2.imread(str(PYTORCH_DIR/'mask.png'),cv2.IMREAD_GRAYSCALE)
    if baseline is None or baseline.shape != union.shape:
        raise RuntimeError('PyTorch baseline mask is missing or has a different shape; run run_pytorch_baseline.py first')
    inter=np.logical_and(union>0,baseline>0).sum(); total=np.logical_or(union>0,baseline>0).sum()
    sweep=[]
    if keep.any():
        for threshold in np.linspace(0.05,0.95,37):
            candidate=max_probability>threshold
            si=np.logical_and(candidate,baseline>0).sum(); su=np.logical_or(candidate,baseline>0).sum()
            sweep.append((float(si/su if su else 1.0),float(threshold),int(candidate.sum())))
    best=max(sweep) if sweep else (1.0,0.5,0)
    # Compare against the exact export-compatible PyTorch graph as a distinct
    # conversion metric; the default complex-RoPE baseline remains reported above.
    all_finite=bool(all(np.isfinite(x).all() for x in (boxes,logits,presence,mask_logits)))
    del vs,ts,ds,vo,to,feed,boxes,logits,presence,mask_logits
    m=load_model(); pt_pixels=torch.from_numpy(pixels).cuda(); pt_ids=ids
    with torch.inference_mode():
        pv=Vision(m)(pt_pixels); pt=Text(m)(pt_ids); po=Decoder(m)(*pv,*pt[:2])
    ps=(po[1][0,:,0].sigmoid()*po[2][0,0].sigmoid()).cpu().numpy(); pk=ps>0.5
    if pk.any():
        pu=np.zeros((h,w),bool)
        for low_resolution in po[3][0,pk].cpu():
            resized=torch.nn.functional.interpolate(
                low_resolution[None,None],(h,w),mode='bilinear',align_corners=False)
            pu|=resized.sigmoid()[0,0].numpy()>0.5
    else:
        pu=np.zeros((h,w),bool)
    oi=np.logical_and(pu,union>0).sum(); ou=np.logical_or(pu,union>0).sum()
    cv2.imwrite(str(OUT/'onnx_mask.png'),union)
    result['end_to_end']={'seconds':time.time()-started,'instance_count':int(keep.sum()),
        'scores':scores[keep].tolist(),'foreground_pixels':int((union>0).sum()),
        'pytorch_mask_iou':float(inter/total if total else 1.0),
        'export_graph_pytorch_iou':float(oi/ou if ou else 1.0),
        'best_threshold_iou':best[0],'best_mask_threshold':best[1],'best_threshold_pixels':best[2],
        'finite':all_finite}
    (OUT/'validation_metrics.json').write_text(json.dumps(result,indent=2),encoding='utf-8'); print(json.dumps(result,indent=2))
if __name__=='__main__': main()
