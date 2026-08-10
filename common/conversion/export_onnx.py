from __future__ import annotations
import json, shutil, time
import onnx, torch
from project_paths import ONNX_DIR, PRODUCTION_WEIGHT, TOKENIZER_JSON, add_sam3_source

add_sam3_source()
from sam3.model_builder import build_sam3_image_model
from sam3.model.data_misc import FindStage

OUT=ONNX_DIR
OPSET=20

def load_model():
    import sam3.model.vitdet as vitdet
    vitdet.addmm_act=lambda activation,linear,x: activation()(linear(x))
    m=build_sam3_image_model(checkpoint_path=None,load_from_HF=False,device='cpu',eval_mode=True).eval()
    c=torch.load(PRODUCTION_WEIGHT,map_location='cpu',weights_only=True,mmap=True)
    missing,unexpected=m.load_state_dict(c['model'],strict=True)
    if missing or unexpected:
        raise RuntimeError(f'production checkpoint mismatch: {missing=} {unexpected=}')
    del c
    # The official implementation provides a numerically equivalent real-valued
    # RoPE path specifically for graph export/compile compatibility.
    for block in m.backbone.vision_backbone.trunk.blocks:
        attn=block.attn
        if getattr(attn,'use_rope',False) and not getattr(attn,'use_ve_rope',False):
            attn.use_rope_real=True
            if not hasattr(attn,'freqs_cis_real'):
                attn.register_buffer('freqs_cis_real',attn.freqs_cis.real)
                attn.register_buffer('freqs_cis_imag',attn.freqs_cis.imag)
    return m.cuda().float().eval()

class Vision(torch.nn.Module):
    def __init__(self,m): super().__init__(); self.v=m.backbone.vision_backbone
    def forward(self,images):
        feats,pos,_,_=self.v(images)
        return feats[0],feats[1],feats[2],pos[0],pos[1],pos[2]

class Text(torch.nn.Module):
    def __init__(self,m): super().__init__(); self.e=m.backbone.language_backbone
    def forward(self,input_ids):
        embeds=self.e.encoder.token_embedding(input_ids)
        _,memory=self.e.encoder(input_ids)
        memory=self.e.resizer(memory.transpose(0,1))
        return memory,(input_ids==0),embeds.transpose(0,1)

class Decoder(torch.nn.Module):
    def __init__(self,m): super().__init__(); self.m=m
    def forward(self,f0,f1,f2,p0,p1,p2,language_features,language_mask):
        device=f0.device
        backbone={'vision_features':f2,'backbone_fpn':[f0,f1,f2],
                  'vision_pos_enc':[p0,p1,p2],
                  'language_features':language_features,'language_mask':language_mask}
        find=FindStage(img_ids=torch.zeros(1,device=device,dtype=torch.long),
            text_ids=torch.zeros(1,device=device,dtype=torch.long),
            input_boxes=None,input_boxes_mask=None,input_boxes_label=None,
            input_points=None,input_points_mask=None)
        img_feats=[x.flatten(2).permute(2,0,1) for x in (f0,f1,f2)]
        img_pos=[x.flatten(2).permute(2,0,1) for x in (p0,p1,p2)]
        ge=self.m.geometry_encoder
        geo=ge.cls_embed.weight.view(1,1,ge.d_model)
        geo_mask=torch.zeros(1,1,dtype=torch.bool,device=device)
        geo=ge.norm(ge.final_proj(geo))
        for layer in ge.encode:
            geo=layer(tgt=geo,memory=img_feats[-1],tgt_key_padding_mask=geo_mask,pos=img_pos[-1])
        geo=ge.encode_norm(geo)
        prompt=torch.cat([language_features,geo],dim=0)
        prompt_mask=torch.cat([language_mask,geo_mask],dim=1)
        backbone,enc,_=self.m._run_encoder(backbone,find,prompt,prompt_mask)
        out={'encoder_hidden_states':enc['encoder_hidden_states']}
        out,hs=self.m._run_decoder(pos_embed=enc['pos_embed'],memory=out['encoder_hidden_states'],
            src_mask=enc['padding_mask'],out=out,prompt=prompt,prompt_mask=prompt_mask,encoder_out=enc)
        self.m._run_segmentation_heads(out=out,backbone_out=backbone,img_ids=find.img_ids,
            vis_feat_sizes=enc['vis_feat_sizes'],encoder_hidden_states=out['encoder_hidden_states'],
            prompt=prompt,prompt_mask=prompt_mask,hs=hs)
        return out['pred_boxes'],out['pred_logits'],out['presence_logit_dec'],out['pred_masks']

def export(module,args,path,input_names,output_names):
    started=time.time()
    with torch.inference_mode():
        torch.onnx.export(module,args,str(path),opset_version=OPSET,input_names=input_names,
            output_names=output_names,dynamo=False,do_constant_folding=True,external_data=True)
    model=onnx.load(str(path),load_external_data=False); onnx.checker.check_model(model)
    return {'file':path.name,'bytes':path.stat().st_size,'opset':OPSET,
        'inputs':[x.name for x in model.graph.input],'outputs':[x.name for x in model.graph.output],
        'export_seconds':time.time()-started}

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    m=load_model(); metadata=[]
    metadata.append(export(Vision(m).eval(),torch.zeros(1,3,1008,1008,device='cuda',dtype=torch.float32),OUT/'vision-encoder.onnx',['images'],['fpn_feat_0','fpn_feat_1','fpn_feat_2','fpn_pos_0','fpn_pos_1','fpn_pos_2']))
    ids=m.backbone.language_backbone.tokenizer(['gold wire'],context_length=32).cuda()
    metadata.append(export(Text(m).eval(),ids,OUT/'text-encoder.onnx',['input_ids'],['language_features','language_mask','language_embeds']))
    image=torch.zeros(1,3,1008,1008,device='cuda',dtype=torch.float32)
    with torch.inference_mode():
        vf=Vision(m)(image); tf=Text(m)(ids)
        m=m.float()
        vf=tuple(x.float() for x in vf)
        tf=(tf[0].float(),tf[1],tf[2].float())
        test=Decoder(m).eval()(*vf,*tf[:2])
    print('decoder pytorch outputs',[(tuple(x.shape),str(x.dtype)) for x in test],flush=True)
    metadata.append(export(Decoder(m).eval(),(*vf,*tf[:2]),OUT/'decoder.onnx',
        ['fpn_feat_0','fpn_feat_1','fpn_feat_2','fpn_pos_0','fpn_pos_1','fpn_pos_2','language_features','language_mask'],
        ['pred_boxes','pred_logits','presence_logits','pred_masks']))
    shutil.copy2(TOKENIZER_JSON,OUT/'tokenizer.json')
    (OUT/'onnx_metadata.json').write_text(json.dumps({'source_weight':str(PRODUCTION_WEIGHT),'opset':OPSET,'models':metadata},indent=2),encoding='utf-8')
    print(json.dumps(metadata,indent=2))
if __name__=='__main__': main()
