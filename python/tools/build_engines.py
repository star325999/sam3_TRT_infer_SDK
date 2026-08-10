from __future__ import annotations
import json,os,shutil,subprocess,time
from pathlib import Path
import onnx

PYTHON_ROOT=Path(__file__).resolve().parents[1]
PROJECT_ROOT=PYTHON_ROOT.parent
ONNX_DIR=PROJECT_ROOT/'common'/'.artifacts'/'onnx'
MODEL_DIR=PYTHON_ROOT/'.artifacts'/'models'
LOG_DIR=PYTHON_ROOT/'.artifacts'/'logs'
TRT_ROOT=Path(os.environ.get('SAM3_TRT_ROOT','')).expanduser()
TRTEXEC=TRT_ROOT/'bin'/'trtexec.exe'
PRECISION_BY_ENGINE={
    # A separately exported FP16-checkpoint engine set was tested on the real
    # acceptance image. At threshold 0.5 it returned zero instances while FP32
    # returned one; at diagnostic threshold 0.3 its mask had zero IoU with both
    # FP16 ORT and FP32 TRT. Keep the production pipeline in FP32.
    'vision-encoder':'fp32',
    'text-encoder':'fp32',
    'decoder':'fp32',
}

def graph_io(path):
    m=onnx.load(str(path),load_external_data=False)
    def info(v):
        return {'name':v.name,'shape':[d.dim_value or d.dim_param for d in v.type.tensor_type.shape.dim],
                'dtype':v.type.tensor_type.elem_type}
    return [info(x) for x in m.graph.input],[info(x) for x in m.graph.output]

def main():
    if not TRTEXEC.is_file():
        raise RuntimeError("Set SAM3_TRT_ROOT to the TensorRT-10.16.1.11 directory containing bin/trtexec.exe")
    MODEL_DIR.mkdir(parents=True,exist_ok=True); LOG_DIR.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy(); env['PATH']=str(TRT_ROOT/'bin')+os.pathsep+env.get('PATH','')
    records=[]
    for stem in ('vision-encoder','text-encoder','decoder'):
        src=ONNX_DIR/f'{stem}.onnx'; dst=MODEL_DIR/f'{stem}.engine'; log=LOG_DIR/f'build_{stem}.log'
        precision=PRECISION_BY_ENGINE[stem]
        cmd=[str(TRTEXEC),f'--onnx={src}',f'--saveEngine={dst}']
        if precision=='fp16': cmd.append('--fp16')
        cmd += ['--memPoolSize=workspace:8G','--skipInference']
        started=time.time(); p=subprocess.run(cmd,capture_output=True,text=True,env=env,timeout=3600)
        log.write_text(p.stdout+'\n'+p.stderr,encoding='utf-8',errors='replace')
        if p.returncode or not dst.is_file() or dst.stat().st_size<1024:
            raise RuntimeError(f'{stem} build failed rc={p.returncode}; see {log}')
        import tensorrt as trt
        logger=trt.Logger(trt.Logger.ERROR)
        with trt.Runtime(logger) as runtime: engine=runtime.deserialize_cuda_engine(dst.read_bytes())
        if engine is None: raise RuntimeError(f'{stem} engine deserialization failed')
        inputs,outputs=graph_io(src)
        records.append({'engine':dst.name,'bytes':dst.stat().st_size,'onnx':str(src),'precision':precision,
            'build_seconds':time.time()-started,'command':cmd,'inputs':inputs,'outputs':outputs,
            'engine_io':[{'name':engine.get_tensor_name(i),'shape':list(engine.get_tensor_shape(engine.get_tensor_name(i))),
                'dtype':str(engine.get_tensor_dtype(engine.get_tensor_name(i))),'mode':str(engine.get_tensor_mode(engine.get_tensor_name(i)))} for i in range(engine.num_io_tensors)]})
        print(stem,'built',dst.stat().st_size,'bytes')
    import tensorrt as trt, torch
    meta={'tensorrt':trt.__version__,'gpu':torch.cuda.get_device_name(0),'compute_capability':torch.cuda.get_device_capability(0),'engines':records}
    (MODEL_DIR/'engine_metadata.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
    shutil.copy2(PYTHON_ROOT/'src'/'sam3_sdk'/'resources'/'bpe_simple_vocab_16e6.txt.gz',
                 MODEL_DIR/'bpe_simple_vocab_16e6.txt.gz')
    print(json.dumps(meta,indent=2))
if __name__=='__main__': main()
