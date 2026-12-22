"""Bounded local continuation of a verified smoke checkpoint. No cloud clients."""
import argparse
import json
import random
import shutil
import time
from pathlib import Path

from fit.core.lineage import sha256
from fit.hybrid.activity import track
from fit.hybrid.prepare import atomic
from fit.hybrid.stream import Stream


def read(path):
    return json.loads(path.read_bytes())


def prepare(root, chat):
    from tokenizers import Tokenizer

    from fit.posttrain.data import assert_train_val_separation, load_sft_jsonl
    from fit.posttrain.template import get_template_preset, render_conversation
    source=root/"bulk"
    data=root/"night-data"
    data.mkdir(exist_ok=True)
    progress=read(source/"progress.json")
    manifest=read(root/"pilot/manifest.json")
    if sha256(source/"tokenizer.json")!=manifest["tokenizer_sha256"]:
        raise ValueError("Pilot vocabulary differs")
    shutil.copyfile(source/"tokenizer.json",data/"tokenizer.json")
    # Start well past the smoke sample. Both splits use the original stable document hashes.
    for split,indices in (("train",range(4,11)),("cooldown",range(1,2))):
        parts=[]
        n=67108864
        for idx in indices:
            assert progress["tokens"][split]>=(idx+1)*n
            name=f"{split}-{idx:05}.bin"
            src=source/name
            assert src.stat().st_size==2*(n+1)
            target=data/name
            if not target.exists():
                shutil.copyfile(src,target)
            digest=sha256(src)
            if sha256(target)!=digest:
                raise ValueError(name)
            parts.append({"file":name,"tokens":n,"sha256":digest})
        manifest["shards"][split]=parts
        manifest["tokens"][split]=n*len(parts)
    for part in manifest["shards"]["val"]:
        shutil.copyfile(root/"pilot"/part["file"],data/part["file"])
    manifest["limits"]=manifest["tokens"]
    atomic(data/"manifest.json",manifest)
    for split in manifest["tokens"]:
        s=Stream(data,split)
        assert s.next(1).max()<32768
        s.close()
    train=chat/"train.jsonl"
    val=chat/"validation.jsonl"
    examples=load_sft_jsonl(train)
    valid=load_sft_jsonl(val)
    assert_train_val_separation(examples,valid,train_path=train,val_path=val)
    tok=Tokenizer.from_file(str(data/"tokenizer.json"))
    preset=get_template_preset("thai_chat")
    rendered=[render_conversation(ex.messages,tok,preset,special_tokens=["<|bos|>","<|eos|>","<|pad|>","<|unk|>"],max_seq_len=1024,include_spans=False) for ex in examples]
    lines=val.open(encoding="utf8").readlines()
    random.Random(470).shuffle(lines)
    for name,subset in [("dev",lines[:160]),("test",lines[160:])]:
        (data/f"{name}.jsonl").write_text("".join(line.rstrip("\n")+"\n" for line in subset),"utf8")
    audit={"train":len(examples),"validation":len(valid),"supervised":sum(x.supervised_tokens for x in rendered),
           "truncated":sum(x.truncated for x in rendered),"tokens":manifest["tokens"]}
    atomic(data/"audit.json",audit)
    print(audit)


def pretrain(root,end,full=False):
    import torch
    from torch.nn import functional as F

    from fit.hybrid.train import configuration, export, recipe_path, restore, save
    from fit.modeling.transformer import DecoderOnlyLM
    folder=root/"night-base"
    folder.mkdir(exist_ok=True)
    data=root/"night-data"
    pilot=root/"smoke"
    cfg=configuration(recipe_path())
    assert read(pilot/"plan.json")["config"]==sha256(recipe_path())
    assert read(pilot/"gate.json")["passed"]
    device=torch.device("cuda:0")
    model=DecoderOnlyLM(cfg).to(device)
    model.grad_checkpointing="full" if full else "selective"
    groups=[{"params":[p for p in model.parameters() if (p.ndim>1)==dec],"weight_decay":.1 if dec else 0.} for dec in (True,False)]
    opt=torch.optim.AdamW(groups,lr=.0003,betas=(.9,.95),eps=1e-8,fused=True,foreach=False)
    parent=read(pilot/"latest.json")
    sig=parent["sha256"]+sha256(data/"manifest.json")+str(end)
    if (folder/"latest.json").exists():
        split=read(folder/"latest.json")["cursor"]["split"]
        stream=Stream(data,split)
        step,_=restore(folder,model,opt,stream,sig,device)
    else:
        original=Stream(root/"pilot")
        step,replayed=restore(pilot,model,opt,original,parent["signature"],device)
        assert replayed and original.pos==read(pilot/"gate.json")["tokens"]
        original.close()
        stream=Stream(data)
    validation=Stream(data,"val")
    heldout=torch.from_numpy(validation.next(16)).to(device)
    validation.close()
    scale=16384
    def loss(m, batch):
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            logits=m(batch[:,:-1],return_logits=True,compute_loss=False).logits
            return F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
    @torch.no_grad()
    def validate(m, val_batch):
        m.eval()
        value=sum(float(loss(m, b)) for b in val_batch.split(1))/len(val_batch)
        m.train()
        print("step",step,"held-out loss",value,flush=True)
        with (folder/"validation.jsonl").open("a") as f:
            print(json.dumps({"step":step,"val_loss":value,"tokens":step*scale}),file=f)
        best=folder/"best.json"
        if not best.exists() or value<read(best)["val_loss"]:
            export(folder,m,cfg,data,step,step*scale)
            atomic(best,{"step":step,"val_loss":value,"tokens":step*scale})
    with track(folder, "bulk", device="GPU 0"):
        validate()
        last=start=time.time()
        initial=step
        while time.time()<end and not (root/"NIGHT_STOP").exists():
            now=time.time()
            if stream.split=="train" and now>=end-3600:
                stream.close()
                stream=Stream(data,"cooldown")
            lr=.0003*(.1+.9*min(1.,max(0.,(end-now)/3600)))
            for group in opt.param_groups:
                group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            total=torch.zeros((),device=device)
            block=torch.from_numpy(stream.next(8)).to(device)
            for item in block.split(1):
                l=loss(model, item)/8
                total+=l.detach()
                l.backward()
                del l
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            value=total.item()
            elapsed=time.time()-start
            rate=(step-initial)*scale/max(.001,elapsed)
            row={"step":step,"tokens":step*scale,"loss":value,"grad_norm":norm.item(),"lr":lr,"tokens_s":round(scale/(time.time()-now)),"mean_tps":round(rate),"split":stream.split}
            with (folder/"metrics.jsonl").open("a") as log:
                print(json.dumps(row,allow_nan=False),file=log)
            if step==initial+1 or step%25==0:
                atomic(folder/"plan.json",{"steps":step+round(max(0,end-time.time())*rate/scale),"batch":8,"end":end})
                print(row,flush=True)
            if time.time()-last>=1800:
                opt.zero_grad(set_to_none=True)
                save(folder,model,opt,stream,step,sig,True,device)
                validate(model, heldout)
                last=time.time()
        opt.zero_grad(set_to_none=True)
        save(folder,model,opt,stream,step,sig,True,device)
        validate(model, heldout)
        stream.close()


def tune(root,chat,end,small=False):
    import torch

    from fit.hybrid.local import import_project
    from fit.posttrain.sft import SFTConfig, run_sft
    from fit.posttrain.template import get_template_preset
    project=root/"night-chat"
    if not (project/"fit.yaml").exists():
        import_project(root/"night-base/export",project)
    control=root/"night-control.json"
    if control.exists():
        control.unlink()
    def progress(row):
        if time.time()>=end-360 or (root/"NIGHT_STOP").exists():
            atomic(control,{"action":"stop"})
        if row.get("details",{}).get("step"):
            atomic(root/"night-sft.json",row)
    def _run_once(use_small):
        cfg=SFTConfig(dataset_path=str(chat/"train.jsonl"),validation_path=str(root/"night-data/dev.jsonl"),
             parent_checkpoint_path=str(next((project/"checkpoints/hybrid").glob("step_*"))),
             template=get_template_preset("thai_chat"),device="cuda:0",batch_size=1 if use_small else 2,
             grad_accum_steps=8 if use_small else 4,learning_rate=4e-5,warmup_ratio=.05,epochs=1,
             max_seq_len=1024,eval_every_steps=400,save_every_steps=400,seed=470)
        return run_sft(project,cfg,progress_cb=progress,control_file=control)
    with track(project, "sft", device="GPU 0"):
        try:
            result=_run_once(small)
        except torch.cuda.OutOfMemoryError:
            if small:
                raise
            torch.cuda.empty_cache()
            print("SFT batch_size=2 OOM on 16GB VRAM; retrying with batch_size=1, grad_accum_steps=8",flush=True)
            result=_run_once(True)
    result.pop("history",None)
    atomic(root/"night-sft-result.json",result)


def select(root):
    from fit.hybrid.local import evaluate
    project=root/"night-chat"
    choices=[]
    for f in project.glob("checkpoints/sft_*/step_*/posttrain_meta.json"):
        meta=read(f)
        step=int(f.parent.name.split("_")[-1])
        if step%400==0 or step==2185:
            value=meta["metrics"].get("val_loss")
            if value is not None:
                choices.append((value,str(f.parent)))
    if not choices:
        choices=[(None,str(max(project.glob("checkpoints/sft_*/step_*"),key=lambda f:f.stat().st_mtime)))]
    best=min(choices, key=lambda x: (x[0] is None, x[0] if x[0] is not None else float("inf")))
    atomic(root/"night-selected.json",{"checkpoint":best[1],"dev_loss":best[0],"candidates":choices})
    with track(project, "eval", device="GPU 0"):
        evaluate(project,root/"night-data/test.jsonl",Path(best[1]))


def wait_for_smoke(root, deadline):
    gate=root/"smoke/gate.json"
    print("Waiting for smoke gate:",gate,flush=True)
    while time.time()<deadline and not (root/"NIGHT_STOP").exists():
        if gate.exists():
            data=read(gate)
            if data.get("passed"):
                print("Smoke gate passed:",data,flush=True)
                return True
            raise RuntimeError(f"Smoke gate failed: {data}")
        time.sleep(30)
    return False


def extend(root,chat,pretrain_end,deadline,small_sft=False):
    import torch
    from torch.nn import functional as F

    from fit.hybrid.train import configuration, export, recipe_path, restore, save
    from fit.modeling.transformer import DecoderOnlyLM
    folder=root/"night-base"
    data=root/"night-data"
    cfg=configuration(recipe_path())
    device=torch.device("cuda:0")
    model=DecoderOnlyLM(cfg).to(device)
    model.grad_checkpointing="selective"
    groups=[{"params":[p for p in model.parameters() if (p.ndim>1)==dec],"weight_decay":.1 if dec else 0.} for dec in (True,False)]
    opt=torch.optim.AdamW(groups,lr=.00025,betas=(.9,.95),eps=1e-8,fused=True,foreach=False)
    latest=read(folder/"latest.json")
    prev_cooldown_offset=int(latest["cursor"]["offset"]) if latest["cursor"]["split"]=="cooldown" else 25493504
    tmp_stream=Stream(data,latest["cursor"]["split"])
    step,_=restore(folder,model,opt,tmp_stream,latest["signature"],device)
    tmp_stream.close()
    # Jump to unseen train shard 2 (0% overlap with earlier 95M train tokens)
    stream=Stream(data,"train")
    stream.restore({"manifest":stream.digest,"split":"train","tokens":2*67108864,"shard":2,"offset":0})
    sig=latest["sha256"]+sha256(data/"manifest.json")+str(pretrain_end)
    validation=Stream(data,"val")
    heldout=torch.from_numpy(validation.next(16)).to(device)
    validation.close()
    scale=16384
    cooldown_s=1500.0
    peak_lr=0.00025
    def loss(m, batch):
        with torch.autocast("cuda",dtype=torch.bfloat16,cache_enabled=False):
            logits=m(batch[:,:-1],return_logits=True,compute_loss=False).logits
            return F.cross_entropy(logits.flatten(0,1),batch[:,1:].flatten())
    @torch.no_grad()
    def validate(m, val_batch):
        m.eval()
        value=sum(float(loss(m, b)) for b in val_batch.split(1))/len(val_batch)
        m.train()
        print("step",step,"held-out loss",value,flush=True)
        with (folder/"validation.jsonl").open("a") as f:
            print(json.dumps({"step":step,"val_loss":value,"tokens":step*scale}),file=f)
        best=folder/"best.json"
        if not best.exists() or value<read(best)["val_loss"]:
            export(folder,m,cfg,data,step,step*scale)
            atomic(best,{"step":step,"val_loss":value,"tokens":step*scale})
    with track(folder, "bulk", device="GPU 0"):
        last=start=time.time()
        initial=step
        while time.time()<pretrain_end and not (root/"NIGHT_STOP").exists():
            now=time.time()
            if stream.split=="train" and now>=pretrain_end-cooldown_s:
                stream.close()
                stream=Stream(data,"cooldown")
                stream.restore({"manifest":stream.digest,"split":"cooldown","tokens":prev_cooldown_offset,"shard":0,"offset":prev_cooldown_offset})
            lr=peak_lr*(.1+.9*min(1.,max(0.,(pretrain_end-now)/cooldown_s)))
            for group in opt.param_groups:
                group["lr"]=lr
            opt.zero_grad(set_to_none=True)
            total=torch.zeros((),device=device)
            block=torch.from_numpy(stream.next(8)).to(device)
            for item in block.split(1):
                l=loss(model, item)/8
                total+=l.detach()
                l.backward()
                del l
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            step+=1
            value=total.item()
            elapsed=time.time()-start
            rate=(step-initial)*scale/max(.001,elapsed)
            row={"step":step,"tokens":step*scale,"loss":value,"grad_norm":norm.item(),"lr":lr,"tokens_s":round(scale/(time.time()-now)),"mean_tps":round(rate),"split":stream.split}
            with (folder/"metrics.jsonl").open("a") as log:
                print(json.dumps(row,allow_nan=False),file=log)
            if step==initial+1 or step%25==0:
                atomic(folder/"plan.json",{"steps":step+round(max(0,pretrain_end-time.time())*rate/scale),"batch":8,"end":pretrain_end})
                print(row,flush=True)
            if time.time()-last>=1500:
                opt.zero_grad(set_to_none=True)
                save(folder,model,opt,stream,step,sig,True,device)
                validate(model, heldout)
                last=time.time()
        opt.zero_grad(set_to_none=True)
        save(folder,model,opt,stream,step,sig,True,device)
        validate(model, heldout)
        stream.close()
    del model,opt,heldout
    torch.cuda.empty_cache()
    if not (root/"NIGHT_STOP").exists() and time.time()<deadline-900:
        from fit.hybrid.local import evaluate, import_project
        from fit.posttrain.sft import SFTConfig, run_sft
        from fit.posttrain.template import get_template_preset
        project=root/"night-chat-v2"
        if not (project/"fit.yaml").exists():
            import_project(root/"night-base/export",project)
        control=root/"night-control-v2.json"
        if control.exists():
            control.unlink()
        def progress(row):
            if time.time()>=deadline-360 or (root/"NIGHT_STOP").exists():
                atomic(control,{"action":"stop"})
            if row.get("details",{}).get("step"):
                atomic(root/"night-sft-v2.json",row)
        def _run_once(use_small):
            sft_cfg=SFTConfig(dataset_path=str(chat/"train.jsonl"),validation_path=str(root/"night-data/dev.jsonl"),
                 parent_checkpoint_path=str(next((project/"checkpoints/hybrid").glob("step_*"))),
                 template=get_template_preset("thai_chat"),device="cuda:0",batch_size=1 if use_small else 2,
                 grad_accum_steps=8 if use_small else 4,learning_rate=3.5e-5,warmup_ratio=.05,epochs=1,
                 max_seq_len=1024,eval_every_steps=400,save_every_steps=400,seed=471)
            return run_sft(project,sft_cfg,progress_cb=progress,control_file=control)
        with track(project, "sft", device="GPU 0"):
            try:
                result=_run_once(small_sft)
            except torch.cuda.OutOfMemoryError:
                if small_sft:
                    raise
                torch.cuda.empty_cache()
                result=_run_once(True)
        result.pop("history",None)
        atomic(root/"night-sft-v2-result.json",result)
        choices=[]
        for f in project.glob("checkpoints/sft_*/step_*/posttrain_meta.json"):
            meta=read(f)
            st_num=int(f.parent.name.split("_")[-1])
            if st_num%400==0 or st_num==2185:
                val_l=meta["metrics"].get("val_loss")
                if val_l is not None:
                    choices.append((val_l,str(f.parent)))
        if not choices:
            choices=[(None,str(max(project.glob("checkpoints/sft_*/step_*"),key=lambda f:f.stat().st_mtime)))]
        best=min(choices, key=lambda x: (x[0] is None, x[0] if x[0] is not None else float("inf")))
        atomic(root/"night-selected-v2.json",{"checkpoint":best[1],"dev_loss":best[0],"candidates":choices})
        with track(project, "eval", device="GPU 0"):
            evaluate(project,root/"night-data/test.jsonl",Path(best[1]))


def main():
    from fit.hybrid.paths import default_corpus_root, default_hybrid_root

    def_root = default_hybrid_root()
    def_chat = default_corpus_root() / "fit_chat_th_v1" / "ready"

    parser=argparse.ArgumentParser(description="Bounded local 470M Thai overnight trainer")
    sub=parser.add_subparsers(dest="cmd",required=True)

    p_prep=sub.add_parser("prepare")
    p_prep.add_argument("--root",type=Path,default=def_root)
    p_prep.add_argument("--chat",type=Path,default=def_chat)

    p_pre=sub.add_parser("pretrain")
    p_pre.add_argument("--root",type=Path,default=def_root)
    p_pre.add_argument("--end-ts",type=float,required=True)
    p_pre.add_argument("--full",action="store_true")

    p_tune=sub.add_parser("tune")
    p_tune.add_argument("--root",type=Path,default=def_root)
    p_tune.add_argument("--chat",type=Path,default=def_chat)
    p_tune.add_argument("--end-ts",type=float,required=True)
    p_tune.add_argument("--small",action="store_true")

    p_sel=sub.add_parser("select")
    p_sel.add_argument("--root",type=Path,default=def_root)

    p_run=sub.add_parser("run")
    p_run.add_argument("--root",type=Path,default=def_root)
    p_run.add_argument("--chat",type=Path,default=def_chat)
    p_run.add_argument("--pretrain-end-ts",type=float,required=True)
    p_run.add_argument("--deadline-ts",type=float,required=True)
    p_run.add_argument("--small-sft",action="store_true")

    p_ext=sub.add_parser("extend")
    p_ext.add_argument("--root",type=Path,default=def_root)
    p_ext.add_argument("--chat",type=Path,default=def_chat)
    p_ext.add_argument("--pretrain-end-ts",type=float,required=True)
    p_ext.add_argument("--deadline-ts",type=float,required=True)
    p_ext.add_argument("--small-sft",action="store_true")

    args=parser.parse_args()
    if args.cmd=="prepare":
        prepare(args.root,args.chat)
    elif args.cmd=="pretrain":
        pretrain(args.root,args.end_ts,full=args.full)
    elif args.cmd=="tune":
        tune(args.root,args.chat,args.end_ts,small=args.small)
    elif args.cmd=="select":
        select(args.root)
    elif args.cmd=="extend":
        extend(args.root,args.chat,args.pretrain_end_ts,args.deadline_ts,small_sft=args.small_sft)
    elif args.cmd=="run":
        if not (args.root/"night-data/audit.json").exists():
            prepare(args.root,args.chat)
        if not wait_for_smoke(args.root,args.pretrain_end_ts):
            print("Stopped before smoke gate passed.",flush=True)
            return
        pretrain(args.root,args.pretrain_end_ts)
        if not (args.root/"NIGHT_STOP").exists() and time.time()<args.deadline_ts-900:
            tune(args.root,args.chat,args.deadline_ts,small=args.small_sft)
            select(args.root)


if __name__=="__main__":
    main()


