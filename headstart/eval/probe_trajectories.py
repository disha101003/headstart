"""Inputs and native model setup shared by probe training and held-out evaluation."""
import torch
from headstart.eval.campaign import CONFIGS, REPOSITORY, probe_directory, probe_spec, read


def load_pair(spec):
    from headstart.training.common import load_target
    from headstart.models.drafters.generalized_drafter import load_native
    target,stops=load_target(spec['target'])
    kind='dspark' if 'dspark' in spec['name'] else 'deepspec_dflash'
    return target,stops,load_native(kind,spec['draft'],target.device),kind


@torch.inference_mode()
def generate(native,kind,target,ids,cap,stops,block_size,callback=None):
    if kind!='dflash':
        from headstart.models.drafters.native_generation import native_generate
        return native_generate(native,kind,target,ids,cap,stops,on_cycle=callback)
    from headstart.training.profiled_generation import dflash_generate_profiled
    def capture(row,block,logits,out):
        if row['verify_size']!=block_size or row['produced']!=row['accepted_drafts']+1:return
        if row['start']+1+row['produced']>=ids.shape[1]+cap:return
        emitted=block[0,1:1+row['accepted_drafts']].tolist()+[row['bonus']]
        if any(t in stops for t in emitted):return
        callback(block,logits,out.hidden_states,row['accepted_drafts'],row['bonus'])
    result=dflash_generate_profiled(native,target,ids,cap,stops,block_size=block_size,
             full_terminal_blocks=True,device_timing=False,on_cycle=capture if callback else None)
    return result.output_ids


def cycle_batch(block,logits,hidden,accepted,correction,layer):
    from headstart.runtime.branch_selection import proposal_inputs
    _,confidence,alternatives=proposal_inputs(logits,block[:,1:],block[:,0])
    return dict(h=hidden[layer][:,:-1],tokens=torch.cat([block[:,1:,None],alternatives[:,1:]],-1),
                confidence=confidence[:,1:],accepted=block.new_tensor([accepted]),correction=block.new_tensor([correction]))


def load_native_trajectory_models(spec):
    """Use the configured native DFlash checkpoint at its trained block width."""
    if spec["name"] not in ("4b-dflash", "4b-dflash-b16"):
        return load_pair(spec)
    from dflash.model import DFlashDraftModel
    from headstart.training.common import load_target

    target, stops = load_target(spec["target"])
    native = DFlashDraftModel.from_pretrained(spec["draft"], attn_implementation="sdpa", dtype=torch.bfloat16)
    if native.block_size != spec["block_size"]:
        raise ValueError("Native drafter block width mismatch")
    return target, stops, native.eval().requires_grad_(False).to(target.device), "dflash"


def probe_inputs(pair, splits):
    """Resolve the frozen pair configuration and verify the requested prompt splits."""
    from headstart.training import probe_fit as sweep

    from headstart.models import branch_selector as selector

    data = REPOSITORY / 'data/probe'
    spec = probe_spec(pair)
    out = probe_directory(pair)
    rows = {}
    pins = read(CONFIGS / 'prompt_hashes.json')
    for split in splits:
        path = data / (split + ".jsonl")
        if sweep.sha(path) != pins[f"data/probe/{split}.jsonl"]:
            raise ValueError(f"Prompt split changed: {split}")
        rows[split] = sweep.prompts(path)
    return sweep, selector, spec, rows, out


def trajectory_models(sweep, spec):
    """Load the matched drafter and verifier with the study's single-H200 settings."""
    sweep.configure_stable_numerics()
    if torch.cuda.device_count() != 1 or "H200" not in torch.cuda.get_device_name():
        raise RuntimeError("Run probe training or evaluation on one H200")
    return load_native_trajectory_models(spec)
