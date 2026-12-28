import tempfile
import unittest
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen2Config,Qwen2ForCausalLM, LlamaConfig,LlamaForCausalLM
from experiments.scaling.scale_data import samples
from experiments.scaling.scale_config import JOBS,settings
from experiments.frameworks.base_gpu import plan


class ScaleTests(unittest.TestCase):
    def test_order(self):
        rows=[(list(range(i)),[1.]) for i in range(40,1200)]
        def groups(micro,cap):
            return [[len(x) for b in g for x,_ in b] for g in plan(micro,42,rows.copy(),cap)]
        self.assertEqual(groups(8,16384),groups(1,4096))
        self.assertTrue(all(settings(k)[-1]==('qlora',1,4096,True) for k in JOBS))

    def test_special(self):
        for q,eos in [(True,151643),(True,151645),(False,32021),(False,32014)]:
            ids,w=next(samples(q,eos))
            self.assertEqual(ids[-1],eos)
            self.assertEqual(ids[0],151643 if q else 32013)
            self.assertTrue(len(ids)>len(w)>1)

    def test_adapter_and_selected_positions(self):
        for cfg,cls in [(Qwen2Config,Qwen2ForCausalLM),(LlamaConfig,LlamaForCausalLM)]:
            config=cfg(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
                       num_attention_heads=4,num_key_value_heads=2,use_cache=False)
            model=cls(config)
            adapter=get_peft_model(model,LoraConfig(task_type='CAUSAL_LM',r=4,lora_alpha=8,
                           target_modules=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj']))
            raw=adapter.get_base_model()
            ids=torch.tensor([[1,2,3,4,5],[1,3,4,5,0]])
            labels=torch.tensor([[-100,-100,-100,4,5],[-100,-100,4,5,-100]])
            full=adapter(input_ids=ids,labels=labels).loss
            raw.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
            hidden=raw.model(input_ids=ids).last_hidden_state.flatten(0,1)
            idx=torch.tensor([3,4,7,8])
            selected=torch.nn.functional.cross_entropy(raw.lm_head(hidden[idx-1]),ids.flatten()[idx])
            torch.testing.assert_close(selected,full)
            selected.backward()
            self.assertTrue(all(p.grad is not None for p in adapter.parameters() if p.requires_grad))
            with tempfile.TemporaryDirectory() as d:
                adapter.save_pretrained(d,safe_serialization=True)
                self.assertTrue(Path(d,'adapter_model.safetensors').exists())
                PeftModel.from_pretrained(cls(config),d)
