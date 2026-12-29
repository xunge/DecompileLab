"""Small CPU regression test for the Jiutian adapter and export path."""
import tempfile

import torch
from transformers import AutoModelForCausalLM,Qwen2Config

from experiments.addons.model import apply_jt_norm


def test_norm_export():
    cfg=Qwen2Config(hidden_size=32,num_attention_heads=4,num_key_value_heads=2,
                    num_hidden_layers=1,intermediate_size=64,vocab_size=80,
                    jiutian_norm=True,rms_norm_eps=1e-5)
    model=AutoModelForCausalLM.from_config(cfg)
    apply_jt_norm(model)
    x=torch.full((2,32),1e-5)
    torch.testing.assert_close(model.model.norm(x),torch.full_like(x,0.5))
    ids=torch.tensor([[1,2,3]])
    y=model(ids).logits
    y.sum().backward()
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        loaded=AutoModelForCausalLM.from_pretrained(d)
        assert loaded.config.jiutian_norm
        apply_jt_norm(loaded)
        torch.testing.assert_close(y,loaded(ids).logits)


if __name__=='__main__':
    test_norm_export()
