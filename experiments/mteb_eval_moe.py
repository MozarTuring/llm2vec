"""
    python experiments/mteb_eval_moe.py --trained_checkpoint_path <root>/output/moe/<run>/checkpoint-N --task_name SciFact NFCorpus ArguAna SCIDOCS --query_top_k 40 --doc_top_k 400
"""

import argparse
import os
import sys
import traceback

import mteb
import torch
from torch import nn
from torch.nn.parallel import replicate

from mteb_eval_multilayer import MultilayerMTEBWrapper, resolve_multilayer_args
from mteb_eval_multilayer_perlayer import PerLayerEncoder
from run_moe_finetune import token_routing


class MoEEncodeModule(nn.Module):
    def __init__(self, module, router, router_layer):
        super().__init__()
        self.backbone = module.backbone
        self.saes = module.saes
        self.sae_layers = module.sae_layers
        self.sae_norm_scales = module.sae_norm_scales
        self.bos_token_id = module.bos_token_id
        self.router = router
        self.router_layer = router_layer

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask, output_hidden_states=True)
        pool_mask = attention_mask * (input_ids != self.bos_token_id)
        gates = token_routing(self.router, outputs.hidden_states[self.router_layer + 1], pool_mask, 0.0)[-1]
        pooled = []
        for i, (layer, sae, norm_scale) in enumerate(zip(self.sae_layers, self.saes, self.sae_norm_scales)):
            sae_out = torch.log(1 + torch.relu(sae(outputs.hidden_states[layer + 1] * norm_scale)))
            pooled.append((sae_out * gates[..., i:i + 1].to(sae_out.dtype)).max(dim=1)[0])
        return torch.cat(pooled, dim=-1)


class MoEEncoder(PerLayerEncoder):
    def __init__(self, *args, sae_layers, trained_checkpoint_path, **kwargs):
        super().__init__(*args, sae_layers=sae_layers, trained_checkpoint_path=trained_checkpoint_path, **kwargs)
        saved = torch.load(os.path.join(trained_checkpoint_path, "router.pt"), map_location="cpu")
        assert saved["sae_layers"] == sae_layers, (saved["sae_layers"], sae_layers)
        router = nn.Linear(self.encode_module.backbone.config.hidden_size, len(sae_layers), bias=False)
        router.load_state_dict(saved["state_dict"])
        print(f"Token router reads layer {saved['router_layer']}")
        module = MoEEncodeModule(self.encode_module, router, saved["router_layer"]).to(self.device).eval()
        self.encode_module = module
        self.replicas = None
        if self.num_gpus > 1:
            with torch.no_grad():
                self.replicas = replicate(module, self.device_ids, detach=True)
        self.gpu_modules = self.replicas if self.replicas is not None else [module]
        torch.cuda.empty_cache()
        self.bytes_per_token = self._calibrate_bytes_per_token()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained_checkpoint_path", type=str, required=True)
    parser.add_argument("--task_name", type=str, nargs="+",
                        default=["SciFact", "NFCorpus", "ArguAna", "SCIDOCS"])
    parser.add_argument("--output_dir", type=str, default="results_moe")
    parser.add_argument("--query_top_k", type=int, default=40, help="Per layer; 0 disables pruning.")
    parser.add_argument("--doc_top_k", type=int, default=400, help="Per layer; 0 disables pruning.")
    parser.add_argument("--max_length", type=int, default=1024)
    args = parser.parse_args()
    args.query_top_k = args.query_top_k or None
    args.doc_top_k = args.doc_top_k or None
    resolve_multilayer_args(args, parser)

    try:
        encoder = MoEEncoder(
            model_name_or_path=args.model_name_or_path,
            peft_model_name_or_path=args.peft_model_name_or_path,
            sae_weights_paths=args.sae_weights_paths,
            sae_layers=args.sae_layers,
            trained_checkpoint_path=args.trained_checkpoint_path,
            max_length=args.max_length,
        )
        model = MultilayerMTEBWrapper(encoder, args.sae_layers, query_top_k=args.query_top_k,
                                      doc_top_k=args.doc_top_k, max_length=args.max_length)
        tasks = mteb.get_tasks(tasks=args.task_name)
        evaluation = mteb.MTEB(tasks=tasks)
        print(f"Starting evaluation on {args.task_name}", flush=True)
        results = evaluation.run(model, output_folder=args.output_dir, overwrite_results=True)
        print(f"Evaluation complete. Results: {results}", flush=True)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
