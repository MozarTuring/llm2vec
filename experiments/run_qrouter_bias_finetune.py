"""
    torchrun --nproc_per_node=4 experiments/run_qrouter_bias_finetune.py --config train_configs/qrouter_bias/MetaLlama3.1-mntp-qrouter-bias-L16_26.json --hard_negatives_file <reranker_parts>/
"""

import argparse
import json
import logging
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

import torch
import torch.distributed as dist
from torch import nn

import transformers
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed

from peft import PeftModel
from safetensors.torch import safe_open

from run_qrouter_finetune import QueryRouterModel
from run_router_finetune import ProgressCallback, RouterTrainer
from run_trainenc_finetune import (
    ContrastiveCollator,
    DataArguments,
    MSMARCOHardNegDataset,
    ModelArguments,
    StopTrainingCallback,
    get_model_class,
    initialize_peft,
)

logger = logging.getLogger(__name__)


class BiasBalancedQueryRouterModel(QueryRouterModel):
    def init_selection_bias(self, n_layers, rate):
        self.register_buffer("selection_bias", torch.zeros(n_layers))
        self.bias_update_rate = rate

    def update_selection_bias(self, choice, n_layers):
        counts = torch.bincount(choice, minlength=n_layers).float()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(counts)
        share = counts / counts.sum()
        with torch.no_grad():
            self.selection_bias.add_(self.bias_update_rate * torch.sign(1.0 / n_layers - share))
        return share

    def save_peft_model(self, path):
        self.backbone.save_pretrained(path)
        torch.save({"state_dict": self.router.state_dict(), "sae_layers": self.sae_layers,
                    "router_layer": self.router_layer, "selection_bias": self.selection_bias.cpu()},
                   os.path.join(path, "router.pt"))

    def forward(self, features: List[Dict[str, torch.Tensor]], reranker_scores: torch.Tensor):
        q_vec, q_logits = self.encode(features[0])
        d_vecs = torch.stack([self.encode(f)[0] for f in features[1:]], dim=1)

        n_layers = q_logits.shape[-1]
        probs = torch.softmax(q_logits.float(), dim=-1)
        uniform = torch.rand_like(probs).clamp(min=1e-9, max=1 - 1e-7)
        gumbel = -torch.log(-torch.log(uniform))
        choice = (probs.clamp(min=1e-9).log() + self.selection_bias + gumbel).argmax(dim=-1)
        rows = torch.arange(choice.shape[0], device=choice.device)
        q_chosen = q_vec[rows, choice]
        d_chosen = d_vecs[rows, :, choice]
        gate = probs[rows, choice].unsqueeze(1)

        scores = (q_chosen.unsqueeze(1) * d_chosen).sum(dim=-1).float() * (gate / gate.detach())

        log_pred = torch.log_softmax(scores / self.temperature, dim=1)
        target_probs = torch.softmax(reranker_scores.to(scores.device), dim=1)
        kl_loss = nn.functional.kl_div(log_pred, target_probs, reduction="batchmean")

        routed = nn.functional.one_hot(choice, n_layers).float().mean(dim=0)

        query_flops = q_vec.new_zeros(())
        doc_flops = q_vec.new_zeros(())
        for i in range(n_layers):
            sel = choice == i
            if sel.any():
                query_flops = query_flops + routed[i] * self.flops_loss(q_chosen[sel])
                doc_flops = doc_flops + routed[i] * self.flops_loss(d_chosen[sel].flatten(0, 1))

        share = self.update_selection_bias(choice, n_layers) if self.training else routed

        if self.global_step < 20 or self.global_step % 200 == 0:
            routed_text = " ".join(f"L{layer}={share[i].item():.3f}" for i, layer in enumerate(self.sae_layers))
            mean_probs = " ".join(f"L{layer}={probs[:, i].mean().item():.3f}"
                                  for i, layer in enumerate(self.sae_layers))
            biases = " ".join(f"L{layer}={self.selection_bias[i].item():.3f}"
                              for i, layer in enumerate(self.sae_layers))
            entropy = -(probs * probs.clamp(min=1e-9).log()).sum(dim=-1).mean()
            print(f"[loss step={self.global_step}] kl={kl_loss.item():.4f} "
                  f"flops_q={query_flops.item():.1f} flops_d={doc_flops.item():.1f} "
                  f"queries routed {routed_text} mean router prob {mean_probs} selection bias {biases} "
                  f"router_entropy={entropy.item():.4f}", flush=True)

        loss = kl_loss + self.lambda_q * query_flops + self.lambda_d * doc_flops
        self.global_step += 1
        return (loss,)


@dataclass
class CustomArguments:
    lora_r: int = field(default=16)
    lora_alpha: int = field(default=None)
    lora_dropout: float = field(default=0.05)
    stop_after_n_steps: int = field(default=10000)


def main():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, required=True)
    pre_args, remaining_argv = pre_parser.parse_known_args()

    with open(os.path.abspath(pre_args.config)) as f:
        config_dict = json.load(f)

    sae_layers = sorted(config_dict.pop("sae_layers"))
    data_dir = os.environ["PKQ_DATA_DIR"]
    val = config_dict.get("peft_model_name_or_path")
    if val and not os.path.isabs(val):
        resolved = os.path.join(data_dir, val)
        if os.path.exists(resolved):
            print(f"Resolved peft_model_name_or_path: {val} -> {resolved}")
            config_dict["peft_model_name_or_path"] = resolved
    from huggingface_hub import hf_hub_download
    sae_expansion = config_dict.pop("sae_expansion", 8)
    sae_weights_paths = [
        hf_hub_download(
            f"OpenMOSS-Team/Llama3_1-8B-Base-LXR-{sae_expansion}x",
            f"Llama3_1-8B-Base-L{layer}R-{sae_expansion}x/checkpoints/final.safetensors",
            local_files_only=True,
        )
        for layer in sae_layers
    ]

    temperature = config_dict.pop("temperature")
    lambda_q = config_dict.pop("lambda_q")
    lambda_d = config_dict.pop("lambda_d")
    router_learning_rate = config_dict.pop("router_learning_rate")
    router_layer = config_dict.pop("router_layer")
    bias_update_rate = config_dict.pop("router_bias_update_rate")
    assert router_layer <= sae_layers[-1], (router_layer, sae_layers)
    config_dict.pop("flops_chunk_size", None)
    config_dict.pop("flops_warmup_steps", None)

    world_size = int(os.environ.get("WORLD_SIZE", 1))
    global_batch = config_dict.pop("global_batch_size")
    per_device = config_dict["per_device_train_batch_size"]
    assert global_batch % (per_device * world_size) == 0, (global_batch, per_device, world_size)
    config_dict["gradient_accumulation_steps"] = global_batch // (per_device * world_size)
    print(f"Global batch {global_batch} = {per_device} per device x {world_size} processes x "
          f"{config_dict['gradient_accumulation_steps']} accumulation steps")

    layers_tag = "+".join(str(layer) for layer in sae_layers)
    output_dir = f"output/qrouter_bias/Meta-Llama-3.1-8B-msmarco-mntp-L{layers_tag}-r{router_layer}"
    config_dict["output_dir"] = output_dir
    print(f"output_dir: {output_dir}")

    parser = HfArgumentParser((ModelArguments, DataArguments, transformers.TrainingArguments, CustomArguments))
    parser.set_defaults(**config_dict)
    for action in parser._actions:
        if action.dest in config_dict and action.required:
            action.required = False
    model_args, data_args, training_args, custom_args = parser.parse_args_into_dataclasses(args=remaining_argv)
    training_args.output_dir = output_dir
    if training_args.gradient_checkpointing:
        training_args.gradient_checkpointing_kwargs = {"use_reentrant": False}

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        handlers=[logging.StreamHandler(sys.stdout)],
    )
    if training_args.should_log:
        transformers.utils.logging.set_verbosity_info()
    log_level = training_args.get_process_log_level()
    logger.setLevel(log_level)
    transformers.utils.logging.set_verbosity(log_level)
    transformers.utils.logging.enable_default_handler()
    transformers.utils.logging.enable_explicit_format()
    set_seed(training_args.seed)

    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name or model_args.model_name_or_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    config = AutoConfig.from_pretrained(model_args.model_name_or_path)
    torch_dtype = (model_args.torch_dtype if model_args.torch_dtype in ["auto", None]
                   else getattr(torch, model_args.torch_dtype))
    model = get_model_class(config).from_pretrained(
        model_args.model_name_or_path,
        config=config,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=model_args.low_cpu_mem_usage,
        attn_implementation=model_args.attn_implementation,
    )
    if model_args.peft_model_name_or_path is not None:
        model = PeftModel.from_pretrained(model, model_args.peft_model_name_or_path)
        model = model.merge_and_unload()

    num_active = sae_layers[-1] + 1
    total_layers = len(model.layers)
    model.layers = model.layers[:num_active]
    model.norm = nn.Identity()
    import gc; gc.collect(); torch.cuda.empty_cache()
    print(f"Truncated model: kept layers 0-{sae_layers[-1]} ({num_active}/{total_layers})")

    model = initialize_peft(
        model,
        lora_r=custom_args.lora_r,
        lora_alpha=custom_args.lora_alpha or custom_args.lora_r,
        lora_dropout=custom_args.lora_dropout,
        layers_to_transform=list(range(num_active)),
    )

    saes, sae_norm_scales = nn.ModuleList(), []
    for path in sae_weights_paths:
        with safe_open(path, framework="pt") as f:
            weight, bias = f.get_tensor("encoder.weight"), f.get_tensor("encoder.bias")
        sae = nn.Linear(weight.shape[1], weight.shape[0])
        with torch.no_grad():
            sae.weight.copy_(weight)
            sae.bias.copy_(bias)
        sae.to(torch_dtype)
        sae.requires_grad_(False)
        saes.append(sae)
        with open(os.path.join(os.path.dirname(os.path.dirname(path)), "hyperparams.json")) as f:
            activation_norm = json.load(f)["dataset_average_activation_norm"]["in"]
        sae_norm_scales.append((config.hidden_size ** 0.5) / activation_norm)
        print(f"SAE {path}: activation_norm {activation_norm}, sae_norm_scale {sae_norm_scales[-1]}")

    router = nn.Linear(config.hidden_size, len(sae_layers))
    nn.init.zeros_(router.weight)
    nn.init.zeros_(router.bias)
    print(f"Query router at layer {router_layer} over layers {sae_layers}: lr {router_learning_rate}, "
          f"selection bias update rate {bias_update_rate}")

    router_model = BiasBalancedQueryRouterModel(
        config=config,
        backbone=model,
        saes=saes,
        router=router,
        sae_layers=sae_layers,
        sae_norm_scales=sae_norm_scales,
        temperature=temperature,
        lambda_q=lambda_q,
        lambda_d=lambda_d,
        bos_token_id=tokenizer.bos_token_id,
        tau_start=1.0,
        tau_end=1.0,
        balance_weight=0.0,
    )
    router_model.router_layer = router_layer
    router_model.init_selection_bias(len(sae_layers), bias_update_rate)

    train_dataset = MSMARCOHardNegDataset(
        file_path=data_args.hard_negatives_file,
        num_hard_negatives=data_args.num_hard_negatives,
    )
    data_collator = ContrastiveCollator(tokenizer=tokenizer, max_length=data_args.max_seq_length)

    trainer = RouterTrainer(
        model=router_model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=data_collator,
        tokenizer=tokenizer,
        sae_learning_rate=router_learning_rate,
    )
    trainer.add_callback(StopTrainingCallback(custom_args.stop_after_n_steps))
    trainer.add_callback(ProgressCallback(router_model))
    trainer.train()


if __name__ == "__main__":
    main()
