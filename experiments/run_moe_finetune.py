"""
    torchrun --nproc_per_node=1 experiments/run_moe_finetune.py --config train_configs/moe/MetaLlama3.1-mntp-moe-L16_26.json --hard_negatives_file <reranker_parts>/ --per_device_train_batch_size 32 --gradient_accumulation_steps 4
"""

import argparse
import json
import logging
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Dict, List

import torch
from torch import nn

import transformers
from transformers import AutoConfig, AutoTokenizer, HfArgumentParser, set_seed

from peft import PeftModel
from safetensors.torch import safe_open

from run_router_finetune import ProgressCallback, RouterModel, RouterTrainer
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


def token_routing(router, hidden, pool_mask, capacity_factor):
    x = nn.functional.layer_norm(hidden.float(), hidden.shape[-1:])
    logits = router(x)
    probs = torch.softmax(logits, dim=-1)
    n_experts = probs.shape[-1]
    valid = pool_mask.bool().unsqueeze(-1)
    dispatch = nn.functional.one_hot(probs.argmax(dim=-1), n_experts).to(probs.dtype) * valid
    kept = dispatch
    if capacity_factor > 0:
        capacity = math.ceil(capacity_factor * valid.sum().item() / n_experts)
        position = dispatch.flatten(0, 1).cumsum(dim=0).view_as(dispatch)
        kept = dispatch * (position <= capacity)
    return logits, probs, dispatch, kept, probs * kept


class MoERouterModel(RouterModel):
    router_layer = None
    capacity_factor = 0.0
    z_loss_weight = 0.0

    def encode(self, feature: Dict[str, torch.Tensor]):
        outputs = self.backbone(input_ids=feature["input_ids"], attention_mask=feature["attention_mask"],
                                output_hidden_states=True)
        pool_mask = feature["attention_mask"] * (feature["input_ids"] != self.bos_token_id)
        capacity_factor = self.capacity_factor if self.training else 0.0
        logits, probs, dispatch, kept, gates = token_routing(
            self.router, outputs.hidden_states[self.router_layer + 1], pool_mask, capacity_factor)
        vectors = []
        for i, (layer, sae, norm_scale) in enumerate(zip(self.sae_layers, self.saes, self.sae_norm_scales)):
            sae_out = torch.log(1 + torch.relu(sae(outputs.hidden_states[layer + 1] * norm_scale)))
            vectors.append((sae_out * gates[..., i:i + 1].to(sae_out.dtype)).max(dim=1)[0])
        valid = pool_mask.bool()
        stats = {
            "tokens": valid.sum().float(),
            "dispatch": dispatch.sum(dim=(0, 1)),
            "kept": kept.sum(dim=(0, 1)),
            "prob": (probs * valid.unsqueeze(-1)).sum(dim=(0, 1)),
            "z": (torch.logsumexp(logits, dim=-1) ** 2 * valid).sum(),
            "entropy": (-(probs * probs.clamp(min=1e-9).log()).sum(dim=-1) * valid).sum(),
            "mixed": ((dispatch.sum(dim=1) > 0).sum(dim=-1) > 1).float().sum(),
            "texts": torch.tensor(float(valid.shape[0]), device=valid.device),
        }
        return torch.stack(vectors, dim=1), stats

    def save_peft_model(self, path):
        self.backbone.save_pretrained(path)
        torch.save({"state_dict": self.router.state_dict(), "sae_layers": self.sae_layers,
                    "router_layer": self.router_layer},
                   os.path.join(path, "router.pt"))

    def forward(self, features: List[Dict[str, torch.Tensor]], reranker_scores: torch.Tensor):
        q_vec, q_stats = self.encode(features[0])
        d_encoded = [self.encode(f) for f in features[1:]]
        d_vecs = torch.stack([e[0] for e in d_encoded], dim=1)
        d_stats = {k: sum(e[1][k] for e in d_encoded) for k in q_stats}
        all_stats = {k: q_stats[k] + d_stats[k] for k in q_stats}

        scores = (q_vec.flatten(1).unsqueeze(1) * d_vecs.flatten(2)).sum(dim=-1).float()
        log_pred = torch.log_softmax(scores / self.temperature, dim=1)
        target_probs = torch.softmax(reranker_scores.to(scores.device).float(), dim=1)
        kl_loss = nn.functional.kl_div(log_pred, target_probs, reduction="batchmean")

        n_experts = len(self.sae_layers)
        tokens = all_stats["tokens"].clamp(min=1)
        routed = all_stats["dispatch"] / tokens
        mean_prob = all_stats["prob"] / tokens
        balance_loss = n_experts * (routed * mean_prob).sum()
        z_loss = all_stats["z"] / tokens

        query_flops = self.flops_loss(q_vec.flatten(1))
        doc_flops = self.flops_loss(d_vecs.flatten(0, 1).flatten(1))

        if self.global_step < 20 or self.global_step % 200 == 0:
            def share(stats, key):
                total = stats["tokens"].clamp(min=1)
                return " ".join(f"L{layer}={(stats[key][i] / total).item():.3f}"
                                for i, layer in enumerate(self.sae_layers))
            dropped = 1 - (all_stats["kept"].sum() / tokens).item()
            print(f"[loss step={self.global_step}] kl={kl_loss.item():.4f} balance={balance_loss.item():.4f} "
                  f"z={z_loss.item():.4f} flops_q={query_flops.item():.1f} flops_d={doc_flops.item():.1f} "
                  f"query tokens routed {share(q_stats, 'dispatch')} "
                  f"doc tokens routed {share(d_stats, 'dispatch')} "
                  f"mean router prob {share(all_stats, 'prob')} dropped={dropped:.3f} "
                  f"mixed queries={(q_stats['mixed'] / q_stats['texts']).item():.3f} "
                  f"mixed docs={(d_stats['mixed'] / d_stats['texts']).item():.3f} "
                  f"router_entropy={(all_stats['entropy'] / tokens).item():.4f}")

        loss = (kl_loss + self.lambda_q * query_flops + self.lambda_d * doc_flops
                + self.balance_weight * balance_loss + self.z_loss_weight * z_loss)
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
    router_layer = config_dict.pop("router_layer")
    capacity_factor = config_dict.pop("capacity_factor")
    balance_weight = config_dict.pop("router_balance_weight")
    z_loss_weight = config_dict.pop("router_z_loss_weight")
    assert router_layer <= sae_layers[-1], (router_layer, sae_layers)
    config_dict.pop("flops_chunk_size", None)
    config_dict.pop("flops_warmup_steps", None)

    layers_tag = "+".join(str(layer) for layer in sae_layers)
    output_dir = f"output/moe/Meta-Llama-3.1-8B-msmarco-mntp-L{layers_tag}-r{router_layer}"
    config_dict["output_dir"] = output_dir
    print(f"output_dir: {output_dir}")

    parser = HfArgumentParser((ModelArguments, DataArguments, transformers.TrainingArguments, CustomArguments))
    parser.set_defaults(**config_dict)
    for action in parser._actions:
        if action.dest in config_dict and action.required:
            action.required = False
    model_args, data_args, training_args, custom_args = parser.parse_args_into_dataclasses(args=remaining_argv)
    training_args.output_dir = output_dir
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    print(f"Global batch {training_args.per_device_train_batch_size * world_size * training_args.gradient_accumulation_steps}"
          f" = {training_args.per_device_train_batch_size} per device x {world_size} processes x "
          f"{training_args.gradient_accumulation_steps} accumulation steps")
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

    router = nn.Linear(config.hidden_size, len(sae_layers), bias=False)
    nn.init.trunc_normal_(router.weight, std=math.sqrt(0.1 / config.hidden_size))
    print(f"Token router at layer {router_layer} over layers {sae_layers}: lr {training_args.learning_rate}, "
          f"capacity factor {capacity_factor}, balance weight {balance_weight}, z-loss weight {z_loss_weight}")

    router_model = MoERouterModel(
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
        balance_weight=balance_weight,
    )
    router_model.router_layer = router_layer
    router_model.capacity_factor = capacity_factor
    router_model.z_loss_weight = z_loss_weight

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
        sae_learning_rate=training_args.learning_rate,
    )
    trainer.add_callback(StopTrainingCallback(custom_args.stop_after_n_steps))
    trainer.add_callback(ProgressCallback(router_model))
    trainer.train()


if __name__ == "__main__":
    main()
