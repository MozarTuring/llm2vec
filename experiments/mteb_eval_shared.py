"""
    python experiments/mteb_eval_shared.py --trained_checkpoint_path <root>/output/shared/<run>/checkpoint-N --task_name SciFact NFCorpus ArguAna SCIDOCS

Evaluates a run_shared_finetune.py checkpoint. Results go to results_shared/ by default.
"""

import argparse
import sys
import traceback

import mteb
import torch

from mteb_eval_multilayer import resolve_multilayer_args
from mteb_eval_qrouter import QueryRouterEncoder
from mteb_eval_router import RouterMTEBWrapper


class SharedExpertMTEBWrapper(RouterMTEBWrapper):
    def _gate(self, q_logits):
        probs = torch.softmax(q_logits.float(), dim=-1)
        extended = (probs.argmax(dim=-1) == 1).float()
        return probs[:, 1] * extended, extended

    def similarity(self, embeddings1, embeddings2):
        (q_parts, q_logits), (d_parts, _) = self._parts(embeddings1), self._parts(embeddings2)
        gate, extended = self._gate(q_logits)
        shared = torch.mm(q_parts[0].float(), d_parts[0].float().T)
        routed = torch.mm(q_parts[1].float(), d_parts[1].float().T)
        print(f"[DEBUG similarity] queries extended to L{self.sae_layers[1]}: {extended.mean().item():.4f}", flush=True)
        return shared + gate.unsqueeze(1) * routed

    def similarity_pairwise(self, embeddings1, embeddings2):
        (q_parts, q_logits), (d_parts, _) = self._parts(embeddings1), self._parts(embeddings2)
        gate, _ = self._gate(q_logits)
        shared = (q_parts[0].float() * d_parts[0].float()).sum(dim=-1)
        routed = (q_parts[1].float() * d_parts[1].float()).sum(dim=-1)
        return shared + gate * routed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained_checkpoint_path", type=str, required=True)
    parser.add_argument("--task_name", type=str, nargs="+",
                        default=["SciFact", "NFCorpus", "ArguAna", "SCIDOCS"])
    parser.add_argument("--output_dir", type=str, default="results_shared")
    parser.add_argument("--query_top_k", type=int, default=40, help="Per layer; 0 disables pruning.")
    parser.add_argument("--doc_top_k", type=int, default=400, help="Per layer; 0 disables pruning.")
    parser.add_argument("--max_length", type=int, default=1024)
    args = parser.parse_args()
    args.query_top_k = args.query_top_k or None
    args.doc_top_k = args.doc_top_k or None
    resolve_multilayer_args(args, parser)

    try:
        encoder = QueryRouterEncoder(
            model_name_or_path=args.model_name_or_path,
            peft_model_name_or_path=args.peft_model_name_or_path,
            sae_weights_paths=args.sae_weights_paths,
            sae_layers=args.sae_layers,
            trained_checkpoint_path=args.trained_checkpoint_path,
            max_length=args.max_length,
        )
        model = SharedExpertMTEBWrapper(encoder, args.sae_layers, query_top_k=args.query_top_k,
                                        doc_top_k=args.doc_top_k, max_length=args.max_length)
        tasks = mteb.get_tasks(tasks=args.task_name)
        evaluation = mteb.MTEB(tasks=tasks)
        print(f"Starting evaluation on {args.task_name}", flush=True)
        results = evaluation.run(model, output_folder=args.output_dir, overwrite_results=True)
        print(f"Evaluation complete. Results: {results}", flush=True)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
