"""
    python experiments/mteb_eval_qrouter_forced.py --trained_checkpoint_path <root>/output/qrouter_sup/<run>/checkpoint-N --force_layer 16 --task_name SciFact NFCorpus ArguAna SCIDOCS

Scores every query with --force_layer only, ignoring the router. Results go to results_forced_L<layer>/ by default.
"""

import argparse
import sys
import traceback

import mteb
import torch

from mteb_eval_multilayer import resolve_multilayer_args
from mteb_eval_qrouter import QueryRouterEncoder
from mteb_eval_router import RouterMTEBWrapper


class ForcedLayerMTEBWrapper(RouterMTEBWrapper):
    def __init__(self, *args, force_layer, **kwargs):
        super().__init__(*args, **kwargs)
        self.layer_index = self.sae_layers.index(force_layer)

    def similarity(self, embeddings1, embeddings2):
        (q_parts, _), (d_parts, _) = self._parts(embeddings1), self._parts(embeddings2)
        return torch.mm(q_parts[self.layer_index], d_parts[self.layer_index].T)

    def similarity_pairwise(self, embeddings1, embeddings2):
        (q_parts, _), (d_parts, _) = self._parts(embeddings1), self._parts(embeddings2)
        return (q_parts[self.layer_index] * d_parts[self.layer_index]).sum(dim=-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--trained_checkpoint_path", type=str, required=True)
    parser.add_argument("--force_layer", type=int, required=True)
    parser.add_argument("--task_name", type=str, nargs="+",
                        default=["SciFact", "NFCorpus", "ArguAna", "SCIDOCS"])
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--query_top_k", type=int, default=40, help="Per layer; 0 disables pruning.")
    parser.add_argument("--doc_top_k", type=int, default=400, help="Per layer; 0 disables pruning.")
    parser.add_argument("--max_length", type=int, default=1024)
    args = parser.parse_args()
    args.query_top_k = args.query_top_k or None
    args.doc_top_k = args.doc_top_k or None
    args.output_dir = args.output_dir or f"results_forced_L{args.force_layer}"
    resolve_multilayer_args(args, parser)
    if args.force_layer not in args.sae_layers:
        parser.error(f"--force_layer {args.force_layer} not in {args.sae_layers}")

    try:
        encoder = QueryRouterEncoder(
            model_name_or_path=args.model_name_or_path,
            peft_model_name_or_path=args.peft_model_name_or_path,
            sae_weights_paths=args.sae_weights_paths,
            sae_layers=args.sae_layers,
            trained_checkpoint_path=args.trained_checkpoint_path,
            max_length=args.max_length,
        )
        model = ForcedLayerMTEBWrapper(encoder, args.sae_layers, query_top_k=args.query_top_k,
                                       doc_top_k=args.doc_top_k, max_length=args.max_length,
                                       force_layer=args.force_layer)
        tasks = mteb.get_tasks(tasks=args.task_name)
        evaluation = mteb.MTEB(tasks=tasks)
        print(f"Starting evaluation on {args.task_name} with layer {args.force_layer} forced", flush=True)
        results = evaluation.run(model, output_folder=args.output_dir, overwrite_results=True)
        print(f"Evaluation complete. Results: {results}", flush=True)
    except Exception:
        traceback.print_exc()
        sys.exit(1)
