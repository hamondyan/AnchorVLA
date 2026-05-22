#!/usr/bin/env python3
"""
Benchmark LeRobot dataloader throughput for AnchorVLA target extraction.

Run this on a compute node. By default the script refuses to run on
mgmtserver02 because it decodes videos and reads parquet files repeatedly.
"""

from __future__ import annotations

import argparse
import json
import socket
import time
from pathlib import Path

from omegaconf import OmegaConf
from torch.utils.data import DataLoader

from InternVLA.dataloader.lerobot_datasets import collate_fn, get_vla_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config-yaml", type=Path, required=True)
    parser.add_argument("--data-mix", type=str, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--num-batches", type=int, default=100)
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--return-state", action="store_true")
    parser.add_argument("--return-anchor-targets", action="store_true")
    parser.add_argument("--pin-memory", action="store_true")
    parser.add_argument("--allow-management-node", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    hostname = socket.gethostname()
    if hostname == "mgmtserver02" and not args.allow_management_node:
        raise SystemExit(
            "Refusing to run dataloader benchmark on mgmtserver02. "
            "Submit this script to a compute node, or pass --allow-management-node for a tiny manual smoke only."
        )

    cfg = OmegaConf.load(args.config_yaml)
    data_cfg = cfg.datasets.vla_data
    if args.data_mix is not None:
        data_cfg.data_mix = args.data_mix
    data_cfg.return_state = args.return_state
    data_cfg.return_anchor_targets = args.return_anchor_targets

    batch_size = args.batch_size or int(data_cfg.per_device_batch_size)
    dataset = get_vla_dataset(data_cfg=data_cfg)
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        collate_fn=collate_fn,
        num_workers=args.num_workers,
        pin_memory=args.pin_memory,
        persistent_workers=args.num_workers > 0,
    )

    iterator = iter(dataloader)
    for _ in range(args.warmup_batches):
        next(iterator)

    start = time.perf_counter()
    sample_count = 0
    for _ in range(args.num_batches):
        batch = next(iterator)
        sample_count += len(batch)
    elapsed = time.perf_counter() - start

    summary = {
        "hostname": hostname,
        "data_mix": str(data_cfg.data_mix),
        "batch_size": batch_size,
        "num_workers": args.num_workers,
        "num_batches": args.num_batches,
        "samples": sample_count,
        "elapsed_sec": elapsed,
        "samples_per_sec": sample_count / elapsed,
        "batches_per_sec": args.num_batches / elapsed,
        "return_state": args.return_state,
        "return_anchor_targets": args.return_anchor_targets,
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
