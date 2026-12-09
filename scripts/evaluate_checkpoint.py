"""Evaluate a trusted saved cube checkpoint on the shared held-out sample; never train."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from exact_table import ROOT, cube2, load_table
import midpoint_data as md
import midpoint_model as mm

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--distance', type=int, choices=range(1, 12), default=8)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--device', choices=['auto', 'cpu', 'cuda'], default='auto')
    parser.add_argument('--table-cache', default=None)
    parser.add_argument('--output', type=Path, default=ROOT / 'generated/evaluation.json')
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error('--batch-size must be positive')
    table = load_table(args.table_cache)
    cube2.MID_ROUND = 'floor'; cube2.WAYPOINT_K = 0
    samples = md.make_eval_sets(md.PairSampler(table), 20000, seed=12345)
    full = samples['test_heldout_G/uniform']
    mask = full['D'] == args.distance
    data = {k: v[mask] for k, v in full.items()}
    del samples, full
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=False)
    config = checkpoint.get('train_cfg', {})
    mm.set_out_init(config.get('out_init', 'A'))
    cube2.MID_ROUND = config.get('mid_round', 'floor')
    cube2.WAYPOINT_K = config.get('waypoint', 0)
    model = mm.MidpointTransformer(mm.ModelConfig(**checkpoint['model_cfg']))
    model.load_state_dict(checkpoint['model'])
    device = torch.device('cuda' if args.device == 'auto' and torch.cuda.is_available() else 'cpu' if args.device == 'auto' else args.device)
    torch.set_num_threads(2)
    model = model.to(device).eval()
    colors = mm.predict_colors(model, cube2.perms_to_color_ids(data['A']), cube2.perms_to_color_ids(data['B']), device, batch_size=args.batch_size)
    predicted, parse_ok = mm.colors_to_perms(colors)
    verified = cube2.verify_midpoints(table, data['A'], data['B'], predicted)
    legal = parse_ok & verified['legal']
    true_midpoint = legal & verified['true_midpoint']
    waypoint3 = legal & verified['geodesic'] & (verified['dAC'] == 3)
    configured = legal & verified['midpoint']
    result = dict(checkpoint=args.checkpoint.name, distance=args.distance, n=int(mask.sum()),
                  legal=int(legal.sum()), true_midpoint=int(true_midpoint.sum()),
                  waypoint3=int(waypoint3.sum()), configured_valid=int(configured.sum()),
                  waypoint_setting=cube2.WAYPOINT_K, device=str(device), inference_batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2)+'\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
