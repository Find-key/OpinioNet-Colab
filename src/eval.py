from pytorch_pretrained_bert import BertTokenizer
from dataset import ReviewDataset, ID2MAKUP, ID2P
from model import OpinioNet
from config import (
	DEFAULT_PRETRAINED_MODEL_PATH,
	DEFAULT_SAVING_DIR,
	DEFAULT_SUBMIT_DIR,
	DEFAULT_BEST_MODEL_NAME,
	DEFAULT_NUM_WORKERS,
)

import torch
from torch.utils.data import DataLoader

from tqdm import tqdm
import argparse
import os
import os.path as osp
import time
import pandas as pd


def eval_epoch(model, dataloader):
	model.eval()
	step = 0
	rows = []
	sample_ids = getattr(dataloader.dataset, 'ids', None)

	pbar = tqdm(dataloader)
	sample_idx = 0
	for raw, x, _ in pbar:
		if step == len(dataloader):
			pbar.close()
			break
		rv_raw, _ = raw
		x = [item.cuda() for item in x]
		with torch.no_grad():
			probs, logits = model.forward(x)
			pred_result = model.gen_candidates(probs)
			pred_result = model.nms_filter(pred_result, 0.1)
		for b in range(len(pred_result)):
			cur_id = sample_ids[sample_idx] if sample_ids is not None else (sample_idx + 1)
			opinions = pred_result[b]
			if len(opinions) == 0:
				rows.append({'id': cur_id, 'A': '_', 'O': '_', 'C': '_', 'P': '_'})
			for opn in opinions:
				opn = opn[0]
				a_s, a_e, o_s, o_e = opn[0:4]
				c, p = opn[4:6]
				if a_s == 0:
					A = '_'
				else:
					A = rv_raw[b][a_s - 1: a_e] or '_'
				if o_s == 0:
					O = '_'
				else:
					O = rv_raw[b][o_s - 1: o_e] or '_'
				C = ID2MAKUP[c]
				P = ID2P[p]
				rows.append({'id': cur_id, 'A': A, 'O': O, 'C': C, 'P': P})
			sample_idx += 1

		step += 1
	result = pd.DataFrame(rows, columns=['id', 'A', 'O', 'C', 'P'])
	return result


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--model_path', type=str, default=DEFAULT_PRETRAINED_MODEL_PATH)
	parser.add_argument('--ckpt_path', type=str, default=osp.join(DEFAULT_SAVING_DIR, DEFAULT_BEST_MODEL_NAME))
	parser.add_argument('--test_reviews', type=str, default='../data/TEST/Test_reviews.csv')
	parser.add_argument('--submit_dir', type=str, default=DEFAULT_SUBMIT_DIR)
	parser.add_argument('--batch_size', type=int, default=12)
	args = parser.parse_args()

	tokenizer = BertTokenizer.from_pretrained(args.model_path, do_lower_case=True)
	test_dataset = ReviewDataset(args.test_reviews, None, tokenizer)
	test_loader = DataLoader(test_dataset, args.batch_size, collate_fn=test_dataset.batchify, shuffle=False,
							 num_workers=DEFAULT_NUM_WORKERS)

	model = OpinioNet.from_pretrained(args.model_path)
	model.load_state_dict(torch.load(args.ckpt_path))
	model.cuda()
	result = eval_epoch(model, test_loader)
	os.makedirs(args.submit_dir, exist_ok=True)
	submit_path = osp.join(args.submit_dir, 'result-' + str(round(time.time())) + '.csv')
	result.to_csv(submit_path, header=False, index=False, encoding='utf-8')
	print(len(result['id'].unique()))
