from pytorch_pretrained_bert import BertTokenizer
from dataset import ReviewDataset, ID2MAKUP, ID2P
from model import OpinioNet
from config import (
	DEFAULT_PRETRAINED_MODEL_PATH,
	DEFAULT_SAVING_DIR,
	DEFAULT_SUBMIT_DIR,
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
from collections import Counter


def eval_epoch(model, dataloader):
	model.eval()
	step = 0
	result = []
	pbar = tqdm(dataloader)
	for raw, x, _ in pbar:
		if step == len(dataloader):
			pbar.close()
			break
		rv_raw, _ = raw
		x = [item.cuda() for item in x]
		with torch.no_grad():
			probs, logits = model.forward(x)
			pred_result = model.gen_candidates(probs)
			pred_result = model.nms_filter(pred_result, 0)

		result += pred_result

		step += 1
	return result


def accum_result(old, new):
	if old is None:
		return new
	for i in range(len(old)):
		merged = Counter(dict(old[i])) + Counter(dict(new[i]))
		old[i] = list(merged.items())
	return old


def average_result(result, num):
	for i in range(len(result)):
		for j in range(len(result[i])):
			result[i][j] = (result[i][j][0], result[i][j][1] / num)
	return result


def gen_submit(ret, raw, ids=None):
	rows = []
	for i, opinions in enumerate(ret):
		cur_id = ids[i] if ids is not None else (i + 1)

		if len(opinions) == 0:
			rows.append({'id': cur_id, 'A': '_', 'O': '_', 'C': '_', 'P': '_'})

		for j, (opn, score) in enumerate(opinions):
			a_s, a_e, o_s, o_e = opn[0:4]
			c, p = opn[4:6]
			if a_s == 0:
				A = '_'
			else:
				A = raw[i][a_s - 1: a_e] or '_'
			if o_s == 0:
				O = '_'
			else:
				O = raw[i][o_s - 1: o_e] or '_'
			C = ID2MAKUP[c]
			P = ID2P[p]
			rows.append({'id': cur_id, 'A': A, 'O': O, 'C': C, 'P': P})
	result = pd.DataFrame(rows, columns=['id', 'A', 'O', 'C', 'P'])
	return result


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--model_path', type=str, default=DEFAULT_PRETRAINED_MODEL_PATH)
	parser.add_argument('--save_dir', type=str, default=DEFAULT_SAVING_DIR)
	parser.add_argument('--test_reviews', type=str, default='../data/TEST/Test_reviews.csv')
	parser.add_argument('--submit_dir', type=str, default=DEFAULT_SUBMIT_DIR)
	parser.add_argument('--batch_size', type=int, default=12)
	parser.add_argument('--thresh', type=float, default=0.10)
	parser.add_argument('--folds', type=int, default=5)
	parser.add_argument('--models', nargs='+', default=None)
	args = parser.parse_args()

	THRESH = args.thresh
	SAVING_DIR = args.save_dir
	MODELS = args.models if args.models is not None else ['saved_best_model_cv' + str(i) for i in range(args.folds)]

	tokenizer = BertTokenizer.from_pretrained(args.model_path, do_lower_case=True)
	test_dataset = ReviewDataset(args.test_reviews, None, tokenizer)
	test_loader = DataLoader(test_dataset, args.batch_size, collate_fn=test_dataset.batchify, shuffle=False,
							 num_workers=DEFAULT_NUM_WORKERS)

	ret = None
	loaded_models = 0
	for name in MODELS:
		model_path = osp.join(SAVING_DIR, name)
		if not osp.isfile(model_path):
			print('warning: model checkpoint not found, skipping %s' % model_path)
			continue
		model = OpinioNet.from_pretrained(args.model_path)
		model.load_state_dict(torch.load(model_path))
		model.cuda()
		ret = accum_result(ret, eval_epoch(model, test_loader))
		loaded_models += 1
		del model
		torch.cuda.empty_cache()

	if loaded_models == 0:
		raise FileNotFoundError('No valid model checkpoints found in %s for %s' % (SAVING_DIR, MODELS))

	ret = average_result(ret, loaded_models)
	ret = OpinioNet.nms_filter(ret, THRESH)
	raw = [s[0][0] for s in test_dataset.samples]
	result = gen_submit(ret, raw, ids=test_dataset.ids)

	os.makedirs(args.submit_dir, exist_ok=True)
	submit_path = osp.join(args.submit_dir, 'ensemble-' + str(round(time.time())) + '.csv')
	result.to_csv(submit_path, header=False, index=False, encoding='utf-8')
	print(len(result['id'].unique()), result.shape[0])
