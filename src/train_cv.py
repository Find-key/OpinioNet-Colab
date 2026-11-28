from pytorch_pretrained_bert import BertTokenizer
from dataset import ReviewDataset, get_data_loaders_cv
from lr_scheduler import GradualWarmupScheduler, ReduceLROnPlateau
from model import OpinioNet
from config import DEFAULT_PRETRAINED_MODEL_PATH, DEFAULT_SAVING_DIR

import torch
from torch.optim import Adam

from tqdm import tqdm
import argparse
import os
import os.path as osp


def f1_score(P, G, S):
	pr = S / (P + 1e-8)
	rc = S / (G + 1e-8)
	f1 = 2 * pr * rc / (pr + rc + 1e-8)
	return f1, pr, rc


def evaluate_sample(gt, pred):
	gt = set(gt)
	pred = set(pred)
	p = len(pred)
	g = len(gt)
	s = len(gt.intersection(pred))
	return p, g, s


def train_epoch(model, dataloader, optimizer, scheduler=None):
	model.train()
	cum_loss = 0
	P, G, S = 0, 0, 0
	total_sample = 0
	step = 0
	pbar = tqdm(dataloader)
	for raw, x, y in pbar:
		if step == len(dataloader):
			pbar.close()
			break
		rv_raw, lb_raw = raw
		x = [item.cuda() for item in x]
		y = [item.cuda() for item in y]

		probs, logits = model.forward(x)
		loss = model.loss(logits, y)

		optimizer.zero_grad()
		loss.backward()
		optimizer.step()
		if scheduler:
			scheduler.step()

		pred_result = model.gen_candidates(probs)
		pred_result = model.nms_filter(pred_result, 0.1)
		cum_loss += loss.item() * len(rv_raw)
		total_sample += len(rv_raw)
		for b in range(len(pred_result)):
			gt = lb_raw[b]
			pred = [x[0] for x in pred_result[b]]
			p, g, s = evaluate_sample(gt, pred)
			P += p
			G += g
			S += s

		step += 1

	total_f1, total_pr, total_rc = f1_score(P, G, S)
	total_loss = cum_loss / max(total_sample, 1)

	return total_loss, total_f1, total_pr, total_rc


def eval_epoch(model, dataloader):
	model.eval()
	cum_loss = 0
	P, G, S = 0, 0, 0
	total_sample = 0
	step = 0
	pbar = tqdm(dataloader)
	for raw, x, y in pbar:
		if step == len(dataloader):
			pbar.close()
			break
		rv_raw, lb_raw = raw
		x = [item.cuda() for item in x]
		y = [item.cuda() for item in y]
		with torch.no_grad():
			probs, logits = model.forward(x)
			loss = model.loss(logits, y)
			pred_result = model.gen_candidates(probs)
			pred_result = model.nms_filter(pred_result, 0.1)

		cum_loss += loss.item() * len(rv_raw)
		total_sample += len(rv_raw)
		for b in range(len(pred_result)):
			gt = lb_raw[b]
			pred = [x[0] for x in pred_result[b]]
			p, g, s = evaluate_sample(gt, pred)

			P += p
			G += g
			S += s

		step += 1

	total_f1, total_pr, total_rc = f1_score(P, G, S)
	total_loss = cum_loss / max(total_sample, 1)

	return total_loss, total_f1, total_pr, total_rc


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--model_path', type=str, default=DEFAULT_PRETRAINED_MODEL_PATH)
	parser.add_argument('--train_reviews', type=str, default='../data/TRAIN/Train_reviews.csv')
	parser.add_argument('--train_labels', type=str, default='../data/TRAIN/Train_labels.csv')
	parser.add_argument('--save_dir', type=str, default=DEFAULT_SAVING_DIR)
	parser.add_argument('--epochs', type=int, default=30)
	parser.add_argument('--folds', type=int, default=5)
	parser.add_argument('--batch_size', type=int, default=12)
	parser.add_argument('--lr', type=float, default=5e-6)
	parser.add_argument('--save_thresh', type=float, default=0.75)
	args = parser.parse_args()

	EP = args.epochs
	FOLDS = args.folds
	SAVING_DIR = args.save_dir
	tokenizer = BertTokenizer.from_pretrained(args.model_path, do_lower_case=True)
	cv_loaders = get_data_loaders_cv(rv_path=args.train_reviews,
									 lb_path=args.train_labels,
									 tokenizer=tokenizer,
									 batch_size=args.batch_size,
									 folds=FOLDS)

	for cv_idx, (train_loader, val_loader) in enumerate(cv_loaders):
		model = OpinioNet.from_pretrained(args.model_path)
		model.cuda()
		optimizer = Adam(model.parameters(), lr=args.lr)
		scheduler = GradualWarmupScheduler(optimizer, total_epoch=2)
		best_val_f1 = 0
		best_val_loss = float('inf')
		for e in range(EP):

			print('Epoch [%d/%d] train:' % (e, EP))
			train_loss, train_f1, train_pr, train_rc = train_epoch(model, train_loader, optimizer, scheduler)
			print("train: loss %.5f, f1 %.5f, pr %.5f, rc %.5f" % (train_loss, train_f1, train_pr, train_rc))

			print('Epoch [%d/%d] eval:' % (e, EP))
			val_loss, val_f1, val_pr, val_rc = eval_epoch(model, val_loader)
			print("val: loss %.5f, f1 %.5f, pr %.5f, rc %.5f" % (val_loss, val_f1, val_pr, val_rc))

			if val_loss < best_val_loss:
				best_val_loss = val_loss
			if val_f1 > best_val_f1:
				best_val_f1 = val_f1
				if val_f1 >= args.save_thresh:
					os.makedirs(SAVING_DIR, exist_ok=True)
					saving_dir = osp.join(SAVING_DIR, 'saved_best_model_cv' + str(cv_idx))
					torch.save(model.state_dict(), saving_dir)
					print('saved best model to %s' % saving_dir)

			print('best loss %.5f' % best_val_loss)
			print('best f1 %.5f' % best_val_f1)

		del model, optimizer, scheduler
		torch.cuda.empty_cache()
