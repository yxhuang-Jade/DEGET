from collections import OrderedDict
import torch


class Evaluator:
    def __init__(self, config, tokenizer):
        self.config = config
        self.tokenizer = tokenizer
        self.topk = [int(x) for x in config['topk']]
        self.maxk = max(self.topk)

    def batch_metrics(self, predictions, labels):

        target = labels[:, :self.tokenizer.n_digit]
        matches = predictions.eq(target[:, None, :]).all(dim=-1)
        metrics = {}
        for k in self.topk:
            local = matches[:, :k]
            recall = local.any(dim=1).float()
            ranks = torch.arange(1, k + 1, device=local.device).float()
            discount = 1.0 / torch.log2(ranks + 1.0)
            ndcg = (local.float() * discount[None, :]).sum(dim=1)
            metrics['recall@%d' % k] = recall
            metrics['ndcg@%d' % k] = ndcg
        return metrics

    @staticmethod
    def reduce(collected):
        result = OrderedDict()
        for key in sorted(collected.keys(), key=lambda x: (x.split('@')[0], int(x.split('@')[1]))):
            tensor = torch.cat(collected[key], dim=0)
            result[key] = float(tensor.float().mean().item())
        return result
