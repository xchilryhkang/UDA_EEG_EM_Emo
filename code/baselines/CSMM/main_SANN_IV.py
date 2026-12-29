"""Stage 1: self-paced adversarial alignment across subjects, one network per modality."""
import numpy as np
import torch
import torch.optim as optim

from source_select import Source_Select


def train_alignment(model, sources, source_labels, target, config):
    """Train a SANN / SANN_eye model in place. No target label is used and the last epoch is kept.

    sources, source_labels: lists with one tensor per source subject; target: unlabelled tensor.
    """
    batch_size, n_epoch = config['batch_size'], config['epochs']
    loss_class = torch.nn.NLLLoss()
    loss_domain = torch.nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'], weight_decay=config['weight_decay'], fused=True)
    model.train()
    for epoch in range(n_epoch):
        remaining = list(range(len(sources)))
        while remaining:
            # the closest remaining subject comes first
            subject = remaining.pop(Source_Select(model, [sources[i] for i in remaining], target))
            data, label = sources[subject], source_labels[subject]
            source_batches = torch.randperm(len(data), device=data.device).split(batch_size)
            target_batches = torch.randperm(len(target), device=data.device).split(batch_size)
            n_iter = min(len(source_batches), len(target_batches))
            for i in range(n_iter):
                s_idx, t_idx = source_batches[i], target_batches[i]
                if len(s_idx) < 2:  # BatchNorm needs at least two samples
                    continue
                p = float(i + epoch * n_iter) / n_epoch / n_iter
                alpha = 2. / (1. + np.exp(-10 * p)) - 1
                s_data = data[s_idx]
                class_output, _ = model(input_data=s_data, alpha=alpha)
                err_s_label = loss_class(class_output, label[s_idx])

                domain_label = torch.cat([torch.zeros(len(s_idx)), torch.ones(len(t_idx))]).long().to(data.device)
                _, domain_output = model(input_data=torch.cat([s_data, target[t_idx]], dim=0), alpha=alpha)
                err_domain = loss_domain(domain_output, domain_label)

                optimizer.zero_grad()
                (err_domain + err_s_label).backward()
                optimizer.step()
    model.eval()
    return model


@torch.no_grad()
def aligned_features(model, data):
    """Output of the shallow encoder up to s_fc2, the representation the fusion stage uses."""
    return model.shallow[:5](data)
