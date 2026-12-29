import torch


@torch.no_grad()
def Source_Select(model, sources, target):
    """Index of the source subject closest to the target: smallest negative domain loss (paper Eq. 9-10).

    sources: list of (n_i, d) tensors, one per remaining source subject.
    """
    loss_domain = torch.nn.NLLLoss()
    distances = []
    for source in sources:
        domain_label = torch.cat([torch.zeros(len(source)), torch.ones(len(target))]).long().to(target.device)
        _, domain_output = model(input_data=torch.cat([source, target], dim=0), alpha=0)
        distances.append(-loss_domain(domain_output, domain_label))
    return int(torch.stack(distances).argmin())
