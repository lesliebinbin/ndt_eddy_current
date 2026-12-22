"""Compare joint forecasts on validation targets with two observed predecessors."""
import sys
import torch
from dataset import FerDataModule
from models.causal import LitCausal


@torch.inference_mode()
def main(path):
    model = LitCausal.load_from_checkpoint(path, map_location='cpu', weights_only=True).eval()
    dm = FerDataModule(data_yaml='outputs/data.yml', path='outputs/database/absolute')
    dm.setup('fit')
    errors = []
    for batch in dm.val_dataloader():
        x = batch['x'].transpose(1, 2)
        k = model.hparams.horizon
        prev = x[:, 1:-k]
        slope = prev-x[:, :-(k+1)]
        forecasts = torch.stack([prev, prev+k*slope, model(batch)['prediction'][:, 1:]])
        valid = batch['valid'][:, k+1:]
        errors.append(((forecasts-x[:, k+1:])[:, valid], slope[valid].norm(dim=-1)))
    e = torch.cat([v for v,_ in errors], dim=1).double()
    change = torch.cat([s for _,s in errors])
    sharp = change >= change.quantile(.95)
    print('Targets:', e.size(1))
    for name, err in zip(['Persistence', 'Linear', 'Transformer'], e):
        print(name, 'RMSE', err.square().mean().sqrt().item(), 'MAE', err.abs().mean().item())
        print('MAE after sharp / remaining', float(err[sharp].abs().mean()), float(err[~sharp].abs().mean()))


if __name__ == '__main__':
    main(sys.argv[1])
