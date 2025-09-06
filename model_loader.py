import torch
import warnings
import argparse
from kosr.model import build_model
from kosr.utils import build_conf
from kosr.utils.optimizer import build_optimizer
from kosr.data.dataset import get_dataloader
from kosr.trainer import evaluate

warnings.filterwarnings('ignore')

class ModelLoader:
    def __init__(self):
        self.model = None
        self.conf = None
        self.device = None

    def load_model(self):
        parser = argparse.ArgumentParser(description='End-to-End Speech Recognition Evaluation')
        parser.add_argument('--conf', default='kosr\\config\\ksponspeech_transformer_base.yaml', type=str, help="Configuration path for evaluation")
        parser.add_argument('--load_model', default='kosr\\checkpoint\\best_wer.pth', type=str, help="Path to saved model for evaluation")
        args = parser.parse_args()
        
        self.conf = build_conf(args.conf)
        self.model = build_model(self.conf)
        optimizer = build_optimizer(self.model.parameters(), **self.conf['optimizer'])
        
        self.device = torch.device('cpu')
        checkpoint = torch.load(args.load_model, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.model.to(self.device)
        self.model.eval()

    def evaluate_audio(self, path):
        test_dataloader = get_dataloader(self.conf['dataset']['test'], batch_size=1, conf=self.conf, path=path)
        
        with torch.no_grad():
            pred = evaluate(self.model, test_dataloader)
        
        return pred

model_loader = ModelLoader()