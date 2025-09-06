import torch
import warnings
import yaml
import argparse
import sys
import os
import tensorflow as tf
from kosr.model import build_model
from kosr.utils import build_conf
from kosr.trainer import evaluate, load
from kosr.utils.optimizer import build_optimizer
from kosr.data.dataset import get_dataloader, get_path, FBankDataset

warnings.filterwarnings('ignore')
sys.path.append("C:/Users/seobin/Documents/moun_server")

def mains(path):
    parser = argparse.ArgumentParser(description='End-to-End Speech Recognition Evaluation')
    parser.add_argument('--conf', default='kosr\\config\\ksponspeech_transformer_base.yaml', type=str, help="Configuration path for evaluation")
    parser.add_argument('--load_model', default='kosr\\checkpoint\\best_wer.pth', type=str, help="Path to saved model for evaluation")
    args = parser.parse_args()
    
    conf = build_conf(args.conf)
    test_dataloader = get_dataloader(conf['dataset']['test'], batch_size=1, conf=conf, path=path)
    
    model = build_model(conf)
    optimizer = build_optimizer(model.parameters(), **conf['optimizer'])
    
    # CPU로 모델 로드
    device = torch.device('cpu')
    checkpoint = torch.load(args.load_model, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    model.to(device)
    
    pred = evaluate(model, test_dataloader)
    return pred
