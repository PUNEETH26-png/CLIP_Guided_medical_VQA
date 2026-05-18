import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModel
import json
import sys
from pathlib import Path
import os

ROOT = Path(os.getcwd()).resolve().parent

sys.path.insert(0, str(ROOT))
from MedViT.MedViT import MedViT_small
os.environ["TOKENIZERS_PARALLELISM"] = "false"

print("imported necessary libraries ...")

transform = transforms.Compose([transforms.Resize((224, 224)),transforms.ToTensor(),transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


print("initializing biobert ...")
tokenizer_biobert = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model_biobert = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1").to(device)
print("initialized biobert !")


print("initializing MedViT ...")
medViT = MedViT_small()
med_ViT_encoder = torch.nn.Sequential(*list(medViT.children())[:-2]).to(device)
print("initialized MedViT !")

class MedLLMDataset(Dataset):
    def __init__(self, dataset_json):
        with open(dataset_json, "r") as f:
            self.dataset = json.load(f)
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        image_path_prefix = "../Datasets/files/"
        image_path = image_path_prefix+item['image_path']
        image = Image.open(image_path).convert("RGB")
        image = transform(image)
        report = item['report_cleaned']
        explanation = item['explanation']
        return image, report, explanation
    
def info_nce_loss(img_embeds, txt_embeds, temperature=0.1):
    img_norm = F.normalize(img_embeds, dim=1)
    txt_norm = F.normalize(txt_embeds, dim=1)
    logits = torch.matmul(img_norm, txt_norm.T) / temperature
    labels = torch.arange(img_embeds.size(0)).to(img_embeds.device)
    loss_i2t = nn.CrossEntropyLoss()(logits, labels)     
    loss_t2i = nn.CrossEntropyLoss()(logits.T, labels)    
    return (loss_i2t + loss_t2i) / 2


dataset = MedLLMDataset("../Datasets/mimic_cxr_trainF.json")
dataloader = DataLoader(dataset, batch_size=64, shuffle=True, drop_last=True,num_workers=32,pin_memory=True)
dataset_test = MedLLMDataset("../Datasets/mimic_cxr_testF.json")     
dataloader_test = torch.utils.data.DataLoader(dataset_test,batch_size=16,shuffle=True,drop_last=True,num_workers = 32,pin_memory = True)
print("initiaized dataloaders for train and test datasets respectively ... !")



class clipTrain(nn.Module):
    def __init__(self,img_dim,txt_dim,model_dim,ffn_dim,dropout1,image_encoder,text_encoder,tokenizer):
        super(clipTrain,self).__init__() 
        self.img_dim   = img_dim
        self.txt_dim   = txt_dim
        self.model_dim = model_dim
        self.ffn_dim   = ffn_dim
        self.dropout1  = dropout1
        self.tokenizer = tokenizer
        self.img_projector = nn.Sequential(
            nn.Linear(img_dim,ffn_dim),
            nn.GELU(),nn.LayerNorm(ffn_dim),
            nn.Dropout(dropout1),
            nn.Linear(ffn_dim,model_dim)
        )
        self.txt_projector = nn.Sequential(
            nn.Linear(txt_dim,ffn_dim),
            nn.GELU(),nn.LayerNorm(ffn_dim),
            nn.Dropout(dropout1),
            nn.Linear(ffn_dim,model_dim)
        )
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        for param in text_encoder.parameters():
            param.requires_grad = False
        for layer in text_encoder.encoder.layer[-8:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in image_encoder.parameters():
            param.requires_grad = False
        modules = list(med_ViT_encoder.children())
        for m in modules[-9:]:  
            for param in m.parameters():
                param.requires_grad = True
    def forward(self,batched_img,batched_txt):
        image_features = self.image_encoder(batched_img)
        image_features = image_features.permute(0,2,3,1)
        image_features = image_features.reshape(image_features.shape[0],-1,1024)
        inputs = self.tokenizer(batched_txt,return_tensors = "pt",truncation = True,max_length = 512,padding = True)
        inputs = {k: v.to(device) for k,v in inputs.items()}
        outputs = self.text_encoder(**inputs)
        text_features = outputs.last_hidden_state
        image_encoding = self.img_projector(image_features)
        text_encoding = self.txt_projector(text_features)
        image_encoding_sq = image_encoding.mean(dim=1,keepdim = True)
        mask = inputs['attention_mask'].unsqueeze(-1)  
        text_encoding_sq = (text_encoding * mask).sum(dim=1, keepdim=True) / mask.sum(dim=1, keepdim=True)

        return image_encoding,text_encoding,image_encoding_sq,text_encoding_sq




model = clipTrain(1024,768,768,3072,0.3,med_ViT_encoder,model_biobert,tokenizer_biobert)
list_params = [
    {"params": model.img_projector.parameters(), "lr": 2e-5, "weight_decay": 0},
    {"params": model.txt_projector.parameters(), "lr": 2e-5, "weight_decay": 0},
    {"params": model.image_encoder.parameters(), "lr": 1e-6, "weight_decay": 1e-5},
    {"params": model.text_encoder.parameters(), "lr": 1e-6, "weight_decay": 1e-5},
]
'''model.load_state_dict(torch.load("clip_model_weights224.pth", map_location=device))
model = model.to(device)'''
optimizer = torch.optim.Adam(list_params)
#print("check points loaded successfully !")


def evaluate_clip(dataloader, K_list=[1,2,5,10]):
    model.eval()
    all_img_embeds = []
    all_txt_embeds = []

    with torch.no_grad():
        for img, text, _ in dataloader:
            img = img.to(device)
            img_feats, txt_feats, img_pool, txt_pool = model(img, text)
            img_pool,txt_pool = img_pool.to(device),txt_pool.to(device)
            all_img_embeds.append(img_pool.squeeze())
            all_txt_embeds.append(txt_pool.squeeze())
    
    all_img_embeds = torch.cat(all_img_embeds, dim=0)
    all_txt_embeds = torch.cat(all_txt_embeds, dim=0)
    all_img_embeds = all_img_embeds / all_img_embeds.norm(dim=1, keepdim=True)
    all_txt_embeds = all_txt_embeds / all_txt_embeds.norm(dim=1, keepdim=True)
    sim_matrix = all_img_embeds @ all_txt_embeds.T
    labels = torch.arange(sim_matrix.size(0)).to(device)

    results = {}
    for K in K_list:
        topk_txt = sim_matrix.topk(K, dim=1).indices
        hits_i2t = (topk_txt == labels.unsqueeze(1)).any(dim=1).float().mean().item()
        topk_img = sim_matrix.topk(K, dim=0).indices
        hits_t2i = (topk_img == labels.unsqueeze(0)).any(dim=0).float().mean().item()

        results[f"Recall@{K} image2text"] = hits_i2t
        results[f"Recall@{K} text2image"] = hits_t2i

    return results

os.makedirs("../models", exist_ok=True)
accum_steps = 8
EPOCHS = 60
print("Training started ...")
for epoch in range(EPOCHS):
    loss_train = 0.0
    optimizer.zero_grad()
    model.train()
    for i, (img, rep, exp) in enumerate(dataloader):
        img = img.to(device)
        i_f, t_f, image_encoding, text_encoding = model.forward(img, rep)
        image_encoding, text_encoding = image_encoding.squeeze(), text_encoding.squeeze()
        loss = info_nce_loss(image_encoding, text_encoding)/accum_steps
        loss_train = loss_train+loss.item()*accum_steps
        loss.backward()
        if (i+1) % accum_steps == 0 or (i+1) == len(dataloader):
            optimizer.step()
            optimizer.zero_grad()
    loss_val = 0.0
    model.eval()
    with torch.no_grad():
        for imgt, rept, expt in dataloader_test:
            imgt = imgt.to(device)
            itf, ttf, i_, t_ = model.forward(imgt, rept)
            loss_val += info_nce_loss(i_.squeeze(), t_.squeeze()).item()
    loss_val = loss_val/(len(dataloader_test))
    loss_train = loss_train/(len(dataloader))
    results = evaluate_clip(dataloader_test)
    print(f"CLIP Evaluation Results @ epoch {epoch+1}")
    for k,v in results.items():
        print(f"{k}: {v*100:.2f}%")
    print(f"epoch [{epoch+1}/{EPOCHS}] || train loss : {loss_train:.4} || val loss : {loss_val:.4}")
    if epoch%10 == 0:
        torch.save(model.state_dict(), f"../models/clip_model_weights3{epoch}.pth")
print("Training completed !!!")
