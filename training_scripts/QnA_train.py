import numpy as np
import pandas as pd
from PIL import Image
import torch
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from torch import nn
from transformers import AutoTokenizer, AutoModel,AutoModelForCausalLM
import json
import sys
import os
from pathlib import Path
ROOT = Path(os.getcwd()).resolve().parent

sys.path.insert(0, str(ROOT))
from MedViT.MedViT import MedViT_small
os.environ["TOKENIZERS_PARALLELISM"] = "false"
print("imported necessary libraries ...")
transform = transforms.Compose([transforms.Resize((224, 224)),transforms.ToTensor(),                  
    transforms.Normalize(mean=[0.485, 0.456, 0.406],std=[0.229, 0.224, 0.225])])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("initializing biobert ...")
tokenizer_biobert = AutoTokenizer.from_pretrained("dmis-lab/biobert-base-cased-v1.1")
model_biobert = AutoModel.from_pretrained("dmis-lab/biobert-base-cased-v1.1").to(device)
print("initialized biobert !")
print("initializing MedViT ...")
medViT = MedViT_small()
med_ViT_encoder = torch.nn.Sequential(*list(medViT.children())[:-2]).to(device)
print("initialized MedViT !")
print("initializing BioGPT !")
model_biogpt = AutoModelForCausalLM.from_pretrained("microsoft/biogpt").to(device)
tokenizer_biogpt = AutoTokenizer.from_pretrained("microsoft/biogpt")
special_tokens = {'additional_special_tokens': ['[query]', '[verify]', '[choose]']}
tokenizer_biogpt.add_special_tokens(special_tokens)
model_biogpt.resize_token_embeddings(len(tokenizer_biogpt))
print("initialized biogpt ...")

class clipTrain(nn.Module):
    def __init__(self,img_dim,txt_dim,model_dim,ffn_dim,dropout1,image_encoder,text_encoder,tokenizer):
        super(clipTrain,self).__init__() 
        self.img_dim   = img_dim
        self.txt_dim   = txt_dim
        self.model_dim = model_dim
        self.ffn_dim   = ffn_dim
        self.dropout1 = dropout1
        self.tokenizer = tokenizer
        self.img_projector = nn.Sequential(nn.Linear(img_dim,ffn_dim),nn.GELU(),nn.LayerNorm(ffn_dim),nn.Dropout(dropout1),nn.Linear(ffn_dim,model_dim))
        self.txt_projector = nn.Sequential(nn.Linear(txt_dim,ffn_dim),nn.GELU(),nn.LayerNorm(ffn_dim),nn.Dropout(dropout1),nn.Linear(ffn_dim,model_dim))
        self.image_encoder = image_encoder
        self.text_encoder = text_encoder
        for param in text_encoder.parameters():
            param.requires_grad = False
        for layer in text_encoder.encoder.layer[-6:]:
            for param in layer.parameters():
                param.requires_grad = True
        for param in image_encoder.parameters():
            param.requires_grad = False
        modules = list(med_ViT_encoder.children())
        for m in modules[-6:]:  # choose how many top modules to unfreeze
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

        return image_encoding,text_encoding,image_encoding_sq,text_encoding_sq,inputs['attention_mask']

class qnaDataset(Dataset):
    def __init__(self,dataset_name):
        with open(dataset_name,"r") as f:
            dataset = json.load(f)
        self.dataset = dataset
    def __len__(self):
        return len(self.dataset)
    def __getitem__(self, idx):
        item = self.dataset[idx]
        image_path = "../Datasets/files/"+item['image_path']
        report = item['report']
        explanation = "<s>"+item['explanation']+"</s>"
        qtype = item['qtype']
        question = "["+qtype+"]"+item['question']
        answer = "<s>"+item['answer']+"</s>"
        image = Image.open(image_path).convert("RGB")
        image = transform(image)
        return image,report,question,answer,explanation
    

print("initializing Clip model ...")   
model_clip = clipTrain(1024,768,768,3072,0.3,med_ViT_encoder,model_biobert,tokenizer_biobert)
model_clip.load_state_dict(torch.load("../models/clip_model_weights359.pth", map_location=device))
print("initialized clip model ...!")
model_clip = model_clip.to(device)
model_clip.eval()
dataset_qna_train = qnaDataset("../Datasets/QnA_train_new.json")
dataset_qna_test = qnaDataset("../Datasets/QnA_test_new.json")
dataloader_qna_train = DataLoader(dataset_qna_train,batch_size=8,shuffle=True, drop_last=True,num_workers=8,pin_memory=True)
dataloader_qna_test = DataLoader(dataset_qna_test,batch_size=8,shuffle=True, drop_last=True,num_workers=8,pin_memory=True)
print("initiaized dataloaders for train and test datasets respectively ... !")


class QnAHead(nn.Module):
    def __init__(self,clip_dim,qna_dim,tokenizer,ffn_dim,dropout,biogpt,vocab_size):
        super(QnAHead,self).__init__()
        self.clip_dim = clip_dim
        self.qna_dim = qna_dim
        self.tokenizer = tokenizer
        self.ffn_dim = ffn_dim
        self.dropout = dropout
        self.biogpt = biogpt
        self.vocab_size = vocab_size
        self.loss_fct = nn.CrossEntropyLoss(ignore_index=-100)
        self.img_projector = nn.Sequential(nn.Linear(clip_dim,ffn_dim),nn.GELU(),nn.LayerNorm(ffn_dim),nn.Dropout(dropout),nn.Linear(ffn_dim,qna_dim))
        self.txt_projector = nn.Sequential(nn.Linear(clip_dim,ffn_dim),nn.GELU(),nn.LayerNorm(ffn_dim),nn.Dropout(dropout),nn.Linear(ffn_dim,qna_dim))
        self.nle_projection = nn.Linear(qna_dim, vocab_size, bias=False)
    def forward(self,sp_img,sp_txt,question,answer,explanation,txt_attn_mask,task):
            img_feats = self.img_projector(sp_img)
            txt_feats = self.txt_projector(sp_txt)
            soft_prompts = torch.cat([img_feats,txt_feats],dim=1)#use
            img_attn_mask = torch.ones((img_feats.shape[0],img_feats.shape[1]),device=device)
            soft_prompts_am = torch.cat([img_attn_mask,txt_attn_mask],dim=1)#use
            if task == "nle":
                exp_toks = self.tokenizer(explanation,max_length=450,truncation=True, add_special_tokens=False,padding=True,return_tensors = "pt").to(device)
                exp_embs = self.biogpt.get_input_embeddings()(exp_toks['input_ids']).to(device)
                exp_attn_mask = exp_toks['attention_mask']
                inputs_nle = torch.cat([soft_prompts,exp_embs],dim=1)
                attn_mask_nle = torch.cat([soft_prompts_am,exp_attn_mask],dim=1)
                prefix_labels_nle = torch.full((soft_prompts_am.shape[0],soft_prompts_am.shape[1]),-100,device=device)
                exp_tok_ids = exp_toks['input_ids'].clone()
                exp_tok_ids[exp_tok_ids==self.tokenizer.pad_token_id] = -100
                labels_nle = torch.cat([prefix_labels_nle,exp_tok_ids],dim=1)
                output_nle = self.biogpt(inputs_embeds=inputs_nle,attention_mask=attn_mask_nle,labels=labels_nle)
                loss_nle = output_nle.loss
                return loss_nle,output_nle.logits
            else:
                que_toks = self.tokenizer(question,max_length=40,truncation=True,padding=True, add_special_tokens=False,return_tensors = "pt").to(device)
                ans_toks = self.tokenizer(answer,max_length=25,truncation=True,padding=True, add_special_tokens=False,return_tensors = "pt").to(device)
                que_attn_mask = que_toks['attention_mask']
                ans_attn_mask = ans_toks['attention_mask']
                que_embs = self.biogpt.get_input_embeddings()(que_toks['input_ids']).to(device)
                ans_embs = self.biogpt.get_input_embeddings()(ans_toks['input_ids']).to(device)
                inputs_ans = torch.cat([soft_prompts,que_embs,ans_embs],dim=1)
                attn_mask_ans = torch.cat([soft_prompts_am,que_attn_mask,ans_attn_mask],dim=1)
                ans_tok_ids = ans_toks['input_ids'].clone()
                ans_tok_ids[ans_tok_ids==self.tokenizer.pad_token_id] = -100
                prefix_labels_ans = torch.full((sp_img.shape[0], soft_prompts.shape[1] + que_embs.shape[1]), -100, device=sp_img.device)
                labels_ans = torch.cat([prefix_labels_ans,ans_tok_ids],dim=1)
                output_ans = self.biogpt(inputs_embeds = inputs_ans,attention_mask=attn_mask_ans,labels=labels_ans)
                loss_ans = output_ans.loss
                return loss_ans,output_ans.logits
        

model_qna = QnAHead(768,model_biogpt.config.hidden_size,tokenizer_biogpt,3072,0.3,model_biogpt,model_biogpt.config.vocab_size)
model_qna = model_qna.to(device)
'''model_qna.load_state_dict(torch.load("../models/QnA_model1.pth", map_location=device))'''
optimizer = torch.optim.Adam(model_qna.parameters(),lr=2e-5)

count = 0
for epoch in range(1):
    loss_train = 0
    optimizer.zero_grad()
    model_qna.train()
    for image,report,question,answer,explanation in dataloader_qna_train:
        count = count+1
        image = image.to(device)
        with torch.no_grad():
            i_f,t_f,_,_,attn_mask_txt = model_clip(image,report)
        optimizer.zero_grad()
        loss_nle,logits_nle = model_qna(i_f,t_f,question,answer,explanation,attn_mask_txt,"nle")
        loss_ans,logits_ans = model_qna(i_f,t_f,question,answer,explanation,attn_mask_txt,"ans")
        loss = loss_nle+loss_ans
        loss.backward()
        optimizer.step()
        if count<=10:
            print(loss.item())
        loss_train += loss.item()
    loss_val = 0
    model_qna.eval()
    with torch.no_grad():
        for image,report,question,answer,explanation in dataloader_qna_test:
            image = image.to(device)
            i_f,t_f,_,_,attn_mask_txt = model_clip(image,report)
            loss_nle,logits_nle = model_qna(i_f,t_f,question,answer,explanation,attn_mask_txt,"nle")
            loss_ans,logits_ans = model_qna(i_f,t_f,question,answer,explanation,attn_mask_txt,"ans")
            loss = loss_nle+loss_ans
            loss_val += loss.item()
    loss_train = loss_train/len(dataloader_qna_train)
    loss_val = loss_val/len(dataloader_qna_test)
    print(f"epochs [{epoch+1}/3] :: train loss : {loss_train:.4f} || val loss : {loss_val:.4f}")
    torch.save(model_qna.state_dict(), f'../models/QnA_model{epoch}.pth')
