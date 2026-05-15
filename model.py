import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel


class ChemModel:

    def __init__(self, model_name="distilbert-base-uncased"):

        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        self.encoder = AutoModel.from_pretrained(model_name)

        self.classifier = nn.Sequential(
            nn.Linear(768, 256),
            nn.ReLU(),
            nn.Linear(256, 1)
        )

    def encode(self, text):

        inputs = self.tokenizer(
            text,
            padding=True,
            truncation=True,
            return_tensors="pt"
        )

        with torch.no_grad():
            outputs = self.encoder(**inputs)

        return outputs.last_hidden_state[:, 0, :]

    def predict(self, text):

        emb = self.encode(text)
        out = self.classifier(emb)

        return out.item()