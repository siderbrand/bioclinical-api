from fastapi import FastAPI
from pydantic import BaseModel
import torch
import numpy as np
import json
from pathlib import Path
import torch.nn as nn
from transformers import AutoTokenizer, AutoModel

# Inicialización de FastAPI

app = FastAPI(title="Clinical API", description="Predicción multilabel con Bio_ClinicalBERT", version="1.0")

# Configuración de artefactos
BASELINE_DIR = Path("models/baseline")
MODEL_DIR = BASELINE_DIR / "bioclinicalbert_finetuned_final"

label_cols = ["cardiovascular", "hepatorenal", "neurological", "oncological"]

# Definir clase de modelo (igual que en entrenamiento)

class BertForMultilabel(nn.Module):
    def __init__(self, bert_model, num_labels):
        super(BertForMultilabel, self).__init__()
        self.bert = bert_model
        hidden_size = bert_model.config.hidden_size
        self.classifier = nn.Linear(hidden_size, num_labels)
    
    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]  # vector [CLS]
        logits = self.classifier(cls_output)
        return logits
# Cargar modelo y tokenizer
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Cargar tokenizer
tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR)

# Cargar base BERT
bert_model = AutoModel.from_pretrained("emilyalsentzer/Bio_ClinicalBERT")

# Instanciar clasificador y cargar pesos fine-tuned
model = BertForMultilabel(bert_model, num_labels=len(label_cols))
model.load_state_dict(torch.load(MODEL_DIR / "pytorch_model.bin", map_location=device))
model = model.to(device)
model.eval()

# Cargar thresholds ajustados
with open(MODEL_DIR / "best_thresholds.json", "r", encoding="utf-8") as f:
    best_thresholds = json.load(f)

# Definir esquema de entrada

class ClinicalText(BaseModel):
    text: str

# Endpoint raíz

@app.get("/")
def home():
    return {"message": "Clinical API funcionando"}

# Endpoint de predicción
@app.post("/predict")
def predict(item: ClinicalText):
    text = item.text

    # Tokenización
    enc = tokenizer(
        [text],
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt"
    ).to(device)

    # Forward
    with torch.no_grad():
        logits = model(enc["input_ids"], enc["attention_mask"])
        probs = torch.sigmoid(logits).cpu().numpy()[0]

    # Predicciones usando thresholds por clase
    preds = [
        1 if probs[i] >= best_thresholds[label_cols[i]] else 0
        for i in range(len(label_cols))
    ]

    results = []
    for label, pred, score in zip(label_cols, preds, probs):
        results.append({
            "label": label,
            "predicted": int(pred),
            "score": float(score),
            "threshold": best_thresholds[label]
        })

    return {"predictions": results}
