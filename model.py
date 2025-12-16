import torch
import torch.nn as nn
from transformers import BertModel
from torchvision import models

class MultiModalFusionNet(nn.Module):
    def __init__(self):
        super(MultiModalFusionNet, self).__init__()
        # 1. Image Encoder (ResNet50)
        resnet = models.resnet50(pretrained=True)
        # Remove the last classification layer to get feature vector (2048 dim)
        self.image_encoder = nn.Sequential(*list(resnet.children())[:-1])
        
        # 2. Text Encoder (BERT)
        self.text_encoder = BertModel.from_pretrained('bert-base-uncased')
        
        # 3. Fusion Layer (Concatenation)
        # Image (2048) + Text (768) = 2816 input features
        self.fusion_layer = nn.Sequential(
            nn.Linear(2048 + 768, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, 1), # Binary Classification Output
            nn.Sigmoid()
        )

    def forward(self, images, input_ids, attention_mask):
        # Image Branch
        img_features = self.image_encoder(images)
        img_features = img_features.view(img_features.size(0), -1) # Flatten
        
        # Text Branch
        text_outputs = self.text_encoder(input_ids=input_ids, 
                                       attention_mask=attention_mask)
        text_features = text_outputs.pooler_output # [CLS] token embedding
        
        # Fusion
        combined_features = torch.cat((img_features, text_features), dim=1)
        
        # Classification
        output = self.fusion_layer(combined_features)
        return output