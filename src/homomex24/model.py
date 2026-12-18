import torch
from torch import nn
from transformers import BertModel


class SentimentClassifierWithCustomAttention(nn.Module):
    def __init__(self, pretrained_model_name, num_labels):
        super().__init__()
        self.bert = BertModel.from_pretrained(pretrained_model_name)
        self.attention = nn.Sequential(
            nn.Linear(self.bert.config.hidden_size, 128),
            nn.Tanh(),
            nn.Linear(128, 1),
        )
        self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)

    def forward(self, input_ids, attention_mask):
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state

        attention_scores = self.attention(last_hidden_state).squeeze(-1)
        attention_scores = attention_scores.masked_fill(
            attention_mask == 0, torch.finfo(attention_scores.dtype).min
        )
        attention_weights = torch.softmax(attention_scores, dim=1).unsqueeze(-1)
        pooled_output = (last_hidden_state * attention_weights).sum(dim=1)
        return self.classifier(pooled_output)
