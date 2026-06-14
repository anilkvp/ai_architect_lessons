import torch
import torch.nn as nn


vocab_size = 50000
embed_dim = 768
embedding = nn.Embedding(vocab_size, embed_dim)

token_ids = torch.tensor([4532, 892, 1203, 7, 18923])  # 5 tokens
vectors = embedding(token_ids)  # shape: (5, 768)

print(vectors.shape)  # torch.Size([5, 768])
