import torch
from backbone.importance_module import reverse_info

B = 1
max_len = 29999
top_k = 24000
last_k = 5999
C = 16
nearby = 8

feature = torch.randn(B, max_len, C) # 随机初始化特征
top_idx = torch.randperm(max_len)[:top_k].unsqueeze(0) # 随机生成top_k的索引
top_feature = feature[0, top_idx[0]] # 取出top_k的特征
print('top_feature shape:', tuple(top_feature.shape))

remaining = torch.tensor([i for i in range(max_len) if i not in set(top_idx[0].tolist())]) # 生成剩余的索引
last_idx = remaining[:last_k].unsqueeze(0) # 取剩余索引的前last_k个作为last_idx
last_feature = feature[0, last_idx[0]] # 取出last_k的特征
print('last_feature shape:', tuple(last_feature.shape))

lastk_neighbors_idx = torch.randint(0, top_k, (B, last_k, nearby)) # 随机生成last_k个点的nearby个邻居的索引
offset = torch.tensor([0, max_len], dtype=torch.long) # 假设只有一个batch，offset为[0, max_len]


out = reverse_info(top_feature.unsqueeze(0), [top_idx, last_idx, lastk_neighbors_idx], offset, last_feature=last_feature.unsqueeze(0))
print('out shape:', tuple(out.shape))

print(out.shape)
print(feature.shape)


print(out)
print(feature)



#将out与feature进行比较，验证reverse_info的正确性
minused = out - feature.squeeze(0)
print('max abs diff:', minused.abs().max().item())


