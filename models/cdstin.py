"""CD-STIN classification adaptation based on Dong et al. (2025), figs. 2-4.

Adaptations: default two CSIA blocks, 8 attention heads, dynamic top-k graph,
global temporal pooling after the final block; original code was unavailable.
"""
import math
import numpy as np
from scipy.stats import rankdata
import torch
from torch import nn
from torch.nn import functional as F

def spearman_graph(x, k):
    """Per-window channel graph; average ranks for ties, positive top-k plus self."""
    ranked = rankdata(x.detach().float().cpu().numpy(), axis=1, method='average')
    r = torch.as_tensor(np.ascontiguousarray(ranked), device=x.device, dtype=torch.float32)
    r = r - r.mean(dim=1, keepdim=True)
    r = F.normalize(r, dim=1, eps=1e-8)
    corr = (r.transpose(1, 2) @ r).clamp(-1, 1)
    c = corr.size(-1)
    eye = torch.eye(c, device=x.device, dtype=torch.bool)[None]
    corr = corr.masked_fill(eye, -2)
    idx = corr.topk(min(k, max(c-1, 1)), dim=-1).indices
    mask = torch.zeros_like(corr, dtype=torch.bool).scatter(-1, idx, True)
    return mask | eye

class CSIA(nn.Module):
    def __init__(self, channels, width=80, heads=8, dropout=0.1):
        super().__init__()
        self.proj = nn.Linear(width, width, bias=False)
        self.attn_left = nn.Parameter(torch.empty(width))
        self.attn_right = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.attn_left, std=width ** -0.5)
        nn.init.normal_(self.attn_right, std=width ** -0.5)
        self.global_edges = nn.Parameter(torch.zeros(channels, channels))
        self.snorm1, self.snorm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.sff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*width, width))
        self.temporal = nn.MultiheadAttention(width, heads, dropout=dropout, batch_first=True)
        self.tnorm1, self.tnorm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.tff = nn.Sequential(nn.Linear(width, 4*width), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*width, width))
        self.merge = nn.Conv2d(width, width, kernel_size=(1,4), stride=(1,4))
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, graph):
        # x: B,C,T,D. Spatial graph shared across timesteps within each input.
        positions=torch.arange(x.shape[2],device=x.device,dtype=x.dtype)[:,None]
        frequencies=torch.exp(torch.arange(0,x.shape[3],2,device=x.device,dtype=x.dtype)*(-math.log(10000.0)/x.shape[3]))
        positional=torch.zeros((x.shape[2],x.shape[3]),device=x.device,dtype=x.dtype)
        positional[:,0::2]=torch.sin(positions*frequencies)
        positional[:,1::2]=torch.cos(positions*frequencies[:positional[:,1::2].shape[1]])
        x=x+positional[None,None,:,:]
        z = self.proj(x).permute(0,2,1,3)
        left = (z*self.attn_left).sum(-1)
        right = (z*self.attn_right).sum(-1)
        score = F.leaky_relu(left.unsqueeze(-1)+right.unsqueeze(-2), 0.2)
        mask = graph[:,None,:,:]
        local = score.masked_fill(~mask, torch.finfo(score.dtype).min).softmax(-1)
        attention = local + self.global_edges[None,None,:,:]
        spatial = (attention @ z).permute(0,2,1,3)
        x = self.snorm1(x + self.dropout(spatial))
        x = self.snorm2(x + self.dropout(self.sff(x)))
        b,c,t,d = x.shape
        z = x.reshape(b*c,t,d)
        attn,_ = self.temporal(z,z,z, need_weights=False)
        z = self.tnorm1(z + self.dropout(attn))
        z = self.tnorm2(z + self.dropout(self.tff(z)))
        x = z.reshape(b,c,t,d).permute(0,3,1,2)
        if t < 4: x = F.pad(x, (0,4-t))
        return self.merge(x).permute(0,2,3,1)

class CDSTIN(nn.Module):
    def __init__(self, channels, num_classes, width=80, heads=8, layers=2, top_k=8, dropout=0.1):
        super().__init__()
        self.top_k = top_k
        def conv(a,b,k,s,p):
            return nn.Sequential(nn.Conv2d(a,b,(1,k),(1,s),(0,p)), nn.BatchNorm2d(b), nn.GELU(), nn.Dropout(dropout))
        self.local = nn.Sequential(conv(1,64,7,2,3),nn.MaxPool2d((1,3),(1,2),(0,1)),
                                   conv(64,width,3,1,1),conv(width,width,3,2,1),conv(width,width,3,1,1))
        self.blocks = nn.ModuleList([CSIA(channels,width,heads,dropout) for _ in range(layers)])
        self.cls = nn.Parameter(torch.zeros(1,1,width))
        self.pool = nn.MultiheadAttention(width,heads,dropout=dropout,batch_first=True)
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width,num_classes)

    def forward(self, x):
        graph = spearman_graph(x, self.top_k)
        z = self.local(x.transpose(1,2).unsqueeze(1)).permute(0,2,3,1)
        for block in self.blocks: z = block(z,graph)
        z = z.mean(dim=2)
        token = self.cls.expand(z.size(0),-1,-1)
        sequence = torch.cat([token,z],dim=1)
        pooled,_ = self.pool(sequence,sequence,sequence,need_weights=False)
        return self.head(self.norm(pooled[:,0]))
