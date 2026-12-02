"""Exact author forward paths plus a paper-specified classic DeepConvLSTM."""
from types import SimpleNamespace
import torch
from torch import nn
from .author import load

class DeepConvLSTM(nn.Module):
    """Ordonez/Roggen2016: four valid5x1 conv64, two LSTM128, dropout0.5.
    Paper architecture reimplementation, not the stride2 TRI-HAR repository variant.
    """
    def __init__(self,channels):
        super().__init__()
        self.conv=nn.Sequential(*[layer for i in range(4) for layer in (nn.Conv2d(1 if i==0 else 64,64,(5,1)),nn.ReLU())])
        self.dropout=nn.Dropout(.5)
        self.lstm1=nn.LSTM(channels*64,128,batch_first=True)
        self.lstm2=nn.LSTM(128,128,batch_first=True)
        self.classifier=nn.Linear(128,33)
    def forward(self,x):
        x=self.conv(x).permute(0,2,1,3).flatten(2)
        x,_=self.lstm1(self.dropout(x));x,_=self.lstm2(self.dropout(x))
        return self.classifier(self.dropout(x[:,-1]))

class Comparator(nn.Module):
    def __init__(self,name,representation,seed=13):
        super().__init__();self.name=name;self.representation=representation
        if representation not in ('raw','mag_dot'):raise ValueError(representation)
        width=6 if representation=='raw' else 5
        if name=='dynamicwhar':
            self.core=load('dynamic','modules').DynamicWHAR(node_num=9,node_dim=width,window_size=50,channel_dim=32,time_reduce_size=8,hid_dim=128,class_num=33)
            # Author edge_init selects the upper triangle, in row-major order.
            edges=torch.triu_indices(9,9,1)
            self.register_buffer('receivers',torch.eye(9)[edges[0]])
            self.register_buffer('senders',torch.eye(9)[edges[1]])
        elif name=='decomposewhar':
            # Preserve author REALDISP P50/S25 (two patches at project window50).
            self.core=load('decompose','modules').DecomposeWHAR(9,width,50,D=64,P=50,S=25,kernel_size=3,r=1,num_layers=2,num_m_layers=1,num_a_layers=1,num_classes=33)
        elif name=='deepconvlstm':self.core=DeepConvLSTM(9*width)
        elif name=='trihar':
            if representation!='raw':raise ValueError('TRI-HAR requires raw triaxial vectors')
            args=SimpleNamespace(num_pos=9,num_sensor=2,num_neighbors=5,rot_order='1-2',rot_type='custom',gpu=None,seed=seed,psi_scale_type=3,in_dim=128,shape=1,negative_slope=.2,location_fusion='concat',location_batch_chunk=64)
            self.core=load('tri','models.tri_har_locwise').TRI_HAR_LocWise(args,33).double()
        else:raise ValueError(name)
    def author_input(self,x,a):
        if x.ndim!=4 or x.shape[1:3]!=(50,9):raise ValueError('Expected B,50,9,F')
        if not a.bool().any(-1).all():raise ValueError('All-missing samples require abstention')
        x=x*a[:,None,:,None]
        if self.name in ('dynamicwhar','decomposewhar'):return x.permute(0,2,1,3).contiguous()
        v=x.flatten(2).unsqueeze(1)
        return v.double() if self.name=='trihar' else v
    def _apply(self,fn):
        super()._apply(fn)
        if self.name=='trihar':
            # Author rotation constants are plain nested dictionaries, not buffers.
            seen=set()
            def move(d):
                if id(d) in seen:return
                seen.add(id(d))
                for k,v in d.items():
                    if torch.is_tensor(v):d[k]=fn(v)
                    elif isinstance(v,dict):move(v)
            for module in self.core.modules():
                if hasattr(module,'rot_configs'):move(module.rot_configs)
        return self
    def forward(self,x,a):
        v=self.author_input(x,a)
        if self.name=='dynamicwhar':y=self.core(v,self.receivers,self.senders)
        elif self.name=='decomposewhar':_,y=self.core(v)
        else:y=self.core(v)
        return y,None
