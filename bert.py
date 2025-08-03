import torch
import yaml
class Embedding(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        self.word_embedding=torch.nn.Linear(vocab_size,dmodel)
        self.positional_enocoding=torch.nn.Linear(context_size,dmodel)
        self.sentence_embedding=torch.nn.Linear(2,dmodel)
    def forward(self,word_embedding,positional_enocoding,sentence_embedding):
        return self.word_embedding(word_embedding)+\
            self.positional_enocoding(positional_enocoding)+\
                self.sentence_embedding(sentence_embedding)
    def __repr__(self):
        return dict['Embedding']
class SelfAttention(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        dv=dmodel
        self.dk=dmodel
        self.query=torch.nn.Linear(dmodel,self.dk)
        self.key=torch.nn.Linear(dmodel,self.dk)
        self.value=torch.nn.Linear(dmodel,dv)
    def forward(self,x):
        q=self.query(x)
        k=self.key(x)
        v=self.value(x)
        A=torch.nn.functional.softmax((q.T@k)/torch.sqrt(self.dk),dim=-1)
        output=v@A
        return output
    def __repr__(self):
        return dict['SelfAttention']
class AddAndNorm(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        dv=dmodel
        dk=dmodel
        self.add=lambda a,b:a+b
        self.layer_normalization=torch.nn.LayerNorm(dv)
    def forward(self,x,fx):
        return self.layer_normalization(self.add(x,fx))
    def __repr__(self):
        return dict['AddAndNorm']
class FFN(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        dv=dmodel
        dk=dmodel
        self.FFN=torch.nn.Linear(dv,dv)
    def forward(self,x):
        return self.FFN(x)
    def __repr__(self):
        return dict['FFN']

class Encoder(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        # single_head
        self.self_attention=SelfAttention(**dict)
        #add and norm
        self.add_and_norm1=AddAndNorm(**dict)
        #feed forward
        self.FFN=FFN(**dict)
        #add and norm
        self.add_and_norm2=AddAndNorm(**dict)
    def forward(self,x):
        x=self.add_and_norm1(x,self.self_attention(x))
        x=self.add_and_norm2(x,self.FFN(x))
        return x
    def __repr__(self):
        return f"""Encoder(
{self.self_attention}
{self.add_and_norm1}
{self.FFN}
{self.add_and_norm2}
)"""






class Bert(torch.nn.Module):
    def __init__(self,dmodel,head,vocab_size,context_size):
        super().__init__()
        dict={'dmodel':dmodel,
              'head':dmodel,
              'vocab_size':vocab_size,
              'context_size':context_size}
        n=12
        dv=dmodel
        dk=dmodel
        #embedding
        self.embedding=Embedding(**dict)
        self.encoders=torch.nn.ModuleList([Encoder(**dict) for _ in range(n)])
    def forward(self,x):
        x=self.embedding(x)
        for layer in self.encoders:
            x=layer(x)
        return x
    def __repr__(self):
        return f"""{self.embedding}
{self.encoders}"""

if __name__=="__main__":
    with open('config.yaml', 'r') as file:
        dict=yaml.load(file,Loader=yaml.FullLoader)