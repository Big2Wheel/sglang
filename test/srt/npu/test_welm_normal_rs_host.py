"""Execute the actual draft helper on CPU tensors with an exact collective oracle.

Imports no NPU backend, model, DeepEP or MegaKernel. A fake collective checks
every packed rank segment, then writes the mathematically reduced rank slice.
"""
import ast
import math
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
from typing import Optional
import unittest
from unittest.mock import patch
import torch

source=Path(__file__).resolve().parents[3] / 'python/sglang/srt/layers/moe/token_dispatcher/normal_allgather_bounded.py'
tree=ast.parse(source.read_text())
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef)]
ns={'math':math,'torch':torch,'MAX_RS_BYTES':8*1024*1024}
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(source),'exec'),ns)
original_rows=ns['chunk_rows']
# Keep CPU test tensors tiny while exercising the exact production loop/tail.
ns['chunk_rows']=lambda shape,size,world:original_rows(shape,size,world,max_bytes=96)

class Oracle:
    @staticmethod
    def get_world_size(group):return 8
    @staticmethod
    def reduce_scatter_tensor(out,packed,group):
        begin=group['begin'];t=group['t'];count=out.shape[0]
        expected_input=group['inputs'][group['rank']].view(8,t,3)[:,begin:begin+count].contiguous().view(8*count,3)
        assert torch.equal(packed,expected_input),'Incorrect rank-major packing'
        full=group['sum'].view(8,t,3)[group['rank']]
        out.copy_(full[begin:begin+count]);group['begin']+=count;group['calls']+=1
ns['dist']=Oracle

class ActualHelperTests(unittest.TestCase):
    def test_all_ranks_and_tail_exact(self):
        for t in (1,2,3,7,8,31,64,513):
            row=(torch.arange(t)%2)[None,:,None]
            dest=torch.arange(8)[:,None,None]
            col=(torch.arange(3)%2)[None,None,:]
            inputs=[(src+1+dest+row+col).bfloat16().view(8*t,3) for src in range(8)]
            expected=torch.stack(inputs).float().sum(0).bfloat16()
            for rank in range(8):
                group={'begin':0,'t':t,'rank':rank,'inputs':inputs,'sum':expected,'calls':0}
                output=torch.full((t,3),float('nan'),dtype=torch.bfloat16)
                ns['bounded_reduce_scatter'](output,inputs[rank],group)
                self.assertTrue(torch.equal(output,expected.view(8,t,3)[rank]))
                self.assertEqual(group['calls'],math.ceil(t/2))
    def test_invalid_dtype_and_stride_rejected(self):
        for x in (torch.ones((8,3),dtype=torch.float32),torch.ones((3,8),dtype=torch.bfloat16).t()):
            with self.assertRaises(ValueError):ns['bounded_reduce_scatter'](torch.empty((1,3)),x,{})
    def test_output_shape_rejected(self):
        with self.assertRaises(ValueError):ns['bounded_reduce_scatter'](torch.empty((2,3)),torch.ones((8,3),dtype=torch.bfloat16),{})

class BindingTests(unittest.TestCase):
    def exercise(self,strategy_name,world=8):
        dispatcher=source.with_name('deepep.py')
        fn=next(n for n in ast.walk(ast.parse(dispatcher.read_text()))
                if isinstance(n,ast.FunctionDef) and n.name=='_maybe_enable_separate_normal_strategy')
        fn.decorator_list=[]
        class Group:
            def size(self):return world
            def rank(self):return 0
            def _get_backend(self,device):return SimpleNamespace(get_hccl_comm_name=lambda rank:str(id(self)))
        class Strategy:
            def __init__(self,runtime,group):self.runtime=runtime;self.group=group
            def get_name(self):return strategy_name
        class Bounded(Strategy):pass
        main,normal=Group(),Group();runtime=object()
        ll=SimpleNamespace(group=main)
        buffer=SimpleNamespace(group=main,low_latency_strategy=ll)
        def initialize(name):buffer.normal_strategy=Strategy(runtime,buffer.group)
        buffer._init_normal_strategy=initialize
        module=ModuleType('sglang.srt.layers.moe.token_dispatcher.normal_allgather_bounded')
        module.BoundedNormalAllGather=Bounded
        scope={'__package__':'sglang.srt.layers.moe.token_dispatcher',
               'DeepEPMode':object,'Optional':Optional,'dist':SimpleNamespace(ProcessGroup=Group),
               '_is_npu':True,'_use_zbal':False,'os':os,'torch':torch,
               'logger':SimpleNamespace(info=lambda *a:None,warning=lambda *a:None)}
        exec(compile(ast.Module(body=[fn],type_ignores=[]),str(dispatcher),'exec'),scope)
        cls=SimpleNamespace(_requested_normal_strategy=lambda mode:strategy_name)
        with patch.dict(sys.modules,{module.__name__:module}),patch.dict(os.environ,{'DEEP_USE_MODE':'default'}):
            scope[fn.name](cls,buffer,object(),normal)
        self.assertIs(buffer.group,main)
        self.assertIs(buffer.low_latency_strategy,ll)
        self.assertIs(ll.group,main)
        self.assertIs(buffer.normal_strategy.group,normal)
        self.assertIs(buffer.normal_strategy.runtime,runtime)
        return isinstance(buffer.normal_strategy,Bounded)
    def test_only_eight_rank_allgather_changes(self):
        self.assertTrue(self.exercise('allgather',8))
        self.assertFalse(self.exercise('allgather',4))
        self.assertFalse(self.exercise('alltoall',8))

if __name__=='__main__':unittest.main()
