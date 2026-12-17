"""Class-conditional Grounding DINO detector for SAHI, with an independent full-frame baseline."""
from __future__ import annotations
import os
from pathlib import Path
import math

WORK = Path(__file__).resolve().parent/'inference'
os.environ.setdefault('HF_HOME', str(WORK / 'hf-cache'))
os.environ.setdefault('TORCH_HOME', str(WORK / 'torch-cache'))
os.environ.setdefault('MPLCONFIGDIR', str(WORK / 'mpl'))
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'

import numpy as np
from PIL import Image
import torch
from sahi.models.base import DetectionModel
from sahi.prediction import ObjectPrediction
from sahi.predict import get_prediction, get_sliced_prediction
from sahi.postprocess.combine import NMSPostprocess
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection

VERSION = 'gdino-tiny-a2bb814+SAHI0.14.2-512-20-640-v1'
FLOOR = 0.15
SIZE = 512

class DINO(DetectionModel):
    def load_model(self):
        location=str(self.model_path)
        self.processor=AutoProcessor.from_pretrained(location, local_files_only=True, use_fast=False)
        self.model=AutoModelForZeroShotObjectDetection.from_pretrained(
            location, local_files_only=True, use_safetensors=True, disable_custom_kernels=True,
        ).eval().to(self.device)
        self.prompt=''
        self.tokens={}
        self.nms=NMSPostprocess(match_threshold=0.55,match_metric='IOS',class_agnostic=True)
        self.tiles=0

    def set_query(self, phrase):
        if phrase==self.prompt:
            return
        # Use identical background context for the original picture and the slices.
        encoded=self.processor.tokenizer(phrase+'. other objects . furniture . equipment .',return_tensors='pt')
        self.tokens={k:v.to(self.device) for k,v in encoded.items()}
        # Score only the words in the target phrase, ignoring CLS, punctuation, SEP.
        self.end=len(self.processor.tokenizer(phrase)['input_ids'])-1
        if self.end<2 or self.end>64:
            raise ValueError('请输入简短的物品名')
        self.prompt=phrase

    def perform_inference(self,image):
        self.perform_batch_inference([image])

    @torch.inference_mode()
    def perform_batch_inference(self, images):
        if not self.prompt:
            raise ValueError('Missing query')
        self._batch_images=None
        n=len(images)
        h,w=images[0].shape[:2]
        self.patch_hw=(h,w)
        if any(img.shape[:2]!=(h,w) for img in images):
            raise ValueError('Slice batch must be uniform')
        self.tiles+=n
        # Same short-side size for the baseline and each tile. The model gets RGB.
        inp=self.processor.image_processor(images=images,return_tensors='pt',
                      size={'shortest_edge':640,'longest_edge':1024})
        inputs={k:v.to(self.device) for k,v in inp.items()}
        tokens={k:v.expand(n,-1).contiguous().clone() for k,v in self.tokens.items()}
        out=self.model(**inputs,**tokens)
        scores=out.logits[:,:,1:self.end].float().sigmoid().amax(dim=-1)
        boxes=out.pred_boxes.float()
        xy=boxes[:,:,:2]; half=boxes[:,:,2:]*.5
        coords=torch.cat((xy-half,xy+half),dim=-1).clamp(0,1)
        coords=coords*coords.new_tensor([w,h,w,h])
        raw=torch.cat([scores.unsqueeze(-1),coords],dim=-1).cpu().numpy()
        self._original_predictions=[r[r[:,0]>=self.confidence_threshold] for r in raw]

    def _create_object_prediction_list_from_original_predictions(self,shift_amount_list=None,full_shape_list=None):
        shifts=shift_amount_list or [[0,0]]
        if not isinstance(shifts[0],(list,tuple)):shifts=[shifts]
        shapes=full_shape_list or [None]*len(shifts)
        if isinstance(shapes[0],(int,float)):shapes=[shapes]
        lists=[]
        for i,items in enumerate(self._original_predictions):
            preds=[]
            for score,x1,y1,x2,y2 in items:
                if x2-x1 < 3 or y2-y1 < 3 or not all(math.isfinite(x) for x in (score,x1,y1,x2,y2)):
                    continue
                # Ignore tiny fragments at internal cut lines, never on an original boundary.
                # A full view of these narrow candidates fits in the overlapping neighbour.
                ph,pw=self.patch_hw
                fh,fw=shapes[i] if shapes[i] else (ph,pw)
                sx,sy=shifts[i]
                if (x2-x1 < .19*pw and ((sx>0 and x1<2) or (sx+pw<fw and x2>pw-2))) or (
                    y2-y1 < .19*ph and ((sy>0 and y1<2) or (sy+ph<fh and y2>ph-2))):
                    continue
                preds.append(ObjectPrediction(bbox=[float(x1),float(y1),float(x2),float(y2)],
                     category_id=0,category_name=self.prompt,score=float(score),
                     shift_amount=list(shifts[i]),full_shape=shapes[i]))
            lists.append(self.nms(preds) if len(preds)>1 else preds)
        self._object_prediction_list_per_image=lists

def init():
    torch.set_num_threads(min(2,os.cpu_count() or 2))
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    return DINO(model_path=str(WORK/'dino-tiny'),device='cuda:0',
                confidence_threshold=FLOOR,category_mapping={'0':'target'})

def to_list(preds,w,h):
    out=[]
    for p in sorted(preds,key=lambda p:p.score.value,reverse=True):
        box=[min(max(0,round(v,1)),[w,h][i%2]) for i,v in enumerate(p.bbox.to_xyxy())]
        if box[2]<=box[0] or box[3]<=box[1]:continue
        out.append({'box':box,'score':round(float(p.score.value),5)})
    return out

def detect(model, image_path, phrase):
    with Image.open(image_path) as src:
        image=src.convert('RGB')
    w,h=image.size
    model.set_query(phrase)
    whole=get_prediction(image, detection_model=model,verbose=0)
    model.tiles=0
    cut=get_sliced_prediction(image,detection_model=model,slice_width=SIZE,slice_height=SIZE,
        overlap_width_ratio=.20,overlap_height_ratio=.20,perform_standard_pred=False,
        postprocess_type='NMS',postprocess_match_metric='IOS',postprocess_match_threshold=.55,
        batch_size=6,verbose=0,auto_slice_resolution=False)
    return {'whole':to_list(whole.object_prediction_list,w,h),
            'slice':to_list(cut.object_prediction_list,w,h),'tiles':model.tiles}
