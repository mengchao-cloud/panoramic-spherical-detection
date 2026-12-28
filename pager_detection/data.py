import json
from pathlib import Path
from collections import defaultdict
import torch
from PIL import Image
import torchvision.transforms.functional as F
from .geometry import from_degrees


class Indoor360(torch.utils.data.Dataset):
    """Resize the ERP image; angular labels are never scaled by image pixels."""
    def __init__(self, annotations, images, shape=(512,1024), inference_only=False):
        self.path=Path(annotations);self.document=json.loads(self.path.read_text());self.images=sorted(self.document['images'],key=lambda x:x['id']);self.root=Path(images);self.shape=tuple(shape);self.inference_only=inference_only
        self.categories=sorted(self.document['categories'],key=lambda x:x['id']);self.cat_ids=[x['id'] for x in self.categories];self.label={v:k for k,v in enumerate(self.cat_ids)}
        self.annotations=defaultdict(list);self.excluded=[]
        if not inference_only:
            for a in self.document['annotations']:
                b=a['bbox'];assert len(b)==4 and all(torch.isfinite(torch.tensor(b)))
                # Exact acceptance rule from the original Indoor360Dataset.
                if a.get('ignore',False) or a['category_id'] not in self.label or a['area']<=0 or not (0<=b[0]<360 and 0<=b[1]<180 and 0<b[2]<180 and 0<b[3]<180):
                    self.excluded.append(a['id']);continue
                assert not a.get('iscrowd',0),'This adapter requires the verified non-crowd 360Indoor split'
                self.annotations[a['image_id']].append(a)

    def __len__(self):return len(self.images)

    def __getitem__(self,index):
        info=self.images[index]
        with Image.open(self.root/info['file_name']) as image:
            image=image.convert('RGB');original=image.size;image=F.resize(image,list(self.shape));x=F.to_tensor(image)
        x=F.normalize(x,[.485,.456,.406],[.229,.224,.225])
        t=dict(image_id=torch.tensor(info['id']),orig_size=torch.tensor(original[::-1]),size=torch.tensor(self.shape))
        if not self.inference_only:
            ann=self.annotations[info['id']]
            t['bfov']=from_degrees(torch.tensor([a['bbox'] for a in ann],dtype=torch.float32).reshape(-1,4))
            t['labels']=torch.tensor([self.label[a['category_id']] for a in ann],dtype=torch.int64)
        return x,t
