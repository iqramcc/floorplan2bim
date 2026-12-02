"""Optional dashboard telemetry. No changes to model/data/RNG behavior."""
import json
import os
import time
from pathlib import Path


def directory():
    value = os.environ.get('FP_MONITOR_DIR')
    return Path(value) if value else None


def emit(channel='progress', **fields):
    root = directory()
    if root is None:
        return
    root.mkdir(parents=True, exist_ok=True)
    path = root / (channel + '.json')
    try:
        previous = json.loads(path.read_text()) if path.exists() else {}
    except (OSError, ValueError):
        previous = {}
    previous.update(fields, updated_at=time.time())
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(previous, allow_nan=False))
    tmp.replace(path)


def stop_requested():
    root = directory()
    return root is not None and (root / 'pause.request').exists()


def preview(image, prediction, target, sample_id):
    root = directory()
    if root is None:
        return
    import numpy as np
    from PIL import Image, ImageDraw
    from src.config import IMAGENET_MEAN, IMAGENET_STD
    palette = np.array([(229,231,235),(252,165,165),(147,197,253),(134,239,172),
                        (196,181,253),(253,186,116),(110,231,183),(55,65,81),
                        (167,139,250),(240,171,252),(209,213,219)], dtype=np.uint8)
    rgb = image.detach().float().cpu().permute(1,2,0).numpy()
    rgb = np.clip((rgb*np.array(IMAGENET_STD)+np.array(IMAGENET_MEAN))*255,0,255).astype(np.uint8)
    panels = [Image.fromarray(rgb), Image.fromarray(palette[target.cpu().numpy()]),
              Image.fromarray(palette[prediction.cpu().numpy()])]
    width, height = panels[0].size
    canvas = Image.new('RGB',(width*3,height+30),'white')
    draw = ImageDraw.Draw(canvas)
    for i,(panel,label) in enumerate(zip(panels,('Validation image','Ground truth','Prediction'))):
        canvas.paste(panel,(width*i,30))
        draw.text((width*i+8,8),label,fill='black')
    root.mkdir(parents=True,exist_ok=True)
    tmp=root/'preview.tmp.png'
    canvas.save(tmp)
    tmp.replace(root/'preview.png')
    emit(preview_sample=str(sample_id), preview_at=time.time())
