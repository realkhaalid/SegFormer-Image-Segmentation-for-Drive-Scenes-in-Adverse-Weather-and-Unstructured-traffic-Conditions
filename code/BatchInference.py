import torch
import numpy as np
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
import tqdm
import os
from PIL import Image
from ImageProcessing import validation_dataset_rgb, class_map

#Create Predictions Directory
os.makedirs("predictions_fused_ED", exist_ok=True)
os.makedirs("gt_masks_fused_ED", exist_ok=True)

#Load model
num_classes = len(class_map)
model_path = "Checkpoints_fused_ED/segformer_best.pth"
model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels=num_classes,
    ignore_mismatched_sizes=True
)
model.load_state_dict(torch.load(model_path))
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.eval().to(device)

#Data loader
loader = DataLoader(validation_dataset_rgb, batch_size=1, shuffle=False)

#Inference loop
for id, (image, mask) in enumerate(tqdm.tqdm(loader)):
    image = image.to(device)
    mask = mask.squeeze(0).cpu().numpy().astype(np.uint8) 
    with torch.no_grad():
        outputs = model(pixel_values=image)
        logits = outputs.logits
    resolution = mask.shape[-2:]
    logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
    )
    prediction = torch.argmax(logits, dim=1)[0].cpu().numpy().astype(np.uint8)
    pred_path = os.path.join("predictions_fused_ED", f"{id:05d}.png")
    gt_path = os.path.join("gt_masks_fused_ED", f"{id:05d}.png")
    #Save prediction with mask
    Image.fromarray(prediction).save(pred_path)
    Image.fromarray(mask).save(gt_path)