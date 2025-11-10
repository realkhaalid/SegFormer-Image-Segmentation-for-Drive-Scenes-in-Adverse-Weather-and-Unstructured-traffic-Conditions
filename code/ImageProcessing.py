import torch
import numpy as np
from torchvision import transforms
from PIL import Image, ImageDraw
import os
import json
import cv2
from FusionNet import FusionNet

print("here2")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
fusion_model = FusionNet().to(device)
fusion_model.load_state_dict(torch.load("bestFusionNet.pth", map_location=device))
fusion_model.eval() 

data_root = "G:/My Drive/data"

IMAGE_WIDTH = 2048
IMAGE_HEIGHT = 1536

class_map = {
    #Drivable
    "road": 0,
    "parking": 1,
    "drivable fallback": 2,
    #Non-Drivable
    "sidewalk": 3,
    "non-drivable fallback": 4,
    #Living Things
    "person": 5,
    "animal": 6,
    "rider": 7,
    #Vehicles
    "motorcycle": 8,
    "bicycle": 9,
    "autorickshaw": 10,
    "car": 11,
    "truck": 12,
    "bus": 13,
    "caravan": 14,
    "vehicle fallback": 15,
    #Road Side Objects
    "curb": 16,
    "wall": 17,
    "fence": 18,
    "guard rail": 19,
    "billboard": 20,
    "traffic sign": 21,
    "traffic light": 22,
    "pole": 23,
    "obs-str-bar-fallback": 24,
    #Far Objects
    "building": 25,
    "bridge": 26,
    "vegetation": 27,
    #Sky
    "sky": 28,
    "fallback background": 29
}

def add_edge_detection_channel(image_tensor):
    image = image_tensor.permute(1,2,0).numpy() * 255
    image = image.astype(np.uint8)
    image_grayscale = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    image_edge_detection = cv2.Canny(image_grayscale, 100, 200)
    image_edge_detection_tensor = torch.from_numpy(image_edge_detection / 255).unsqueeze(0).float()
    final_tensor = image_edge_detection_tensor.repeat(3, 1, 1) + image_tensor
    
    return final_tensor

class rgbImagesDataset(torch.utils.data.Dataset):

    def __init__(self,data_root,split="train",transform=None,label_tranform=None):
        self.rgb_dir = os.path.join(data_root,split,"rgb")
        self.labels_dir = os.path.join(data_root,split,"labels")
        self.transform = transform
        self.label_transform = label_tranform
        self.images = []

        for subdir in os.listdir(self.rgb_dir):
            subdir_path = os.path.join(self.rgb_dir, subdir)
            if os.path.isdir(subdir_path):
                for file in os.listdir(subdir_path):
                    if file.endswith("_rgb.png"):
                        self.images.append(os.path.join(subdir, file))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        root_path = self.images[index]
        rgb_path = os.path.join(self.rgb_dir, root_path)
        labels_path = os.path.join(self.labels_dir, root_path.replace("_rgb.png", "_mask.json"))
        rgb_image = Image.open(rgb_path).convert("RGB")
        file = open(labels_path, "r")
        gt_seg = json.load(file)
        seg_mask = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), 0)
        for object in gt_seg["objects"]:
            label = object["label"]
            polygon = [(x, y) for x, y in object["polygon"]]
            class_id = class_map.get(label, 255)
            if isinstance(polygon, list) and len(polygon) >= 3:
                ImageDraw.Draw(seg_mask).polygon(polygon, outline=class_id, fill=class_id)
            
        if self.transform:
            rgb_image = self.transform(rgb_image)
        
        if self.label_transform:
            seg_mask = self.label_transform(seg_mask)

        return rgb_image, seg_mask
    
class rgbEdgeDetectionImagesDataset(torch.utils.data.Dataset):

    def __init__(self,data_root,split="train",transform=None,label_tranform=None):
        self.rgb_dir = os.path.join(data_root,split,"rgb")
        self.labels_dir = os.path.join(data_root,split,"labels")
        self.transform = transform
        self.label_transform = label_tranform
        self.images = []

        for subdir in os.listdir(self.rgb_dir):
            subdir_path = os.path.join(self.rgb_dir, subdir)
            if os.path.isdir(subdir_path):
                for file in os.listdir(subdir_path):
                    if file.endswith("_rgb.png"):
                        self.images.append(os.path.join(subdir, file))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        root_path = self.images[index]
        rgb_path = os.path.join(self.rgb_dir, root_path)
        labels_path = os.path.join(self.labels_dir, root_path.replace("_rgb.png", "_mask.json"))
        rgb_image = Image.open(rgb_path).convert("RGB")
        file = open(labels_path, "r")
        gt_seg = json.load(file)
        seg_mask = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), 0)
        for object in gt_seg["objects"]:
            label = object["label"]
            polygon = [(x, y) for x, y in object["polygon"]]
            class_id = class_map.get(label, 255)
            if isinstance(polygon, list) and len(polygon) >= 3:
                ImageDraw.Draw(seg_mask).polygon(polygon, outline=class_id, fill=class_id)
            
        if self.transform:
            rgb_image = self.transform(rgb_image)
        
        if self.label_transform:
            seg_mask = self.label_transform(seg_mask)

        return rgb_image, seg_mask    
        
class nirImagesDataset(torch.utils.data.Dataset):

    def __init__(self,data_root,split="train",transform=None,label_tranform=None):
        self.nir_dir = os.path.join(data_root,split,"nir")
        self.labels_dir = os.path.join(data_root,split,"labels")
        self.transform = transform
        self.label_transform = label_tranform
        self.images = []

        for subdir in os.listdir(self.nir_dir):
            subdir_path = os.path.join(self.nir_dir, subdir)
            if os.path.isdir(subdir_path):
                for file in os.listdir(subdir_path):
                    if file.endswith("_nir.png"):
                        self.images.append(os.path.join(subdir, file))
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, index):
        root_path = self.images[index]
        nir_path = os.path.join(self.nir_dir, root_path)
        gt_seg_path = os.path.join(self.labels_dir, root_path.replace("_nir.png", "_mask.json"))
        nir_image = Image.open(nir_path).convert("L")
        file = open(gt_seg_path, "r")
        gt_seg = json.load(file)
        seg_mask = Image.new("L", (IMAGE_WIDTH, IMAGE_HEIGHT), 0)
        for object in gt_seg["objects"]:
            label = object["label"]
            polygon = [(x, y) for x, y in object["polygon"]]   
            class_id = class_map.get(label, 255)
            if isinstance(polygon, list) and len(polygon) >= 3:
                ImageDraw.Draw(seg_mask).polygon(polygon, outline=class_id, fill=class_id)
            
        if self.transform:
            nir_image = self.transform(nir_image)

        if self.label_transform:
            seg_mask = self.label_transform(seg_mask)    

        return nir_image, seg_mask
          
class fusedImagesDataset(torch.utils.data.Dataset):
    
    def __init__(self,data_root,split="train",transform=None,label_tranform=None,model=None,device=None):
        ImagesTransform = transforms.Compose([
            transforms.Resize((1024, 768)),
            transforms.ToTensor()
        ])  
        self.rgb_dataset = rgbImagesDataset(data_root, split, transform=ImagesTransform, label_tranform=None)
        self.nir_dataset = nirImagesDataset(data_root, split, transform=ImagesTransform, label_tranform=None)
        self.transform = transform
        self.label_transform = label_tranform
        self.model = model
        self.device = device

    def __len__(self):
        return len(self.rgb_dataset)
    
    def __getitem__(self, index):
        rgb_image, seg_mask = self.rgb_dataset[index]
        nir_image,_ = self.nir_dataset[index]
        rgb_image = rgb_image.unsqueeze(0).to(self.device)
        nir_image = nir_image.unsqueeze(0).to(self.device)
        with torch.no_grad():
            fused_image = self.model(rgb_image, nir_image)
            fused_image = torch.clamp(fused_image, 0, 1).squeeze(0).cpu()

        if self.transform:
            fused_image = self.transform(fused_image)

        if self.label_transform:
            seg_mask = self.label_transform(seg_mask)

        return fused_image, seg_mask
    
RGBandNIR_Transform = transforms.Compose([
    transforms.Resize((1024, 768)),
    transforms.ToTensor()
])

RGBandNIR_label_Transform = transforms.Compose([
    transforms.Resize((1024, 768), interpolation=Image.NEAREST),
    transforms.Lambda(lambda seg_mask: torch.from_numpy(np.array(seg_mask, dtype=np.int64)))
])

fused_label_transform = transforms.Compose([
    transforms.Resize((1024, 768), interpolation=Image.NEAREST),
    transforms.Lambda(lambda seg_mask: torch.from_numpy(np.array(seg_mask, dtype=np.int64)))
])

rgbEdgeDetection_transform = transforms.Compose([
    transforms.Resize((1024, 768)),
    transforms.ToTensor(),
    transforms.Lambda(lambda image: add_edge_detection_channel(image))
])

fusedEdgeDetection_transform = transforms.Compose([
    transforms.Lambda(lambda image: add_edge_detection_channel(image))
])

train_dataset_rgb = rgbImagesDataset(
    data_root,
    split="train",
    transform=RGBandNIR_Transform,
    label_tranform=RGBandNIR_label_Transform
)

validation_dataset_rgb = rgbImagesDataset(
    data_root,
    split="val",
    transform=RGBandNIR_Transform,
    label_tranform=RGBandNIR_label_Transform
)

train_dataset_rgb_edge_detection = rgbImagesDataset(
    data_root,
    split="train",
    transform=rgbEdgeDetection_transform,
    label_tranform=RGBandNIR_label_Transform
)

validation_dataset_rgb_edge_detection = rgbImagesDataset(
    data_root,
    split="val",
    transform=rgbEdgeDetection_transform,
    label_tranform=RGBandNIR_label_Transform
)

train_dataset_fused = fusedImagesDataset(
    data_root,
    split="train",
    transform=None,
    label_tranform=fused_label_transform,
    device=device,
    model=fusion_model
)

validation_dataset_fused = fusedImagesDataset(
    data_root,
    split="val",
    transform=None,
    label_tranform=fused_label_transform,
    device=device,
    model=fusion_model
)

train_dataset_fused_edge_detection = fusedImagesDataset(
    data_root,
    split="train",
    transform=fusedEdgeDetection_transform,
    label_tranform=fused_label_transform,
    device=device,
    model=fusion_model
)

validation_dataset_fused_edge_detection = fusedImagesDataset(
    data_root,
    split="val",
    transform=fusedEdgeDetection_transform,
    label_tranform=fused_label_transform,
    device=device,
    model=fusion_model
)