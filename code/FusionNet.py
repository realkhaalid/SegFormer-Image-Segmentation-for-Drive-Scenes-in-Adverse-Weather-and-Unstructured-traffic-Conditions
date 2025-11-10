import torch
import torch.nn as nn
from torchvision import transforms
import tqdm
from PIL import Image
import os

print("here1")
class FusionNet(nn.Module):

    def __init__(self):
        super().__init__()
        self.conv1_rgb = nn.Conv2d(3,64,kernel_size=3,padding=1)
        self.conv1_nir = nn.Conv2d(1,64,kernel_size=3,padding=1)
        self.conv2 = nn.Conv2d(128,64,kernel_size=3,padding=1)
        self.conv3 = nn.Conv2d(64,64,kernel_size=3,padding=1)
        self.conv4 = nn.Conv2d(64,32,kernel_size=3,padding=1)
        self.conv5 = nn.Conv2d(32,16,kernel_size=3,padding=1)
        self.conv6 = nn.Conv2d(16,3,kernel_size=3,padding=1)
        self.relu = nn.ReLU()

    def forward(self,rgb,nir):
        rgb_features = self.relu(self.conv1_rgb(rgb))
        nir_features = self.relu(self.conv1_nir(nir))
        concat = torch.cat((rgb_features,nir_features),dim=1)
        features = self.relu(self.conv2(concat))
        features = self.relu(self.conv3(features))
        features = self.relu(self.conv4(features))
        features = self.relu(self.conv5(features))
        features = self.conv6(features)

        return features
    
class ImagesDataset(torch.utils.data.Dataset):

    def __init__(self,data_root,split="train",transform=None):
        self.rgb_dir = os.path.join(data_root,split,"rgb")
        self.nir_dir = os.path.join(data_root,split,"nir")
        self.transform = transform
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
        real_path = self.images[index]
        rgb_path = os.path.join(self.rgb_dir, real_path)
        nir_path = os.path.join(self.nir_dir, real_path.replace("_rgb.png", "_nir.png"))
        rgb_image = Image.open(rgb_path).convert("RGB")
        nir_image = Image.open(nir_path).convert("L")

        if self.transform:
            rgb_image = self.transform(rgb_image)
            nir_image = self.transform(nir_image)

        return rgb_image, nir_image

if __name__ == "__main__":
    #Hyperparameters
    batch_size = 8
    learning_rate = 0.001
    num_epochs = 10
    data_root = "G:/My Drive/data"

    transform = transforms.Compose([
        transforms.Resize((1024,768)),
        transforms.ToTensor(),
    ])

    train_dataset = ImagesDataset(data_root,split="train",transform=transform)
    train_loader = torch.utils.data.DataLoader(train_dataset,batch_size=batch_size,shuffle=True)

    val_dataset = ImagesDataset(data_root,split="val",transform=transform)
    val_loader = torch.utils.data.DataLoader(val_dataset,batch_size=batch_size,shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = FusionNet().to(device)
    criteria = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(),lr=learning_rate)

    best_val_loss = float("inf")
    for epoch in range(num_epochs):
        model.train()
        train_loss = 0

        for rgb, nir in tqdm.tqdm(train_loader):
            rgb, nir = rgb.to(device), nir.to(device)
            optimizer.zero_grad()
            outputs = model(rgb,nir)
            loss = criteria(outputs,rgb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        train_loss /= len(train_loader)
        print(f"Train loss at epoch {epoch+1}: {train_loss:.4f}")

        model.eval()
        val_loss = 0

        with torch.no_grad():
            for rgb, nir in tqdm.tqdm(val_loader):
                rgb, nir = rgb.to(device), nir.to(device)
                outputs = model(rgb,nir)
                loss = criteria(outputs,rgb)
                val_loss += loss.item()
    
        val_loss /= len(val_loader)
        print(f"Epoch [{epoch+1}/{num_epochs}], train loss: {train_loss:.4f} val loss: {val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(model.state_dict(), "bestFusionNet.pth")
    
    print("Complete")