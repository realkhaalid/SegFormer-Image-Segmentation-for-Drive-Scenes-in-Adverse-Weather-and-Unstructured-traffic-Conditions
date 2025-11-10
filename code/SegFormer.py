import torch
from torch.utils.data import DataLoader
from transformers import SegformerForSemanticSegmentation
import tqdm
import os
from ImageProcessing import (
    train_dataset_rgb, validation_dataset_rgb,
    train_dataset_rgb_edge_detection, validation_dataset_rgb_edge_detection,
    train_dataset_fused, validation_dataset_fused,
    train_dataset_fused_edge_detection, validation_dataset_fused_edge_detection,
    class_map
)

print("here3")
#Checkpoint Directory
#os.makedirs("Checkpoints_fused_ED", exist_ok=True)

#Hyperparameters
LEARNING_RATE = 5e-5
WEIGHT_DECAY = 0.01
BATCH_SIZE = 4
EPOCHS = 10

#Model config
num_classes = len(class_map)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = SegformerForSemanticSegmentation.from_pretrained(
    "nvidia/segformer-b0-finetuned-ade-512-512",
    num_labels=num_classes,
    ignore_mismatched_sizes=True
).to(device)
criteria = torch.nn.CrossEntropyLoss(ignore_index=255)
optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

#Set up data loaders
train_rgb_data_loader = DataLoader(train_dataset_rgb, batch_size=BATCH_SIZE, shuffle=True)
train_rgb_edge_detection_data_loader = DataLoader(train_dataset_rgb_edge_detection, batch_size=BATCH_SIZE, shuffle=True)
train_fused_data_loader = DataLoader(train_dataset_fused, batch_size=BATCH_SIZE, shuffle=True)
train_fused_edge_detection_data_loader = DataLoader(train_dataset_fused_edge_detection, batch_size=BATCH_SIZE, shuffle=True)
validation_rgb_data_loader = DataLoader(validation_dataset_rgb, batch_size=BATCH_SIZE, shuffle=False)
validation_rgb_edge_detection_data_loader = DataLoader(validation_dataset_rgb_edge_detection, batch_size=BATCH_SIZE, shuffle=False)
validation_fused_data_loader = DataLoader(validation_dataset_fused, batch_size=BATCH_SIZE, shuffle=False)
validation_fused_edge_detection_data_loader = DataLoader(validation_dataset_fused_edge_detection, batch_size=BATCH_SIZE, shuffle=False)

"""
best_validation_loss = float("inf")
save_every_N_epochs = 2
for epoch in range(EPOCHS):
    #Training loop rgb
    model.train()
    total_loss = 0
    for image, mask in tqdm.tqdm(train_rgb_data_loader):
        image, mask = image.to(device), mask.to(device)
        outputs = model(pixel_values=image)
        logits = outputs.logits
        resolution = mask.shape[-2:]
        logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
        )
        loss = criteria(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch: {epoch+1}, Loss: {total_loss / len(train_rgb_data_loader)}")

    #Validation loop rgb
    model.eval()
    with torch.no_grad():
        validation_loss = 0
        for image, mask in tqdm.tqdm(validation_rgb_data_loader):
            image, mask = image.to(device), mask.to(device)
            outputs = model(pixel_values=image)
            logits = outputs.logits
            resolution = mask.shape[-2:]
            logits = torch.nn.functional.interpolate(
                logits,
                size=resolution,
                mode="bilinear",
                align_corners=False
            )
            loss = criteria(logits, mask)
            validation_loss += loss.item()

    print(f"Validation loss: {validation_loss / len(validation_rgb_data_loader)}")

    #Save best weights
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        torch.save(model.state_dict(), "Checkpoints/segformer_best.pth")

    #Save checkpoints
    if (epoch + 1) % save_every_N_epochs == 0:
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": best_validation_loss
        }, f"Checkpoints/segformer_checkpoint_epoch{epoch+1}.pth")

print("complete")"""

"""
best_validation_loss = float("inf")
save_every_N_epochs = 2
for epoch in range(EPOCHS):
    #Training loop rgb
    model.train()
    total_loss = 0
    for image, mask in tqdm.tqdm(train_fused_data_loader):
        image, mask = image.to(device), mask.to(device)
        outputs = model(pixel_values=image)
        logits = outputs.logits
        resolution = mask.shape[-2:]
        logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
        )
        loss = criteria(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch: {epoch+1}, Loss: {total_loss / len(train_fused_data_loader)}")

    #Validation loop rgb
    model.eval()
    with torch.no_grad():
        validation_loss = 0
        for image, mask in tqdm.tqdm(validation_fused_data_loader):
            image, mask = image.to(device), mask.to(device)
            outputs = model(pixel_values=image)
            logits = outputs.logits
            resolution = mask.shape[-2:]
            logits = torch.nn.functional.interpolate(
                logits,
                size=resolution,
                mode="bilinear",
                align_corners=False
            )
            loss = criteria(logits, mask)
            validation_loss += loss.item()

    print(f"Validation loss: {validation_loss / len(validation_fused_data_loader)}")

    #Save best weights
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        torch.save(model.state_dict(), "Checkpoints_fused/segformer_best.pth")

    #Save checkpoints
    if (epoch + 1) % save_every_N_epochs == 0:
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": best_validation_loss
        }, f"Checkpoints_fused/segformer_checkpoint_epoch{epoch+1}.pth")

print("complete")"""

"""
best_validation_loss = float("inf")
save_every_N_epochs = 2
for epoch in range(EPOCHS):
    #Training loop rgb
    model.train()
    total_loss = 0
    for image, mask in tqdm.tqdm(train_rgb_edge_detection_data_loader):
        image, mask = image.to(device), mask.to(device)
        outputs = model(pixel_values=image)
        logits = outputs.logits
        resolution = mask.shape[-2:]
        logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
        )
        loss = criteria(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch: {epoch+1}, Loss: {total_loss / len(train_rgb_edge_detection_data_loader)}")

    #Validation loop rgb
    model.eval()
    with torch.no_grad():
        validation_loss = 0
        for image, mask in tqdm.tqdm(validation_rgb_edge_detection_data_loader):
            image, mask = image.to(device), mask.to(device)
            outputs = model(pixel_values=image)
            logits = outputs.logits
            resolution = mask.shape[-2:]
            logits = torch.nn.functional.interpolate(
                logits,
                size=resolution,
                mode="bilinear",
                align_corners=False
            )
            loss = criteria(logits, mask)
            validation_loss += loss.item()

    print(f"Validation loss: {validation_loss / len(validation_rgb_edge_detection_data_loader)}")

    #Save best weights
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        torch.save(model.state_dict(), "Checkpoints_rgb_ED/segformer_best.pth")

    #Save checkpoints
    if (epoch + 1) % save_every_N_epochs == 0:
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": best_validation_loss
        }, f"Checkpoints_rgb_ED/segformer_checkpoint_epoch{epoch+1}.pth")

print("complete")"""

"""
best_validation_loss = float("inf")
save_every_N_epochs = 2
for epoch in range(EPOCHS):
    #Training loop rgb
    model.train()
    total_loss = 0
    for image, mask in tqdm.tqdm(train_fused_edge_detection_data_loader):
        image, mask = image.to(device), mask.to(device)
        outputs = model(pixel_values=image)
        logits = outputs.logits
        resolution = mask.shape[-2:]
        logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
        )
        loss = criteria(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch: {epoch+1}, Loss: {total_loss / len(train_fused_edge_detection_data_loader)}")

    #Validation loop rgb
    model.eval()
    with torch.no_grad():
        validation_loss = 0
        for image, mask in tqdm.tqdm(validation_fused_edge_detection_data_loader):
            image, mask = image.to(device), mask.to(device)
            outputs = model(pixel_values=image)
            logits = outputs.logits
            resolution = mask.shape[-2:]
            logits = torch.nn.functional.interpolate(
                logits,
                size=resolution,
                mode="bilinear",
                align_corners=False
            )
            loss = criteria(logits, mask)
            validation_loss += loss.item()

    print(f"Validation loss: {validation_loss / len(validation_fused_edge_detection_data_loader)}")

    #Save best weights
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        torch.save(model.state_dict(), "Checkpoints_fused_ED/segformer_best.pth")

    #Save checkpoints
    if (epoch + 1) % save_every_N_epochs == 0:
        torch.save({
            "epoch": epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": best_validation_loss
        }, f"Checkpoints_fused_ED/segformer_checkpoint_epoch{epoch+1}.pth")

print("complete")"""

checkpoint_path = "Checkpoints_rgb/segformer_checkpoint_epoch10.pth"
checkpoint = torch.load(checkpoint_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
start_epoch = checkpoint["epoch"]
best_validation_loss = checkpoint["best_validation_loss"]
save_every_N_epochs = 2
for epoch in range(EPOCHS):
    #Training loop rgb
    model.train()
    total_loss = 0
    for image, mask in tqdm.tqdm(train_rgb_data_loader):
        image, mask = image.to(device), mask.to(device)
        outputs = model(pixel_values=image)
        logits = outputs.logits
        resolution = mask.shape[-2:]
        logits = torch.nn.functional.interpolate(
            logits,
            size=resolution,
            mode="bilinear",
            align_corners=False
        )
        loss = criteria(logits, mask)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch: {epoch+start_epoch+1}, Loss: {total_loss / len(train_rgb_data_loader)}")

    #Validation loop rgb
    model.eval()
    with torch.no_grad():
        validation_loss = 0
        for image, mask in tqdm.tqdm(validation_rgb_data_loader):
            image, mask = image.to(device), mask.to(device)
            outputs = model(pixel_values=image)
            logits = outputs.logits
            resolution = mask.shape[-2:]
            logits = torch.nn.functional.interpolate(
                logits,
                size=resolution,
                mode="bilinear",
                align_corners=False
            )
            loss = criteria(logits, mask)
            validation_loss += loss.item()

    print(f"Validation loss: {validation_loss / len(validation_rgb_data_loader)}")

    #Save best weights
    if validation_loss < best_validation_loss:
        best_validation_loss = validation_loss
        torch.save(model.state_dict(), "Checkpoints_rgb/segformer_best.pth")

    #Save checkpoints
    if (epoch + 1 + start_epoch) % save_every_N_epochs == 0:
        torch.save({
            "epoch": epoch + start_epoch + 1,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "validation_loss": validation_loss,
            "best_validation_loss": best_validation_loss
        }, f"Checkpoints_rgb/segformer_checkpoint_epoch{epoch+start_epoch+1}.pth")

print("complete")