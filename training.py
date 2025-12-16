# Training Hyperparameters
optimizer = torch.optim.Adam(model.parameters(), lr=2e-5)
criterion = nn.BCELoss()
epochs = 15

# Training Loop
for epoch in range(epochs):
    model.train()
    total_loss = 0
    
    for batch in train_dataloader:
        # Unpack batch
        images = batch['image'].to(device)
        input_ids = batch['input_ids'].to(device)
        mask = batch['attention_mask'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        # Forward Pass
        predictions = model(images, input_ids, mask)
        
        # Calculate Loss
        loss = criterion(predictions, labels.float().unsqueeze(1))
        
        # Backward Pass
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        
    print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(train_dataloader):.4f}")