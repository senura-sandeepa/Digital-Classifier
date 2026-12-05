def train_model (model, x_train, y_train, epochs=100, batch_size=32):

    for epoch in range(epochs):

        total_loss = 0

        for start in range (0, len(x_train), batch_size):

            x_batch = x_train[start : start + batch_size]
            y_batch = y_train[start : start + batch_size]

            loss = model.train(x_batch, y_batch)
            total_loss += loss * len(x_batch)

        epoch_loss = total_loss / len(x_train)
        print(f"Epoch: {epoch + 1}, Loss: {epoch_loss:.4f}")

    return model