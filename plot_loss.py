import matplotlib.pyplot as plt

train_steps, train_losses = [], []
val_steps, val_loss = [], []

log_path = "log/log.txt"

with open(log_path, "r") as f:
    for line in f:
        parts = line.strip().split()

        step = int(parts[0])
        split_type = parts[1]
        loss = float(parts[2])

        if split_type == "train":
            train_steps.append(step)
            train_losses.append(loss)
        elif split_type == "val":
            val_steps.append(step)
            val_loss.append(loss)



plt.figure(figsize=(10, 6), dpi=150)

plt.plot(train_steps, train_losses, label="Training Loss", color="blue", linewidth=1, alpha=0.7)


plt.plot(val_steps, val_loss, label="Validation Loss", color="red", linestyle="--", marker="o", linewidth=2)

plt.title("GPT-2 (124M) Pretraining on FineWeb-Edu - v4h", fontsize=16, fontweight="bold")
plt.xlabel("Training Steps", fontsize=12)
plt.ylabel("Cross-Entropy Loss", fontsize=12)
plt.legend(fontsize=12)
plt.grid(True, linestyle=":", alpha=0.6)

final_val_loss = val_loss[-1]
plt.text(val_steps[-1] * 0.6, final_val_loss + 1, 
         f"Final Val Loss: {final_val_loss:.4f}", 
         fontsize=12, bbox=dict(facecolor='white', alpha=0.8, edgecolor='red'))

plt.savefig("loss_curve.png", bbox_inches="tight")
print("Plot saved as loss_curve.png!")

plt.show() 