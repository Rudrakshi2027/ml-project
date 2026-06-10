import matplotlib.pyplot as plt

# Data from all experiments
experiments = {
    "Adam lr=0.001 (baseline)": {"train_acc": [0.174, 0.681, 0.841, 0.841, 0.855, 0.928, 0.957, 0.942, 1.000, 0.986, 0.957, 1.000, 0.986, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000, 1.000], "val_acc": [0.667, 0.889, 0.722, 0.722, 0.833, 0.833, 0.833, 0.889, 0.944, 0.889, 0.944, 0.944, 0.944, 0.944, 0.944, 0.889, 0.889, 0.889, 0.889, 0.889]},
    "SGD lr=0.001 (failed)": {"train_acc": [0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.261, 0.290, 0.275, 0.261, 0.261, 0.261, 0.261, 0.304, 0.319, 0.304], "val_acc": [0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222, 0.222]},
    "Adam lr=0.01 (unstable)": {"train_acc": [0.246, 0.304, 0.594, 0.768, 0.884, 0.855, 0.986, 0.928, 0.942, 0.971, 0.957, 0.899, 0.913, 0.971, 0.725, 0.928, 0.942, 0.913, 0.884, 0.957], "val_acc": [0.333, 0.500, 0.556, 0.778, 0.667, 0.833, 0.722, 0.778, 0.889, 0.833, 0.667, 0.778, 0.889, 0.500, 0.611, 0.778, 0.667, 0.667, 0.667, 0.667]},
    "Adam lr=0.0001 (slow)": {"train_acc": [0.377, 0.551, 0.623, 0.638, 0.768, 0.768, 0.710, 0.797, 0.812, 0.797, 0.754, 0.826, 0.797, 0.812, 0.841, 0.855, 0.884, 0.870, 0.884, 0.942], "val_acc": [0.389, 0.389, 0.500, 0.556, 0.667, 0.778, 0.778, 0.778, 0.889, 0.833, 0.833, 0.778, 0.833, 0.889, 0.889, 0.889, 0.889, 0.833, 0.833, 0.889]},
}

epochs = range(1, 21)

# Plot 1 - Learning Rate Comparison
plt.figure(figsize=(12, 5))
plt.subplot(1, 2, 1)
for name, data in experiments.items():
    plt.plot(epochs, data["train_acc"], label=name)
plt.title("Train Accuracy - Learning Rate Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(fontsize=7)
plt.grid(True)

plt.subplot(1, 2, 2)
for name, data in experiments.items():
    plt.plot(epochs, data["val_acc"], label=name)
plt.title("Val Accuracy - Learning Rate Comparison")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.legend(fontsize=7)
plt.grid(True)
plt.tight_layout()
plt.savefig("plot_learning_rate.png")
print("Saved plot_learning_rate.png")

# Plot 2 - Final Val Accuracy Bar Chart
plt.figure(figsize=(10, 6))
names = ["Adam\nlr=0.001", "SGD\nlr=0.001", "SGD\nlr=0.01", "Adam\nlr=0.01", "Adam\nlr=0.0001", "Batch=8", "Batch=64", "Dropout=0.0", "Dropout=0.5", "50 Epochs", "L2 Reg"]
val_accs = [0.889, 0.222, 0.722, 0.667, 0.889, 0.833, 0.889, 0.889, 0.889, 0.833, 0.889]
colors = ["green" if v >= 0.88 else "orange" if v >= 0.7 else "red" for v in val_accs]
plt.bar(names, val_accs, color=colors)
plt.title("Final Validation Accuracy - All Experiments")
plt.ylabel("Accuracy")
plt.ylim(0, 1.1)
plt.axhline(y=0.889, color="green", linestyle="--", label="Baseline (89%)")
plt.legend()
plt.grid(axis="y")
plt.tight_layout()
plt.savefig("plot_all_experiments.png")
print("Saved plot_all_experiments.png")

print("Done!")