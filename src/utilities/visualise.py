# (optional) plotting masks, boxes, confusion matrices, etc.

# visualize.py
import matplotlib.pyplot as plt

class RealTimeLossPlot:
    def __init__(self, num_epochs):
        self.num_epochs = num_epochs
        self.train_losses = []
        self.val_losses = []

        plt.ion()  # enable interactive mode
        self.fig, self.ax = plt.subplots(figsize=(8,5))
        self.line_train, = self.ax.plot([], [], label="Train Loss", color="blue")
        self.line_val, = self.ax.plot([], [], label="Val Loss", color="orange")
        self.ax.set_xlim(1, num_epochs)
        self.ax.set_ylim(0, 5)  # initial y-limit, can auto-adjust
        self.ax.set_xlabel("Epoch")
        self.ax.set_ylabel("Loss")
        self.ax.set_title("Training & Validation Loss")
        self.ax.legend()
        self.ax.grid(True)
        plt.show()

    def update(self, epoch, train_loss, val_loss):
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)

        self.line_train.set_data(range(1, epoch+2), self.train_losses)
        self.line_val.set_data(range(1, epoch+2), self.val_losses)

        # adjust y-axis automatically
        all_losses = self.train_losses + self.val_losses
        self.ax.set_ylim(0, max(all_losses)*1.1)

        self.ax.relim()
        self.ax.autoscale_view()
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()