import numpy as np
from math import isnan

from matplotlib import pyplot as plt
import matplotlib.gridspec as gridspec


def subplots_centered(nrows, ncols, figsize, nfigs):
    """
    Modification of matplotlib plt.subplots(),
    useful when some subplots are empty.

    It returns a grid where the plots
    in the **last** row are centered.

    Inputs
    ------
        nrows, ncols, figsize: same as plt.subplots()
        nfigs: real number of figures
    """
    assert nfigs < nrows * ncols, "No empty subplots, use normal plt.subplots() instead"

    fig = plt.figure(figsize=figsize)
    axs = []

    m = nfigs % ncols
    m = range(1, ncols + 1)[-m]  # subdivision of columns
    gs = gridspec.GridSpec(nrows, m * ncols)

    for i in range(0, nfigs):
        row = i // ncols
        col = i % ncols

        if row == nrows - 1:  # center only last row
            off = int(m * (ncols - nfigs % ncols) / 2)
        else:
            off = 0

        ax = plt.subplot(gs[row, m * col + off : m * (col + 1) + off])
        axs.append(ax)

    return fig, axs

# plot the losses
def plot_loss(history, path='../figures/losses.png'): # TODO: Make part of VAE
    plt.semilogy(history.history["loss"], label="Total Loss")
    plt.semilogy(history.history["kl_loss"], label="KL Loss")
    plt.semilogy(history.history["reconstruction_loss"], label="Reconstruction Loss")
    plt.title('Losses over epochs')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(path)  # Save plot to a file
    plt.show()
    
def plot_results(true, pred, system, component, tau, path='../figures/result.png'):
    sensors = [f"Sensor {i+1}" for i in range(10)]

    fig, axes = subplots_centered(nrows=4, ncols=3, figsize=(10, 7), nfigs=10)
    #fig.suptitle(f"System {system}, Component {component}", fontsize=14)
    if not isnan(tau):
        fig.suptitle("Anomalous component", fontsize=20)
    else:
        fig.suptitle("Normal component", fontsize=20)
        
    for i, (s, ax) in enumerate(zip(sensors, axes)):
        ax.plot(true[:, i], linewidth=0.3, color="blue", label="Original")
        ax.plot(pred[:, i], linewidth=0.3, color="red", label="Reconstructed")
        ax.fill_between(np.arange(len(true[:, i])), pred[:, i], true[:, i], color='lightcoral')
        
        if not isnan(tau):
            ax.axvline(
                x=tau,
                color="red",
                linestyle="--",
                linewidth=1,
            )
            
        ax.set_title(s, fontsize=14)
        ax.set_xlabel("Timestamp")
        ax.set_xlim([0, true.shape[0] + 1])

    plt.tight_layout()
    plt.savefig(path)  # Save plot to a file
    plt.show()
    

def plot_one(true, system, component, tau, orig=True, path='../figures/result.png'):
    sensors = [f"Sensor {i+1}" for i in range(10)]

    fig, axes = subplots_centered(nrows=4, ncols=3, figsize=(10, 7), nfigs=10)
    #fig.suptitle(f"System {system}, Component {component}", fontsize=14)
    if not isnan(tau):
        fig.suptitle("Anomalous component", fontsize=20)
    else:
        fig.suptitle("Normal component", fontsize=20)
    
    if orig:
        color = "blue"
    else:
        color = "red"    
    for i, (s, ax) in enumerate(zip(sensors, axes)):
        ax.plot(true[:, i], linewidth=0.3, color=color, label="Original")
        #ax.plot(pred[:, i], linewidth=0.3, color="red", label="Reconstructed")
        #ax.fill_between(np.arange(len(true[:, i])), pred[:, i], true[:, i], color='lightcoral')
        
        if not isnan(tau):
            ax.axvline(
                x=tau,
                color="red",
                linestyle="--",
                linewidth=1,
            )
            
        ax.set_title(s, fontsize=14)
        ax.set_xlabel("Timestamp")
        ax.set_xlim([0, true.shape[0] + 1])

    plt.tight_layout()
    plt.savefig(path)  # Save plot to a file
    plt.show()




def plot_mse(mse, tau, threshold, y_max=None, path='../figures/mse.png'):
# Plot timestep by timestep MSE
    plt.figure(figsize=(8, 4))
    plt.plot(np.arange(1, len(mse) + 1), mse, color='blue')
    if ~isnan(tau):
        plt.axvline(
                    x=tau,
                    color="red",
                    linestyle="--",
                    linewidth=1,
                )
        plt.axhline(
                    y=threshold,
                    color="green",
                    linestyle="--",
                    linewidth=1,
                )
    plt.title('Reconstruction Error', fontsize=20)
    plt.xlabel('Time [atu]', fontsize=14)
    plt.ylabel('MSE', fontsize=14)
    plt.grid(True)
    plt.axis([None, None, 0, y_max])
    plt.savefig(path)  # Save plot to a file
    plt.show()

def plot_mse_hist(normal_mse, abnormal_mse, thr, path='../figures/mse_hist.png'):
    plt.figure(figsize=(8, 4))
    plt.hist(normal_mse, bins=50, label='normal mse')
    plt.hist(abnormal_mse, bins=50, label='anomalous mse')
    plt.axvline(
                    x=thr,
                    color="green",
                    linestyle="--",
                    linewidth=1,
                    label='threshold'
                )
    plt.xlabel("Mae loss")
    plt.ylabel("No of examples")
    plt.legend()
    plt.savefig(path)  # Save plot to a file
    plt.show()