from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM
from tensorflow.keras.metrics import BinaryAccuracy, Precision, Recall, AUC

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, multilabel_confusion_matrix, classification_report

import os
from pathlib import Path
import seaborn as sns
import matplotlib.pyplot as plt

SAVE_PATH = Path(os.getcwd()).parent / 'figures'

def get_lstm(input_shape, n_outputs):
    model = Sequential()
    model.add(LSTM(units=50, input_shape=input_shape))
    model.add(Dense(units=n_outputs, activation='sigmoid'))
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=[BinaryAccuracy(), Precision(), Recall(), AUC()])
    return model

def get_stat_multiclass(y_true, y_pred):# prediction is one lavel onlt
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='micro')
    recall = recall_score(y_true, y_pred, average='micro')
    f1 = f1_score(y_true, y_pred, average='micro')
    conf_matrix = confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred)

    # Print or display the results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Classification Report:")
    print(class_report)

    # Plot each confusion matrix with values
    plt.figure(figsize=(8, 6))
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues')
    plt.title(f'Confusion Matrix')
    plt.xlabel('Predicted label')
    plt.ylabel('True label')

    plt.savefig(SAVE_PATH / 'Conf_matrix_multiclass.png')
    #plt.show()


def get_stat_multilabel(y_true, y_pred):# prediction can be multiple labels
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='micro')
    recall = recall_score(y_true, y_pred, average='micro')
    f1 = f1_score(y_true, y_pred, average='micro')
    conf_matrix = multilabel_confusion_matrix(y_true, y_pred)
    class_report = classification_report(y_true, y_pred)

    # Print or display the results
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print("Classification Report:")
    print(class_report)

    # Set up subplots
    _, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 10))

    # Plot each confusion matrix with values
    for label, ax in enumerate(axes.flatten()):
        sns.heatmap(conf_matrix[label], annot=True, fmt='d', cmap='Blues', ax=ax, cbar=False)
        ax.set_title(f'Confusion Matrix for Component {label+1}')
        ax.set_xticklabels(['Predicted 0', 'Predicted 1'])
        ax.set_yticklabels(['True 0', 'True 1'])
        ax.set_xlabel('Predicted label')
        ax.set_ylabel('True label')

    plt.savefig(SAVE_PATH / 'Conf_matrix_multilabel.png')
    #plt.show()

