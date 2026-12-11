import numpy as np
# LLM declaration: NumPy creates one-hot targets and processes predicted probabilities.
from sklearn.base import BaseEstimator, ClassifierMixin
# LLM declaration: These scikit-learn base classes make the classifier compatible with estimators and model selection.
from sklearn.metrics import accuracy_score
# LLM declaration: Scikit-learn computes classification accuracy.
from .Act_Cost import ACTIVATIONS, cross_entropy, softmax
# LLM declaration: The classifier uses these activation functions and its cross-entropy objective.
from .NeuralNetwork import NeuralNetwork
# LLM declaration: The classifier constructs and uses the project neural network.
from .SGD import train_sgd
# LLM declaration: The classifier trains its network with the project's SGD implementation.

# [Changed 2026-12-11] LLM declaration (Claude Code, 2026-12-11): ClassifierMixin moved before
# BaseEstimator. With the old order, scikit-learn >= 1.6 did not recognise the class as a
# classifier (is_classifier() was False). Training and predictions are unchanged.
class NeuralNetClassifier(ClassifierMixin, BaseEstimator):
    "AI Declaration"
    def __init__(self, 
    hidden=(64,), activation="relu", 
    gamma=0.1, lmbd=0.0, 
    penalty=None, method = "adam",
    epochs=100, batch_size=20, # 
    seed=2026, dtype="float64"): # [Changed 2026-11-17] Added: dtype
        self.hidden = hidden
        self.activation = activation
        self.gamma = gamma
        self.lmbd = lmbd
        self.penalty = penalty 
        self.method = method
        self.epochs = epochs
        self.batch_size = batch_size
        self.seed = seed
        self.dtype = dtype  # [Changed 2026-11-17] Added: "float32" trains faster

    def fit(self, X, y):
        """LLM Assistance: Creating the activation funcs in correct format"""
        hidden_func, hidden_der = ACTIVATIONS[self.activation]
        activation_funcs = [hidden_func] * len(self.hidden) + [softmax]
        activation_ders = [hidden_der] * len(self.hidden) + [None]

        self.classes_, class_indices = np.unique(y, return_inverse=True) # AI assisted
        n_classes = len(self.classes_) #AI assisted

        # AI assisted: Onehot encoding, Right form for cross entropy 
        targets = np.eye(n_classes)[class_indices] 
        
        self.network = NeuralNetwork(
            network_input_size=X.shape[1],
            layer_output_sizes = (*self.hidden, n_classes), # AI Assistance: Correction of sizes for one-hot
            activation_funcs = activation_funcs, 
            activation_ders = activation_ders,
            cost_fun = cross_entropy,
            cost_der = None,
            seed=self.seed
        )
        
        self.history, self.layer = train_sgd(self.network,
        X, targets, method = self.method, epochs = self.epochs,
        batch_size = self.batch_size, gamma = self.gamma, lmb = self.lmbd, 
        penalty = self.penalty, seed = self.seed, dtype = np.dtype(self.dtype)) # [Changed 2026-11-17] dtype is passed on


        return self

    def predict_proba(self, X):
        # AI Declaration: GPT-61 Sol help
        return np.asarray(self.network.predict(X))

    def predict(self, X):
        # AI Declaration: GPT-61 Sol help
        probabilities = self.predict_proba(X)
        class_indices = np.argmax(probabilities, axis=1)
        return self.classes_[class_indices]

    def accuracy(self, predictions, targets):
        return accuracy_score(predictions, targets) # ski-kit function