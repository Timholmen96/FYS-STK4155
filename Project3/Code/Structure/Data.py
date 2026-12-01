import numpy as np
from torchvision.datasets import FashionMNIST
train = FashionMNIST(root="data", train=True, download=True)
test = FashionMNIST(root="data", train=False, download=True)
#np.savez("fashion_mnist.npz",
#         x_train=train.data.numpy(), y_train=train.targets.numpy(),
#         x_test=test.data.numpy(), y_test=test.targets.numpy())

x_train, y_train = train.data.numpy(), train.targets.numpy()
x_test, y_test = test.data.numpy(), test.targets.numpy()


