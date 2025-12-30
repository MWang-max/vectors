# %% [markdown]
# Vectors

# %%
import numpy as np

# %%
x = np.array([25, 2, 5])
x

# %%
len(x)

# %%
x.shape

# %%
type(x)

# %%
x[0]

# %%
type(x[0])

# %%
x_t = x.T
x_t # np second dimension (transposition doesn't work)

# %%
y = np.array([[25, 2, 5]])
y.shape

# %%
y_t = y.T
y_t # transposed (1,3) -> (3,1)

# %%
y_t.shape

# %%
y_t.T # transposed back

# %%
y_t.T.shape

# %%
# zero vector
z = np.zeros(3)
z

# %%
import torch
import tensorflow as tf

# %%
x_pt = torch.tensor([25, 2, 5])
x_pt

# %%
x_tf = tf.Variable([25, 2, 5])
x_tf

# %% [markdown]
# Norms and unit vectors

# %%
x

# %%
# L2 norm (square root of sum of squared values)
(25**2 + 2**2 + 5**2) ** (1/2) # ~25.6

# %%
np.linalg.norm(x) # L2 norm function

# %%
# L1 norm: sum of all values in vector (absolute value)
np.abs(25) + np.abs(2) + np.abs(5)

# %%
# squared L2 norm
(25**2 + 2**2 + 5**2)

# %%
# max norm
np.max([np.abs(25), np.abs(2), np.abs(5)]) # maximum absolute value

# %% [markdown]
# L^p norm = sum of absolute value of x values to the power of p, raised to the power of 1/p
# 

# %% [markdown]
# p must be a real number

# %% [markdown]
# p≥1

# %%
# matrix
X = np.array(([25, 2], [5, 26], [3, 7]))
X

# %%
X.shape

# %%
X.size

# %%
# left column
X[:,0]

# %%
# middle row
X[1,:]

# %%
X_pt = torch.tensor(([25, 2], [5, 26], [3, 7]))
X_pt

# %%
X_pt.shape

# %%
X_pt[1,:]

# %%
X_tf = tf.Variable(([25, 2], [5, 26], [3, 7]))
X_tf

# %%
tf.rank(X_tf)

# %%
tf.shape(X_tf)

# %% [markdown]
# Higher-rank tensors

# %%
images_pt = torch.zeros([32, 28, 28, 3])
images_pt

# %%
images_tf = tf.zeros([32, 28, 28, 3])
images_tf

# %%
v = np.array(([25], [2], [-3], [23]))
v

# %%
v.T

# %%
v2 = np.array(([42, 4, 7, 99], [-99, 3, 17, 22]))
v2

# %%
v2.shape

# %%
v2[1,2]

# %%
X

# %%
X.T

# %%
tf.transpose(X_tf)

# %%
X_pt.T

# %%
X**2 # square all values

# %%
X*2

# %%
X*2 +2

# %%
(X_pt*2 + 2)

# %%
(X_pt*2 + 2) == torch.add(torch.mul(X_pt,2),2)

# %%
A = X+2
A

# %%
A*X

# %%
A+X

# %%
A_pt = X_pt + 2
A_pt

# %%
A_pt + X_pt

# %%
A_pt * X_pt

# %%
A_tf = X_tf + 2
A_tf + X_tf

# %%
A_tf*X_tf

# %%
X.sum() # sum of all elements of X

# %%
torch.sum(X_pt)

# %%
tf.reduce_sum(X_tf)

# %%
X.sum(axis = 0) # sum across rows (of column values)

# %%
X.sum(axis=1) # sum across columns (of row values)

# %%
torch.sum(X_pt,0)

# %%
tf.reduce_sum(X_pt,1)

# %%
y = np.array([0,1,2])
y

# %%
x

# %%
np.dot(x,y) # dot product

# %%
y_pt = torch.tensor([0,1,2])
np.dot(x_pt, y_pt)

# %%
torch.dot(torch.tensor([25, 2, 5.]), torch.tensor([0, 1, 2.]))

# %%
y_tf = tf.Variable([0,1,2])
tf.reduce_sum(tf.multiply(x_tf, y_tf)) # dot product (must use reduced sum on element wise products)

# %%
y1 = torch.tensor(([42, 4, 7, 99], [-99, -3, 17, 22]))
y1.T

# %%
a1 = torch.tensor(([25, 10], [-2, 1]))
a2 = torch.tensor(([-1, 7], [10, 8]))
a1*a2

# %%
w = torch.tensor([-1, 2, -2])
w1 = torch.tensor([5, 10, 0])
torch.dot(w, w1)

# %%
x = np.linspace(-10, 10, 1000)
y1 = 3*x 
y2 = 1+ (5*x)/2

# %%
from matplotlib import pyplot as plt

# %%
fig, ax = plt.subplots()
plt.xlabel('x')
plt.ylabel('y')
ax.set_xlim([0,3])
ax.set_ylim([0,8])
ax.plot(x, y1, c = 'green')
ax.plot(x, y2, c = 'brown')
plt.axvline(x = 2, color = 'purple', linestyle = '--')
_ = plt.axhline(y = 6, color = 'purple', linestyle = '--')

# %%
y1 = -5 + (2*x)/3
y2 = (7-2*x)/5

# %%
fig, ax = plt.subplots()
plt.xlabel('x')
plt.ylabel('y')
ax.set_xlim([-2,10])
ax.set_ylim([-6,4])
ax.plot(x, y1, c = 'green')
ax.plot(x, y2, c = 'brown')
plt.axvline(x = 6, color = 'purple', linestyle = '--')
_ = plt.axhline(y = -1, color = 'purple', linestyle = '--')

# %%
# Frobenius norm
X = np.array([[1,2],[3,4]])
X

# %%
np.linalg.norm(X) # sqrt(1^2 + 2^2 + 3^2 + 4^2)

# %%
X_pt = torch.tensor([[1,2],[3,4.]])
torch.norm(X_pt)

# %%
X_tf = tf.Variable([[1,2],[3,4.]])
tf.norm(X_tf)

# %% [markdown]
# Matrix multiplication

# %%
# matrix by vector multiplication

A = np.array([[3,4],[5,6],[7,8]])
b = np.array([1,2])
np.dot(A,b) # dot product


# %%
A_pt = torch.tensor([[3,4],[5,6],[7,8]])
b_pt = torch.tensor([1,2])
torch.matmul(A_pt, b_pt) # matrix multiplication

# %%
A_tf = tf.Variable([[3,4],[5,6],[7,8]])
b_tf = tf.Variable([1,2])
tf.linalg.matvec(A_tf, b_tf) # matrix by vector multiplication

# %%
# matrix by matrix multiplication

B = np.array([[1,9], [2,0]])
B

# %%
np.dot(A,B) # np.dot(A,B) does not equal np.dot(B,A) -> not commutative

# %%
B_pt = torch.from_numpy(B)
B_pt

# %%
torch.matmul(A_pt, B_pt)

# %%
B_tf = tf.convert_to_tensor(B, dtype=tf.int32)
B_tf

# %%
tf.matmul(A_tf, B_tf) # matrix multiplication (rather than matrix by vector)

# %% [markdown]
# Symmetric matrices

# %%
X_sym = np.array([[0,1,2], [1,7,8], [2,8,9]])
X_sym.T

# %%
# identity matrix
I = torch.tensor(([1,0,0],[0,1,0],[0,0,1]))
I

# %%
x_pt = torch.tensor([25, 2, 5])
torch.matmul(I, x_pt)

# %%
torch.matmul(torch.tensor([[0,1,2],[3,4,5],[6,7,8]]),torch.tensor([[-1],[1],[-2]]))

# %%
torch.matmul(I,torch.tensor([[-1],[1],[-2]]))

# %%
torch.matmul(torch.tensor([[0,1,2],[3,4,5],[6,7,8]]),torch.tensor([[-1, 0],[1,1],[-2,2]]))

# %% [markdown]
# Matrix inverse

# %%
X = np.array([[4,2],[-5,-3]])
Xinv = np.linalg.inv(X)
Xinv

# %%
y = np.array([4,-7])
w = np.dot(Xinv,y)
np.dot(X,w) # y = x * w = x * (x_inv * y)

# %%
print(torch.inverse(torch.tensor([[4,2],[-5,-3.]])))
print(tf.linalg.inv(tf.Variable([[4,2],[-5,-3.]])))

# %%
# inverse of matrix with no inverse
X = np.array([[-4,1],[-8,2]])
# np.linalg.inv(X) # error - singular matrix

# %% [markdown]
# Orthogonal matrices

# %%
M = torch.tensor([[2/3,1/3,2/3],[-2/3,2/3,1/3],[1/3,2/3,-2/3]])
column_1 = M[:,0]
column_2 = M[:,1]
column_3 = M[:,2]

# dot product always 0 to be orthogonal
print(torch.dot(column_1, column_2))
print(torch.dot(column_1, column_3))
print(torch.dot(column_2, column_3))

# %%
# each column must have unit norm (1) to be orthogonal

print(np.linalg.norm(column_1))
print(np.linalg.norm(column_2))
print(np.linalg.norm(column_3))

# %%
torch.matmul(M.T, M) # M being orthogonal means that this should equal the identity matrix (rounding errors, but generally 1s on main diagonal and zeroes elsewhere)