"""
                 Makine Öğrenmesi Dersi: Negatif Olmayan Matris(NMF) Ayrıştırması

AD/Soyad: Alperen Ünaldı
Numara: 221201015 
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_digits

#Load the digits dataset
digits = load_digits()
X_org = digits.data
y_label = digits.target

#[0,1] normalization (min-max normalization)
X_min = X_org.min()
X_max = X_org.max()
X = (X_org - X_min) / (X_max - X_min)

print("Shape of X:", X.shape)

def nmf(X, n_components, max_iter=200, tol=1e-4):
    n_samples, n_features = X.shape

    np.random.seed(42)
    W = np.random.rand(n_samples, n_components)
    H = np.random.rand(n_components, n_features)
    for iter in range(max_iter):
        W_t = W.T
        numerator_H = np.dot(W_t , X)
        denumerion_H = np.dot(np.dot(W_t,W), H) + 1e-10
        H = H * (numerator_H / denumerion_H)

        H_t = H.T
        numerator_W = np.dot(X, H_t)
        denumerion_W = np.dot(W , np.dot(H,H_t)) + 1e-10
        W = W * (numerator_W / denumerion_W)

        if (iter+1) %50 == 0:
            E = X - np.dot(W,H)
            reconstruction_error = np.sqrt(np.sum(E**2))
            print(f"Iteration {iter+1}, Reconstruction Error: {reconstruction_error:.6f}")

    return W, H

#Comparing results for different components (5, 10, 20)

component_counts = [5, 10, 20]
results = {}

for n_components in component_counts:

    print(f'\nPerforming NMF with {n_components} components')
    W, H = nmf(X, n_components=n_components, max_iter=200)
    results[n_components] = (W, H)

    #Reconstruction Error
    X_reconstructed = np.dot(W, H)
    E = X - X_reconstructed
    reconstruction_error = np.sqrt(np.sum(E**2))
    print(f'Reconstruction Error with {n_components} components: {reconstruction_error:.6f}')


#                               VISUALZATION OF THE RESULTS

#Visualizing the result for each component count
for n_components in component_counts:
    W, H = results[n_components]

    plt.figure(figsize=(12, 6))

    for i in range(n_components):
        plt.subplot(2, (n_components+1)//2, i + 1)
        component = H[i , :].reshape(8,8)
        plt.imshow(component, cmap='gray_r')
        plt.title(f'Component {i+1}')
        plt.axis('off')

    plt.suptitle(f'NMF Components (n_components={n_components})', fontsize=16)
    plt.tight_layout()
    plt.show()




#Visualizing original and reconstructed images for n_components=20
W_20, H_20 = results[20]
X_reconstructured_20 = np.dot(W_20, H_20)
plt.figure(figsize=(10, 8))

for i in range(8):
    #Original Image
    plt.subplot(4, 4, 2*i + 1)
    plt.imshow(X[i].reshape(8, 8), cmap='gray_r')
    plt.title(f'Original: {y_label[i]}')
    plt.axis('off')

    #Reconstructed Image
    plt.subplot(4, 4, 2*i + 2)
    plt.imshow(X_reconstructured_20[i].reshape(8, 8), cmap='gray_r')
    plt.title(f'Reconstructed')
    plt.axis('off')

plt.suptitle('Original vs Recosntructed Images (n_components=20)', fontsize=16)
plt.tight_layout()
plt.show()