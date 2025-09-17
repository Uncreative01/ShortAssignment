from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

iris = load_iris()

X = iris.data
y = iris.target

# train / test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3, random_state = 42)

# Initital our model (number of nearest neightbours K is our hyperparameter)
knn = KNeighborsClassifier(n_neighbors=3)

# train the model
knn.fit(X_train,y_train)

# make predicitons on our test dataset
y_pred =knn.predict(X_test)

# measure how well the model did
for i in range(len(y_test)):
    if(y_test[i] != y_pred[i]):
        print(y_test[i],y_pred[i])
    print(y_test[i],y_pred[i])

accuracy = accuracy_score(y_test,y_pred)
print(f"Accuracy: {accuracy:.2f}")

# ~~~~~ Wine Dataset ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score

# Load the wine dataset
wine = load_wine()

X = wine.data
y = wine.target

# train / test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Initialize our model (number of nearest neighbours K is our hyperparameter)
knn = KNeighborsClassifier(n_neighbors=3)

# train the model
knn.fit(X_train, y_train)

# make predictions on our test dataset
y_pred = knn.predict(X_test)

# measure how well the model did
for i in range(len(y_test)):
    if y_test[i] != y_pred[i]:
        print(f"True: {y_test[i]}, Predicted: {y_pred[i]}")
    else:
        print(f"True: {y_test[i]}, Predicted: {y_pred[i]}")

accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")
