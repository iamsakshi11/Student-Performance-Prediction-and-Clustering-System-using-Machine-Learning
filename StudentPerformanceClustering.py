import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score,confusion_matrix,classification_report

#Step 1 : Load Dataset

df = pd.read_csv("student_performance_ml.csv")

print("Top 5 Rows of the Dataset : ")
print(df.head())

print("Dataset Information :")
print(df.info())

print("Description of the data : ")
print(df.describe())

#Check Missing Values
print("Check Null Values : ")
print(df.isnull().sum())

#Step 2 : Define Features and labels

X = df.drop("FinalResult", axis=1)
Y = df["FinalResult"]

#Step 3 : Split Dataset

X_train,X_test,Y_train,Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

#Step 4 : Train Classification Model 

model = RandomForestClassifier()

model.fit(X_train,Y_train)

#Make Predictions
Y_pred = model.predict(X_test)

#Step 5 : Test/Evaluate Model 

accuracy = accuracy_score(Y_test,Y_pred)
print("Accuracy is : ", accuracy*100)

#Confusion Matrix and Classification Report

cm = confusion_matrix(Y_test,Y_pred)
print("Confusion Matrix : ")
print(cm)

print("Classification Report : ")
print(classification_report(Y_test,Y_pred))

# Visalize Feature Importance 

importance = model.feature_importances_
features = X.columns

print("Features : ",features )
print("importance : ", importance)

plt.plot(features,importance)
plt.title("Feature Importance")
plt.show()

plt.bar(features,importance)
plt.title("Feature Importance")
plt.show()

#Clustering Students Use K-Means

kmeans = KMeans(n_clusters=3, random_state=42)

df["Cluster"] = kmeans.fit_predict(X)

#Label the Clusters

cluster_map = {
    0: "Top Performers",
    1: "Average Students",
    2: "Struggling Students"
}

df["performanceGroup"] = df["Cluster"].map(cluster_map) 

#Visualize Clusters

sns.scatterplot(
    x = df["StudyHours"],
    y = df["PreviousScore"],
    hue=df["Cluster"]
)

plt.title("Students Clusters")
plt.show()

#Predict New Student

new_student = [[6, 85, 65, 7, 7]]

prediction =model.predict(new_student)
print("Predited Result : ", prediction)