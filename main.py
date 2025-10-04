from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd


# Load the Dataset from Seaborn

df = sns.load_dataset('titanic').copy()

# Checking the Dataset
# print(df.head())
# print(df.info())
# print(df.columns)
# print(df.isnull().sum())

# Drop unnecessary column

df.drop(columns=['class', 'who', 'adult_male', 'deck', 'embark_town','alive', 'alone'], inplace=True)

# Filling the missing value by their mean (average)

df['age'] = df['age'].fillna(df['age'].mean())

# Filling the missing value by their mode

df['embarked'] = df['embarked'].fillna(df['embarked'].mode()[0])

# Convert categrical values into numeric values 0 and 1

le = LabelEncoder()
df['sex'] = le.fit_transform(df['sex'])

# Convert Categrical values into multiple binary columns

df = pd.get_dummies(df, columns=['embarked'])

# Convert embarked boolean values into numeric

df[['embarked_C','embarked_Q','embarked_S']] = df[['embarked_C','embarked_Q','embarked_S']].astype(int)

# Convert big values into small by Standard Scale

scaled = StandardScaler()
df[['age','fare']] = scaled.fit_transform(df[['age','fare']])

features = ['pclass', 'sex', 'age', 'sibsp', 'parch', 'fare','embarked_C','embarked_Q','embarked_S']

# Input & Output

X = df[features]  # Features
Y = df['survived']  # Target

# Split the Data into train and test

X_train, X_test, Y_train, Y_test = train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y) 

# Train the model for Logistic Regression

model_logic = LogisticRegression()
model_logic.fit(X_train, Y_train)

# Train the model for Decision Tree 

model_tree = DecisionTreeClassifier(random_state=42)
model_tree.fit(X_train, Y_train)

# Train the model for KNN 

model_knn = KNeighborsClassifier(n_neighbors=7)
model_knn.fit(X_train, Y_train)

# Accuracy for Logistic Regression

accuracy_logic = model_logic.score(X_test, Y_test)

# Accuracy for Decision Tree

accuracy_tree = model_tree.score(X_test, Y_test)

# Accuracy for KNN

accuracy_knn = model_knn.score(X_test, Y_test)

# Prediction for Logistic Regression

logic_pred = model_logic.predict(X_test)

# Prediction for Decision Tree

tree_pred = model_tree.predict(X_test)

# Prediction for KNN

knn_pred = model_knn.predict(X_test)

# Classification Report for Logistic Regression

print('Classification Report for Logistic Regression')
print(classification_report(Y_test, logic_pred))

# Classification Report for Decision Tree

print('Classification Report for Decision Tree')
print(classification_report(Y_test, tree_pred))

# Classification Report for KNN

print('Classification Report for KNN')
print(classification_report(Y_test, knn_pred))

# Confusion Matrix for Logistic Regression

confu_logic = confusion_matrix(Y_test, logic_pred)
print('Confusion Matrix for Logistic Regression \n', confu_logic)

# Confusion Matrix for Decision Tree

confu_tree = confusion_matrix(Y_test, tree_pred)
print('\nConfusion Matrix for Decision Tree \n', confu_tree)

# Confusion Matrix for Decision Tree

confu_knn = confusion_matrix(Y_test, knn_pred)
print('\nConfusion Matrix for Decision Tree \n', confu_knn)
print()

# Plot for Confusion Matrix of Logistic Regression

plt.matshow(confu_logic, cmap=plt.cm.Blues)
plt.title('Confusion Matrix - Logistic Regression')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.colorbar()
plt.show()

# Plot for Confusion Matrix of Decision Tree

plt.matshow(confu_tree, cmap=plt.cm.Blues)
plt.title('Confusion Matrix - Decision Tree')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.colorbar()
plt.show()

# Plot for Confusion Matrix of KNN

plt.matshow(confu_knn, cmap=plt.cm.Blues)
plt.title('Confusion Matrix - KNN')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.colorbar()
plt.show()

try:
    p_class = int(input('Enter Your P Class (1,2,3): '))
    gender = input('Enter Your Gender (male/female): ').strip().lower()
    age = float(input('Enter Your Age : '))    
    sibsp = int(input('Enter how many Siblings/Partner do you have on Ship : '))
    parch = int(input('Enter hoe many Parents and Children have on Ship : '))
    fare = float(input('Enter Your Fare (Rent) : '))
    embarked = input('Enter Embarked (C/Q/S) : ').strip().upper()

    sex_val = 1 if gender.startswith('m') else 0

    embarked_C = 1 if embarked == 'C' else 0
    embarked_Q = 1 if embarked == 'Q' else 0
    embarked_S = 1 if embarked == 'S' else 0

    
    user_input_df = pd.DataFrame([{
        'pclass': int(p_class),
        'sex': int(sex_val),
        'age': float(age),
        'sibsp': int(sibsp),
        'parch': int(parch),
        'fare': float(fare),
        'embarked_C': embarked_C,
        'embarked_Q': embarked_Q,
        'embarked_S': embarked_S

    }])

    user_input_df[['age','fare']] = scaled.transform(user_input_df[['age','fare']])

    # To reordering the columns as X 
    user_input_df = user_input_df[X.columns]

    # prediction = model_logic.predict(user_input_df)[0]

    # prediction = model_tree.predict(user_input_df)[0]

    prediction = model_knn.predict(user_input_df)[0]


    if prediction == 1:
        result = 'You reached safety — well done!'
    else:
        result = 'Your journey ended in the cold Atlantic waters.'

    print(f'\nPrediction Based on you input : {result}')
    print(f'\nModel Accuracy for Logistic Regression : {accuracy_logic*100:.2f}')
    print(f'\nModel Accuracy for Decision Tree : {accuracy_tree*100:.2f}')
    print(f'\nModel Accuracy for KNN : {accuracy_knn*100:.2f}')

except ValueError:
    print('Please enter valid numbers.')
except Exception as e:
    print('An error occurred: ', e)
