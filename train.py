
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
import joblib
from data_preprocessing import preprocess_data

print("Loading dataset...")
# placeholder dataset
df=pd.DataFrame({'sensor1':[1,2,3,2],'sensor2':[3,4,2,1],'fault':[0,1,0,1]})

df=preprocess_data(df)

X=df[['sensor1','sensor2']]
y=df['fault']

print("Training model...")
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestClassifier().fit(X_train,y_train)

joblib.dump(model,"../models/trained_model.pkl")
print("Model saved to models/trained_model.pkl")
