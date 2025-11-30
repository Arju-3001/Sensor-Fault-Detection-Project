
import pandas as pd
import joblib
from sklearn.metrics import accuracy_score

model=joblib.load("../models/trained_model.pkl")

# dummy test
df=pd.DataFrame({'sensor1':[2,3],'sensor2':[1,4],'fault':[1,0]})
X=df[['sensor1','sensor2']]
y=df['fault']

pred=model.predict(X)
print("Accuracy:",accuracy_score(y,pred))
